#!/usr/bin/env python3
"""Databento ZQ(30-Day Fed Funds Futures) 수집 및 CME FedWatch 역산 CLI.

사용 예시:
  # 1) 다운로드 전 Databento 예상 과금(USD) 먼저 확인 (권장)
  python3 collect_fedwatch.py --estimate-cost

  # 2) ZQ 정산가(statistics) + 일봉(ohlcv-1d) + FRED EFFR 수집 후 FedWatch/Kuttner 서프라이즈 역산
  python3 collect_fedwatch.py

  # 3) 이미 다운로드된 ZQ Parquet로 FedWatch/Kuttner 서프라이즈만 재계산 (API 호출 없음)
  python3 collect_fedwatch.py --recompute-only
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from config import DEFAULT_END_DATE, DEFAULT_START_DATE, PROJECT_ROOT
from src.databento_zq import (
    DatabentoZQClient,
    download_fred_effr_and_target,
    save_zq_metadata,
)
from src.fedwatch import compute_fedwatch_for_fomc_events, merge_zq_prices


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Databento ZQ 선물 수집 및 CME FedWatch 역산 + Kuttner 서프라이즈 산출기",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--start", default=DEFAULT_START_DATE or "2011-01-01", help="수집 시작일 (YYYY-MM-DD)")
    parser.add_argument("--end", default=DEFAULT_END_DATE or "2026-11-30", help="수집 종료일 (YYYY-MM-DD)")
    parser.add_argument(
        "--schemas",
        default="statistics,ohlcv-1d",
        help="수집할 Databento 스키마 목록 (쉼표 구분: statistics,ohlcv-1d)",
    )
    parser.add_argument("--api-key", default=None, help="Databento API 키 (미지정 시 .env DATABENTO_API_KEY 사용)")
    parser.add_argument(
        "--estimate-cost",
        action="store_true",
        help="다운로드 없이 Databento 예상 비용(USD)만 조회하고 종료",
    )
    parser.add_argument(
        "--recompute-only",
        action="store_true",
        help="Databento 호출 없이 로컬 캐시 ZQ Parquet에서 FedWatch만 재계산",
    )
    parser.add_argument(
        "--skip-fred",
        action="store_true",
        help="FRED EFFR/기준금리 다운로드 생략 (ZQ 앵커월만 사용)",
    )
    parser.add_argument(
        "--windows",
        default="2,5,10,20",
        help="FedWatch 일별 윈도우 및 사전 컨센서스 이동 산출 거래일",
    )
    parser.add_argument(
        "--events-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fomc_event_study" / "fomc_events.parquet",
        help="FOMC 이벤트 마스터 Parquet 경로",
    )
    parser.add_argument(
        "--calendar-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "etfs" / "daily_adj_20110101_to_20261130" / "QQQ.parquet",
        help="미국 거래일 캘린더 기준 Parquet 경로",
    )
    parser.add_argument(
        "--zq-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "databento" / "zq",
        help="Databento ZQ 원본 Parquet 저장 폴더",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fedwatch",
        help="FedWatch 역산 결과 Parquet 저장 폴더",
    )
    parser.add_argument("--no-resume", action="store_true", help="연도별 캐시를 무시하고 다시 다운로드")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger(__name__)

    schemas = tuple(s.strip() for s in args.schemas.split(",") if s.strip())
    windows = tuple(sorted({int(x.strip()) for x in args.windows.split(",") if x.strip()}))
    period_tag = f"{args.start.replace('-', '')}_to_{args.end.replace('-', '')}"

    client = DatabentoZQClient(api_key=args.api_key)

    if args.estimate_cost:
        costs = client.estimate_cost(start_date=args.start, end_date=args.end, schemas=schemas)
        log.info("=== Databento ZQ 예상 비용 (%s ~ %s) ===", args.start, args.end)
        for k, v in costs.items():
            log.info("  - %-15s: $%.6f", k, v)
        return 0

    args.zq_dir.mkdir(parents=True, exist_ok=True)
    settle_path = args.zq_dir / f"zq_settlements_{period_tag}.parquet"
    ohlcv_path = args.zq_dir / f"zq_ohlcv_1d_{period_tag}.parquet"
    fred_path = args.zq_dir.parent / f"fred_effr_{period_tag}.parquet"

    settle_df: pd.DataFrame | None = None
    ohlcv_df: pd.DataFrame | None = None

    if args.recompute_only:
        if settle_path.exists():
            settle_df = pd.read_parquet(settle_path)
            log.info("캐시된 ZQ 정산가 로드: %d rows (%s)", len(settle_df), settle_path)
        if ohlcv_path.exists():
            ohlcv_df = pd.read_parquet(ohlcv_path)
            log.info("캐시된 ZQ 일봉 로드: %d rows (%s)", len(ohlcv_df), ohlcv_path)
    else:
        if "statistics" in schemas:
            settle_df = client.collect_zq_schema(
                schema="statistics",
                start_date=args.start,
                end_date=args.end,
                out_dir=args.zq_dir,
                resume=not args.no_resume,
            )
            settle_df.to_parquet(settle_path, index=False)
            log.info("ZQ 정산가 통합 저장: %d rows -> %s", len(settle_df), settle_path)

        if "ohlcv-1d" in schemas:
            ohlcv_df = client.collect_zq_schema(
                schema="ohlcv-1d",
                start_date=args.start,
                end_date=args.end,
                out_dir=args.zq_dir,
                resume=not args.no_resume,
            )
            ohlcv_df.to_parquet(ohlcv_path, index=False)
            log.info("ZQ 일봉 통합 저장: %d rows -> %s", len(ohlcv_df), ohlcv_path)

    fred_df: pd.DataFrame | None = None
    if not args.skip_fred:
        try:
            fred_df = download_fred_effr_and_target(
                start_date=args.start,
                end_date=args.end,
                out_path=fred_path,
                force_refresh=args.no_resume and not args.recompute_only,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("FRED EFFR 다운로드 실패 (ZQ 앵커월만으로 계속 진행): %s", exc)

    zq_merged = merge_zq_prices(settle_df, ohlcv_df)
    events_df = pd.read_parquet(args.events_parquet)
    cal_df = pd.read_parquet(args.calendar_parquet)
    trading_calendar = sorted(cal_df["date"].astype(str).unique().tolist())

    fw = compute_fedwatch_for_fomc_events(
        zq_df=zq_merged,
        fomc_events_df=events_df,
        trading_calendar=trading_calendar,
        fred_effr_df=fred_df,
        windows=windows,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    daily_path = args.out_dir / "fedwatch_daily_window.parquet"
    summary_path = args.out_dir / "fedwatch_event_summary.parquet"
    fw.daily_window_df.to_parquet(daily_path, index=False)
    fw.event_summary_df.to_parquet(summary_path, index=False)

    manifest = {
        "period": [args.start, args.end],
        "windows": list(windows),
        "zq_merged_rows": len(zq_merged),
        "daily_window_rows": len(fw.daily_window_df),
        "event_summary_rows": len(fw.event_summary_df),
        "files": {
            "zq_settlements": str(settle_path) if settle_path.exists() else None,
            "zq_ohlcv_1d": str(ohlcv_path) if ohlcv_path.exists() else None,
            "fred_effr": str(fred_path) if fred_path.exists() else None,
            "fedwatch_daily_window": str(daily_path),
            "fedwatch_event_summary": str(summary_path),
        },
    }
    save_zq_metadata(manifest, args.out_dir / "manifest.json")
    log.info(
        "FedWatch 역산 완료: daily=%d rows, summary=%d rows -> %s",
        len(fw.daily_window_df),
        len(fw.event_summary_df),
        args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
