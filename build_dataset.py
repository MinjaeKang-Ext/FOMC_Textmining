#!/usr/bin/env python3
"""FOMC PDF 원문 파싱 + 나스닥 선물/지수/ETF/시점별 구성종목 다중 윈도우(±2,5,10,20) 및 CAR 매핑 CLI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import PROJECT_ROOT
from src.event_study import (
    DEFAULT_EST_END,
    DEFAULT_EST_START,
    DEFAULT_MIN_EST_OBS,
    DEFAULT_WINDOWS,
    build_fomc_event_study,
    save_event_study_outputs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FOMC PDF 텍스트 추출 및 나스닥 가격 이벤트 스터디(±2,5,10,20 거래일 + CAR) 데이터셋 구축기",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        default=PROJECT_ROOT / "FOMC Transcript",
        help="FOMC PDF 폴더 경로 (Press_Conference, Published_Minutes 포함)",
    )
    parser.add_argument(
        "--period-tag",
        default="20110101_to_20261130",
        help="수집된 가격 데이터 폴더의 기간 태그",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="원본 수집 가격 데이터 루트 폴더",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fomc_event_study",
        help="매핑 완료된 Parquet 데이터셋 저장 경로",
    )
    parser.add_argument(
        "--windows",
        default="2,5,10,20",
        help="양측 이벤트 윈도우 거래일 목록 (쉼표 구분)",
    )
    parser.add_argument(
        "--est-start",
        type=int,
        default=DEFAULT_EST_START,
        help="Market Model / Mean Return 추정윈도우 시작 상대거래일",
    )
    parser.add_argument(
        "--est-end",
        type=int,
        default=DEFAULT_EST_END,
        help="Market Model / Mean Return 추정윈도우 종료 상대거래일",
    )
    parser.add_argument(
        "--min-est-obs",
        type=int,
        default=DEFAULT_MIN_EST_OBS,
        help="OLS 추정 최소 관측치 수",
    )
    parser.add_argument(
        "--skip-text",
        action="store_true",
        help="PDF 텍스트 추출 생략 (날짜/가격 매핑만 빠르게 재생성할 때)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    windows = tuple(sorted({int(x.strip()) for x in args.windows.split(",") if x.strip()}))
    if not windows:
        windows = DEFAULT_WINDOWS

    tag = args.period_tag
    data_dir = args.data_dir

    outputs = build_fomc_event_study(
        transcript_dir=args.transcript_dir,
        futures_parquet=data_dir / "futures" / f"daily_{tag}" / "_merged_futures.parquet",
        indices_parquet=data_dir / "indices" / f"daily_{tag}" / "_merged_indices.parquet",
        etfs_parquet=data_dir / "etfs" / f"daily_adj_{tag}" / "_merged_etfs.parquet",
        constituents_parquet=data_dir
        / "nasdaq100_historical"
        / f"daily_adj_{tag}"
        / "_merged_nasdaq100_historical.parquet",
        membership_csv=data_dir / "master" / f"nasdaq100_membership_{tag}.csv",
        windows=windows,
        est_start=args.est_start,
        est_end=args.est_end,
        min_est_obs=args.min_est_obs,
        extract_text=not args.skip_text,
    )

    saved = save_event_study_outputs(
        outputs,
        args.out_dir,
        windows=windows,
        est_start=args.est_start,
        est_end=args.est_end,
        min_est_obs=args.min_est_obs,
    )
    logging.getLogger(__name__).info("데이터셋 저장 완료 -> %s", args.out_dir)
    for name, path in saved.items():
        logging.getLogger(__name__).info("  - %s: %s", name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
