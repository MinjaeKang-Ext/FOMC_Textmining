"""한국투자증권 API 기반 나스닥 선물/지수/ETF/나스닥100 구성종목 일봉 & 분봉 수집기.

기본 모드(--freq daily, --target all):
  2011-01-01 ~ 2026-11-30 기간의 아래 6종 데이터를 한 번에 수집합니다.
  1. 나스닥 100 선물 (ENXH, CME E-Mini Nasdaq 100 연속 일봉)
  2. 나스닥 100 지수 (NDX)
  3. 나스닥 종합지수 (COMP)
  4. 나스닥 100 ETF (QQQ, 수정주가)
  5. 나스닥 종합지수 ETF (ONEQ, 수정주가)
  6. 나스닥 100 구성종목 전부 (약 101종목, 수정주가)

사용 예시:
  # 1) 기본 설정(2011-01-01 ~ 2026-11-30 수정주가 일봉)으로 전체 6종 수집
  python3 collect.py

  # 2) CSV 형식으로 저장 + 카테고리별 통합 파일(_merged.csv) 생성
  python3 collect.py --format csv --merge

  # 3) 기간 직접 지정 및 특정 대상만 수집
  python3 collect.py --target futures --start 2011-01-01 --end 2026-11-30
  python3 collect.py --target indices --start 2011-01-01 --end 2026-11-30
  python3 collect.py --target etfs --start 2011-01-01 --end 2026-11-30
  python3 collect.py --target nasdaq100 --start 2011-01-01 --end 2026-11-30

  # 4) 분봉 모드 (최근 약 1개월 보관 한계 내)
  python3 collect.py --freq minute --interval 1 --target etfs --start 2026-11-25 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from config import CollectorConfig
from src.kis_client import FetchResult, KISAPIError, KISClient, parse_boundary_datetime
from src.master_loader import (
    load_nasdaq100_constituents,
    load_nasdaq100_historical,
    load_nasdaq_symbols,
    load_tickers_from_file,
)

logger = logging.getLogger(__name__)


def _sanitize_filename(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol.strip())


def _build_period_tag(
    start_date: str | None,
    end_date: str | None,
    *,
    freq: str = "daily",
    interval_minutes: int = 1,
    adjusted: bool = True,
    include_adj_tag: bool = False,
) -> str:
    def _compact(val: str | None, default: str) -> str:
        if not val:
            return default
        return re.sub(r"[^0-9]", "", val)[:14] or default

    s_tag = _compact(start_date, "earliest")
    e_tag = _compact(end_date, "latest")
    if freq == "daily":
        prefix = "daily_adj" if (include_adj_tag and adjusted) else ("daily_raw" if include_adj_tag else "daily")
    else:
        prefix = f"{interval_minutes}m"
    return f"{prefix}_{s_tag}_to_{e_tag}"


def _save_dataframe(df: pd.DataFrame, output_path: Path, output_format: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "parquet":
        try:
            df.to_parquet(output_path, index=False)
            return output_path
        except ImportError:
            fallback_path = output_path.with_suffix(".csv")
            logger.warning("pyarrow가 설치되지 않아 CSV로 대체 저장합니다: %s", fallback_path)
            df.to_csv(fallback_path, index=False)
            return fallback_path
    df.to_csv(output_path, index=False)
    return output_path


def _merge_category_files(out_dir: Path, output_format: str, category: str) -> Path | None:
    """카테고리 폴더 내 심볼별 데이터 파일을 하나의 통합 파일로 병합합니다."""
    ext = ".parquet" if output_format == "parquet" else ".csv"
    files = sorted(
        p for p in out_dir.glob(f"*{ext}")
        if not p.name.startswith("_merged")
    )
    if not files:
        return None

    frames: list[pd.DataFrame] = []
    for fpath in files:
        if ext == ".parquet":
            frames.append(pd.read_parquet(fpath))
        else:
            frames.append(pd.read_csv(fpath))

    merged = pd.concat(frames, ignore_index=True)
    sort_cols = [c for c in ("symbol", "date", "local_datetime") if c in merged.columns]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)

    merged_path = out_dir / f"_merged_{category}{ext}"
    saved = _save_dataframe(merged, merged_path, output_format)
    logger.info("[%s] 통합 파일 저장 완료: %s (%d rows)", category, saved, len(merged))
    return saved


def _load_checkpoint(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return set(data.get("completed_symbols", []))
    except Exception:  # noqa: BLE001
        return set()


def _save_checkpoint(path: Path, completed: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "completed_count": len(completed),
        "completed_symbols": sorted(completed),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


class NasdaqDataCollector:
    """나스닥 선물/지수/ETF/구성종목 일봉 및 분봉 데이터 수집 오케스트레이터."""

    def __init__(self, client: KISClient, config: CollectorConfig) -> None:
        self.client = client
        self.config = config

    def _ext(self) -> str:
        return ".parquet" if self.config.output_format == "parquet" else ".csv"

    def _tag(self, *, include_adj_tag: bool = False) -> str:
        return _build_period_tag(
            self.config.start_date,
            self.config.end_date,
            freq=self.config.freq,
            interval_minutes=self.config.interval_minutes,
            adjusted=self.config.adjusted_price,
            include_adj_tag=include_adj_tag,
        )

    # -------------------------------------------------------------------------
    # 1) 나스닥 100 선물 (ENXH) - 일봉(FHKST03030100) / 분봉(FHKST03030200)
    # -------------------------------------------------------------------------
    def collect_futures(self) -> list[dict[str, Any]]:
        out_dir = self.config.data_dir / "futures" / self._tag(include_adj_tag=False)
        logger.info(
            "[나스닥100 선물 수집 시작] freq=%s, 대상=%s, 기간=%s ~ %s",
            self.config.freq,
            list(self.config.futures_symbols.keys()),
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_index_like_batch(
            symbols_map=self.config.futures_symbols,
            out_dir=out_dir,
            category="futures",
            asset_type="futures",
        )

    # -------------------------------------------------------------------------
    # 2) 나스닥 현물 지수 (NDX, COMP) - 일봉(FHKST03030100) / 분봉(FHKST03030200)
    # -------------------------------------------------------------------------
    def collect_indices(self) -> list[dict[str, Any]]:
        out_dir = self.config.data_dir / "indices" / self._tag(include_adj_tag=False)
        logger.info(
            "[나스닥 지수 수집 시작] freq=%s, 대상=%s, 기간=%s ~ %s",
            self.config.freq,
            list(self.config.index_symbols.keys()),
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_index_like_batch(
            symbols_map=self.config.index_symbols,
            out_dir=out_dir,
            category="indices",
            asset_type="index",
        )

    # -------------------------------------------------------------------------
    # 3) 나스닥 지수 추종 ETF (QQQ, ONEQ) - 일봉(HHDFS76240000) / 분봉(HHDFS76950200)
    # -------------------------------------------------------------------------
    def collect_etfs(self) -> list[dict[str, Any]]:
        out_dir = self.config.data_dir / "etfs" / self._tag(include_adj_tag=True)
        symbols = list(self.config.etf_symbols.keys())
        logger.info(
            "[나스닥 ETF 수집 시작] freq=%s, 수정주가=%s, 대상=%s, 기간=%s ~ %s",
            self.config.freq,
            self.config.adjusted_price,
            symbols,
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_stock_batch(
            symbols=symbols,
            out_dir=out_dir,
            category="etfs",
            asset_type="etf",
            labels=self.config.etf_symbols,
        )

    # 이전 버전 메서드명 호환
    collect_index_proxies = collect_etfs

    # -------------------------------------------------------------------------
    # 4) 나스닥 100 구성종목 전부 (과거 편출 포함 기본 / --current-only 시 현재 101개만)
    # -------------------------------------------------------------------------
    def collect_nasdaq100(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if self.config.include_removed:
            hist = load_nasdaq100_historical(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                cache_dir=self.config.data_dir / "master",
                force_refresh=self.config.refresh_master,
            )
            df_u = hist.collectible_df
            symbols = df_u["symbol"].tolist()
            exchange_map = dict(zip(df_u["symbol"], df_u["exchange"]))
            labels = dict(zip(df_u["symbol"], df_u["company_name"]))
            category = "nasdaq100_historical"
            extra_meta = {
                "include_removed": True,
                "membership_csv": str(hist.membership_path),
                "universe_csv": str(hist.universe_path),
                "unavailable_csv": str(hist.unavailable_path),
                "unavailable_delisted_count": int(hist.unavailable_df["historical_symbol"].nunique()),
            }
        else:
            df_const = load_nasdaq100_constituents(
                cache_dir=self.config.data_dir / "master",
                force_refresh=self.config.refresh_master,
            )
            symbols = df_const["symbol"].tolist()
            exchange_map = {s: self.config.exchange_code for s in symbols}
            labels = dict(zip(df_const["symbol"], df_const.get("company_name", [""] * len(df_const))))
            category = "nasdaq100"
            extra_meta = {"include_removed": False}

        if offset > 0:
            symbols = symbols[offset:]
        if limit is not None and limit > 0:
            symbols = symbols[:limit]

        out_dir = self.config.data_dir / category / self._tag(include_adj_tag=True)
        logger.info(
            "[나스닥 100 구성종목 수집 시작] 모드=%s, freq=%s, 수정주가=%s, 대상=%d종목 (offset=%d, limit=%s), 기간=%s ~ %s",
            "과거 편출 포함" if self.config.include_removed else "현재 편입만",
            self.config.freq,
            self.config.adjusted_price,
            len(symbols),
            offset,
            limit,
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_stock_batch(
            symbols=symbols,
            out_dir=out_dir,
            category=category,
            asset_type="stock",
            labels=labels,
            exchange_map=exchange_map,
            extra_summary_meta=extra_meta,
        )

    # -------------------------------------------------------------------------
    # 5) 나스닥 전체 상장 종목 (nasmst.cod 기반, 약 3,900여 종목)
    # -------------------------------------------------------------------------
    def collect_nasdaq_stocks(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        master_df = load_nasdaq_symbols(
            cache_dir=self.config.data_dir / "master",
            security_types=self.config.security_types,
            force_refresh=self.config.refresh_master,
        )
        symbols = master_df["symb"].tolist()
        if offset > 0:
            symbols = symbols[offset:]
        if limit is not None and limit > 0:
            symbols = symbols[:limit]

        out_dir = self.config.data_dir / "nasdaq_stocks" / self._tag(include_adj_tag=True)
        logger.info(
            "[나스닥 전체 종목 수집 시작] freq=%s, 수정주가=%s, 대상=%d종목 (offset=%d, limit=%s), 기간=%s ~ %s",
            self.config.freq,
            self.config.adjusted_price,
            len(symbols),
            offset,
            limit,
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_stock_batch(
            symbols=symbols,
            out_dir=out_dir,
            category="nasdaq_stocks",
            asset_type="stock",
        )

    # -------------------------------------------------------------------------
    # 6) 사용자 지정 티커 목록
    # -------------------------------------------------------------------------
    def collect_custom_symbols(
        self,
        symbols: list[str],
        *,
        batch_name: str = "custom",
    ) -> list[dict[str, Any]]:
        out_dir = self.config.data_dir / batch_name / self._tag(include_adj_tag=True)
        logger.info(
            "[지정 티커 수집 시작] freq=%s, 수정주가=%s, 대상=%d종목, 기간=%s ~ %s",
            self.config.freq,
            self.config.adjusted_price,
            len(symbols),
            self.config.start_date or "earliest",
            self.config.end_date or "latest",
        )
        return self._collect_stock_batch(
            symbols=symbols,
            out_dir=out_dir,
            category=batch_name,
            asset_type="stock",
        )

    # -------------------------------------------------------------------------
    # 내부 배치 수집기 (지수/선물용 & 주식/ETF용)
    # -------------------------------------------------------------------------
    def _collect_index_like_batch(
        self,
        *,
        symbols_map: dict[str, str],
        out_dir: Path,
        category: str,
        asset_type: str,
    ) -> list[dict[str, Any]]:
        checkpoint_path = out_dir / "checkpoint.json"
        completed = _load_checkpoint(checkpoint_path) if self.config.resume else set()
        results_summary: list[dict[str, Any]] = []

        for code, desc in symbols_map.items():
            if self.config.resume and code in completed:
                results_summary.append({"symbol": code, "label": desc, "status": "skipped_resume"})
                continue

            try:
                if self.config.freq == "daily":
                    res = self.client.fetch_overseas_index_daily_chart(
                        code,
                        start_date=self.config.start_date,
                        end_date=self.config.end_date,
                        max_pages=self.config.max_pages_per_symbol,
                        asset_type=asset_type,
                    )
                else:
                    res = self.client.fetch_overseas_index_minute_chart(
                        code,
                        start_date=self.config.start_date,
                        end_date=self.config.end_date,
                    )
                    res.asset_type = asset_type

                saved_path: Path | None = None
                if not res.df.empty:
                    out_file = out_dir / f"{_sanitize_filename(code)}{self._ext()}"
                    saved_path = _save_dataframe(res.df, out_file, self.config.output_format)

                results_summary.append(
                    self._summarize_result(res, saved_path=saved_path, label=desc)
                )
                completed.add(code)
                _save_checkpoint(checkpoint_path, completed)
            except KeyboardInterrupt:
                _save_checkpoint(checkpoint_path, completed)
                self._write_summary(out_dir / "summary.json", category, results_summary)
                raise
            except KISAPIError as exc:
                logger.error("[%s] 수집 실패: %s", code, exc)
                results_summary.append(
                    {"symbol": code, "label": desc, "status": "error", "error": str(exc)}
                )

        if self.config.merge_output:
            _merge_category_files(out_dir, self.config.output_format, category)

        self._write_summary(out_dir / "summary.json", category, results_summary)
        return results_summary

    def _collect_stock_batch(
        self,
        *,
        symbols: list[str],
        out_dir: Path,
        category: str,
        asset_type: str,
        labels: dict[str, str] | None = None,
        exchange_map: dict[str, str] | None = None,
        extra_summary_meta: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        checkpoint_path = out_dir / "checkpoint.json"
        completed = _load_checkpoint(checkpoint_path) if self.config.resume else set()
        results_summary: list[dict[str, Any]] = []

        if completed:
            logger.info("이어받기 활성화: 기존 완료 종목 %d개는 건너뜁니다.", len(completed))

        progress = tqdm(symbols, desc=f"Collecting {category}", unit="sym")
        for idx, sym in enumerate(progress, start=1):
            excd = (exchange_map or {}).get(sym, self.config.exchange_code)
            progress.set_postfix_str(f"{excd}:{sym}")
            label = (labels or {}).get(sym, "")

            if self.config.resume and sym in completed:
                results_summary.append(
                    {"symbol": sym, "exchange": excd, "label": label, "status": "skipped_resume"}
                )
                continue

            try:
                if self.config.freq == "daily":
                    res = self.client.fetch_overseas_stock_daily_chart(
                        sym,
                        exchange_code=excd,
                        start_date=self.config.start_date,
                        end_date=self.config.end_date,
                        adjusted=self.config.adjusted_price,
                        max_pages=self.config.max_pages_per_symbol,
                        asset_type=asset_type,
                    )
                else:
                    res = self.client.fetch_overseas_stock_minute_chart(
                        sym,
                        exchange_code=excd,
                        interval_minutes=self.config.interval_minutes,
                        start_date=self.config.start_date,
                        end_date=self.config.end_date,
                        include_prev_day=self.config.include_prev_day,
                        records_per_call=self.config.records_per_call,
                        max_pages=self.config.max_pages_per_symbol,
                        asset_type=asset_type,
                    )

                saved_path: Path | None = None
                if not res.df.empty:
                    out_file = out_dir / f"{_sanitize_filename(sym)}{self._ext()}"
                    saved_path = _save_dataframe(res.df, out_file, self.config.output_format)

                item = self._summarize_result(res, saved_path=saved_path, label=label)
                item["exchange"] = excd
                results_summary.append(item)

                completed.add(sym)
                if idx % 5 == 0 or idx == len(symbols):
                    _save_checkpoint(checkpoint_path, completed)

            except KeyboardInterrupt:
                _save_checkpoint(checkpoint_path, completed)
                self._write_summary(
                    out_dir / "summary.json", category, results_summary, extra_meta=extra_summary_meta
                )
                logger.warning("사용자 중단(Ctrl+C) 감지 -> 체크포인트를 저장하고 종료합니다.")
                raise
            except KISAPIError as exc:
                logger.error("[%s:%s] API 오류: %s", excd, sym, exc)
                results_summary.append(
                    {"symbol": sym, "exchange": excd, "label": label, "status": "error", "error": str(exc)}
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s:%s] 예기치 못한 오류: %s", excd, sym, exc)
                results_summary.append(
                    {"symbol": sym, "exchange": excd, "label": label, "status": "error", "error": str(exc)}
                )

        _save_checkpoint(checkpoint_path, completed)
        if self.config.merge_output:
            _merge_category_files(out_dir, self.config.output_format, category)
        self._write_summary(
            out_dir / "summary.json", category, results_summary, extra_meta=extra_summary_meta
        )
        return results_summary

    @staticmethod
    def _summarize_result(
        res: FetchResult,
        *,
        saved_path: Path | None,
        label: str = "",
    ) -> dict[str, Any]:
        return {
            "symbol": res.symbol,
            "label": label,
            "asset_type": res.asset_type,
            "status": "ok" if res.filtered_rows > 0 else "empty",
            "pages_fetched": res.pages_fetched,
            "raw_rows": res.raw_rows,
            "filtered_rows": res.filtered_rows,
            "earliest_local_dt": res.earliest_local_dt,
            "latest_local_dt": res.latest_local_dt,
            "reached_server_limit": res.reached_server_limit,
            "truncated_before_start": res.truncated_before_start,
            "saved_path": str(saved_path) if saved_path else None,
        }

    def _write_summary(
        self,
        path: Path,
        category: str,
        items: list[dict[str, Any]],
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok_count = sum(1 for x in items if x.get("status") == "ok")
        empty_count = sum(1 for x in items if x.get("status") == "empty")
        err_count = sum(1 for x in items if x.get("status") == "error")
        skipped_count = sum(1 for x in items if x.get("status") == "skipped_resume")
        truncated_count = sum(1 for x in items if x.get("truncated_before_start"))

        report: dict[str, Any] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "category": category,
            "freq": self.config.freq,
            "adjusted_price": self.config.adjusted_price,
            "start_date": self.config.start_date,
            "end_date": self.config.end_date,
            "interval_minutes": self.config.interval_minutes if self.config.freq == "minute" else None,
            "counts": {
                "total": len(items),
                "ok": ok_count,
                "empty": empty_count,
                "error": err_count,
                "skipped_resume": skipped_count,
                "truncated_before_start": truncated_count,
            },
            "items": items,
        }
        if extra_meta:
            report["meta"] = extra_meta
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "[%s 요약] 총=%d, 성공=%d, 빈결과=%d, 오류=%d, 이어받기건너뜀=%d, 시작일이후상장/한계=%d -> %s",
            category,
            len(items),
            ok_count,
            empty_count,
            err_count,
            skipped_count,
            truncated_count,
            path,
        )


# 하위 호환 별칭
NasdaqMinuteCollector = NasdaqDataCollector


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="한국투자증권(KIS) Open API 기반 나스닥 선물/지수/ETF/나스닥100 구성종목 수집기",
    )
    parser.add_argument(
        "--freq",
        choices=("daily", "minute"),
        default=None,
        help="수집 주기: daily(수정주가 일봉, 기본값) 또는 minute(분봉, 최근 약 1개월 보관)",
    )
    parser.add_argument(
        "--target",
        choices=(
            "all",
            "futures",
            "indices",
            "etfs",
            "index_proxies",
            "nasdaq100",
            "nasdaq_stocks",
            "custom",
        ),
        default="all",
        help=(
            "수집 대상 (기본값: all = futures + indices + etfs + nasdaq100): "
            "futures(나스닥100 선물 ENXH), "
            "indices(나스닥100 지수 NDX + 나스닥종합 COMP), "
            "etfs(나스닥100 ETF QQQ + 나스닥종합 ETF ONEQ), "
            "nasdaq100(나스닥100 구성종목 전체 101개), "
            "nasdaq_stocks(나스닥 전체 상장종목 약 3900개), "
            "custom(--tickers 또는 --tickers-file)"
        ),
    )
    parser.add_argument(
        "--start",
        dest="start_date",
        default=None,
        help="수집 시작일 (미국 현지 기준, 기본값: config.py의 2011-01-01, 'none' 입력 시 제한 해제)",
    )
    parser.add_argument(
        "--end",
        dest="end_date",
        default=None,
        help="수집 종료일 (미국 현지 기준, 기본값: config.py의 2026-11-30, 'none' 입력 시 최신까지)",
    )
    parser.add_argument(
        "--unadjusted",
        action="store_true",
        help="일봉 조회 시 수정주가 미반영(MODP=0)으로 수집 (기본은 수정주가 MODP=1)",
    )
    parser.add_argument(
        "--current-only",
        action="store_true",
        help="나스닥 100 수집 시 과거 편출 종목을 제외하고 현재 편입 종목(101개)만 수집 (기본은 과거 편출 종목 포함)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="--freq minute일 때 분봉 간격(분). 예: 1, 5, 30, 60 (기본값 1)",
    )
    parser.add_argument(
        "--security-types",
        default=None,
        help="--target nasdaq_stocks일 때 마스터 필터(stis): 기본 '2'(주식만), '2,3'(주식+ETF), 'all'",
    )
    parser.add_argument(
        "--tickers-file",
        default=None,
        help="--target custom일 때 사용할 티커 목록 파일 경로(.txt 또는 .csv)",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="--target custom일 때 쉼표로 구분한 티커 직접 입력 (예: AAPL,NVDA,MSFT)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="nasdaq100 또는 nasdaq_stocks 수집 시 앞에서부터 N개 종목만 수집 (테스트용)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="nasdaq100 또는 nasdaq_stocks 수집 시 시작 인덱스 (분할 수집용)",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("parquet", "csv"),
        default=None,
        help="저장 형식 (기본값: parquet, 또는 csv)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="카테고리별 수집 완료 후 모든 종목을 합친 통합 파일(_merged_*.parquet/.csv) 추가 생성",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=None,
        help="초당 최대 API 호출 횟수 (실전 안정 권장값: 5)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="체크포인트를 무시하고 처음부터 다시 수집",
    )
    parser.add_argument(
        "--refresh-master",
        action="store_true",
        help="마스터 파일(nasmst.cod / nasdaq100_constituents.csv)을 새로 다운로드",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="데이터 저장 루트 디렉토리 (기본값: ./data)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="API 호출 없이 설정 및 수집 대상 종목 수만 확인",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="로그 레벨",
    )
    return parser


def _resolve_date_arg(cli_value: str | None, default_value: str | None) -> str | None:
    if cli_value is None:
        return default_value
    if cli_value.strip().lower() in ("none", "null", ""):
        return None
    return cli_value.strip()


def _parse_security_types(raw: str | None, default_types: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return default_types
    cleaned = raw.strip().lower()
    if cleaned in ("all", "*"):
        return ()
    return tuple(tok.strip() for tok in raw.split(",") if tok.strip())


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = CollectorConfig()
    if args.freq is not None:
        cfg.freq = args.freq
    cfg.start_date = _resolve_date_arg(args.start_date, cfg.start_date)
    cfg.end_date = _resolve_date_arg(args.end_date, cfg.end_date)
    cfg.adjusted_price = not args.unadjusted
    cfg.include_removed = not args.current_only
    if args.interval is not None:
        cfg.interval_minutes = args.interval
    if args.output_format is not None:
        cfg.output_format = args.output_format
    if args.rate_limit is not None:
        cfg.rate_limit_per_sec = args.rate_limit
    if args.data_dir is not None:
        cfg.data_dir = Path(args.data_dir)
    cfg.security_types = _parse_security_types(args.security_types, cfg.security_types)
    cfg.resume = not args.no_resume
    cfg.refresh_master = args.refresh_master
    cfg.merge_output = args.merge

    start_dt = parse_boundary_datetime(cfg.start_date, is_end=False)
    end_dt = parse_boundary_datetime(cfg.end_date, is_end=True)
    if start_dt and end_dt and start_dt > end_dt:
        parser.error(f"시작일({cfg.start_date})이 종료일({cfg.end_date})보다 늦습니다.")

    custom_symbols: list[str] = []
    if args.target == "custom":
        if args.tickers_file:
            custom_symbols.extend(load_tickers_from_file(args.tickers_file))
        if args.tickers:
            custom_symbols.extend(
                [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            )
        custom_symbols = list(dict.fromkeys(custom_symbols))
        if not custom_symbols:
            parser.error("--target custom 사용 시 --tickers-file 또는 --tickers를 지정해야 합니다.")

    if args.dry_run:
        logger.info("=== DRY RUN 설정 확인 ===")
        logger.info("수집 주기(--freq): %s (수정주가=%s)", cfg.freq, cfg.adjusted_price)
        logger.info("대상(--target): %s", args.target)
        logger.info("수집 기간: %s ~ %s", cfg.start_date or "earliest", cfg.end_date or "latest")
        logger.info("저장 경로: %s (형식: %s, 병합: %s)", cfg.data_dir, cfg.output_format, cfg.merge_output)
        logger.info("호출 제한: %.1f req/s", cfg.rate_limit_per_sec)
        if args.target in ("all", "futures"):
            logger.info("나스닥100 선물 대상: %s", cfg.futures_symbols)
        if args.target in ("all", "indices"):
            logger.info("나스닥 지수 대상: %s", cfg.index_symbols)
        if args.target in ("all", "etfs", "index_proxies"):
            logger.info("나스닥 ETF 대상: %s", cfg.etf_symbols)
        if args.target in ("all", "nasdaq100"):
            if cfg.include_removed:
                hist = load_nasdaq100_historical(
                    start_date=cfg.start_date,
                    end_date=cfg.end_date,
                    cache_dir=cfg.data_dir / "master",
                    force_refresh=cfg.refresh_master,
                )
                df_u = hist.collectible_df
                sliced = df_u["symbol"].tolist()[args.offset :]
                if args.limit:
                    sliced = sliced[: args.limit]
                logger.info(
                    "나스닥 100 역사적 구성종목(과거 편출 포함): KIS 수집 가능 %d개 (NAS=%d, NYS=%d) -> 실행 대상 %d개",
                    len(df_u),
                    int((df_u["exchange"] == "NAS").sum()),
                    int((df_u["exchange"] == "NYS").sum()),
                    len(sliced),
                )
                logger.info(
                    "  * 멤버십 구간 CSV: %s",
                    hist.membership_path,
                )
                logger.info(
                    "  * 상장폐지/미지원 리포트(%d개): %s",
                    hist.unavailable_df["historical_symbol"].nunique(),
                    hist.unavailable_path,
                )
            else:
                df_n100 = load_nasdaq100_constituents(
                    cache_dir=cfg.data_dir / "master",
                    force_refresh=cfg.refresh_master,
                )
                sliced = df_n100["symbol"].tolist()[args.offset :]
                if args.limit:
                    sliced = sliced[: args.limit]
                logger.info("나스닥 100 현재 구성종목: 전체 %d개 -> 실행 대상 %d개 (예시: %s)", len(df_n100), len(sliced), sliced[:10])
        if args.target == "nasdaq_stocks":
            df_master = load_nasdaq_symbols(
                cache_dir=cfg.data_dir / "master",
                security_types=cfg.security_types,
                force_refresh=cfg.refresh_master,
            )
            sliced = df_master["symb"].tolist()[args.offset :]
            if args.limit:
                sliced = sliced[: args.limit]
            logger.info("나스닥 마스터 전체 종목: %d개 -> 실행 대상 %d개", len(df_master), len(sliced))
        if args.target == "custom":
            logger.info("커스텀 티커: %d개 (예시: %s)", len(custom_symbols), custom_symbols[:10])
        return 0

    client = KISClient(
        token_cache_path=cfg.token_cache_path,
        rate_limit_per_sec=cfg.rate_limit_per_sec,
        timeout_sec=cfg.request_timeout_sec,
        max_retries=cfg.max_retries,
    )
    collector = NasdaqDataCollector(client, cfg)

    if args.target in ("all", "futures"):
        collector.collect_futures()
    if args.target in ("all", "indices"):
        collector.collect_indices()
    if args.target in ("all", "etfs", "index_proxies"):
        collector.collect_etfs()
    if args.target in ("all", "nasdaq100"):
        collector.collect_nasdaq100(limit=args.limit, offset=args.offset)
    if args.target == "nasdaq_stocks":
        collector.collect_nasdaq_stocks(limit=args.limit, offset=args.offset)
    if args.target == "custom":
        collector.collect_custom_symbols(custom_symbols)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
