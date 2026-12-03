"""Databento Historical API 기반 CME Globex 30-Day Fed Funds Futures(ZQ) 및 FRED EFFR 수집 모듈.

주요 기능:
1. Databento `GLBX.MDP3`에서 `ZQ.FUT`(stype_in="parent")의 `statistics`(공식 정산가 SETTLEMENT_PRICE)
   및 `ohlcv-1d` 수집 (2010-06-06 UTC 이후 전체 지원 -> 2011~2026 전 구간 커버)
2. 실행 전 `metadata.get_cost()`로 예상 과금($) 사전 확인 기능 제공
3. CME 만기월물 심볼 파싱 (1자리 연도 `ZQF5` 및 2자리 연도 `ZQF25` 모두 지원, 스프레드 자동 제외)
4. FRED 공개 CSV(`DFF`, `DFEDTARU`, `DFEDTARL`)에서 일별 EFFR 및 기준금리 상·하단 자동 수집 (API 키 불필요)
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATABENTO_DATASET = "GLBX.MDP3"
DATABENTO_ZQ_PARENT = "ZQ.FUT"

# CME 선물 만기월 코드 (F=1월 .. Z=12월)
CME_MONTH_CODES: dict[str, int] = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}

# 아웃라이트 월물만 매칭 (예: ZQF5, ZQZ24 — 스프레드 ZQF24-ZQG24 제외)
ZQ_OUTRIGHT_RE = re.compile(r"^ZQ([FGHJKMNQUVXZ])(\d{1,2})$")

# Databento StatType 정수 코드 (databento 0.92.0 기준)
STAT_TYPE_SETTLEMENT_PRICE = 3
STAT_TYPE_CLEARED_VOLUME = 6
STAT_TYPE_OPEN_INTEREST = 9

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_SERIES: dict[str, str] = {
    "effr": "DFF",           # Daily Effective Federal Funds Rate (%)
    "target_upper": "DFEDTARU",  # Federal Funds Target Range - Upper Limit (%)
    "target_lower": "DFEDTARL",  # Federal Funds Target Range - Lower Limit (%)
}


def parse_zq_contract_ym(symbol: str, ref_trade_date: str | date) -> str | None:
    """CME ZQ 아웃라이트 선물 심볼을 만기 연월(`YYYY-MM`)로 변환합니다.

    스프레드(예: `ZQF24-ZQG24`)나 옵션 등은 `None`을 반환합니다.
    CME Globex 과거 데이터는 1자리 연도(`ZQF5`)와 2자리 연도(`ZQF25`)가 혼재하므로
    거래일(`ref_trade_date`) 기준으로 가장 가까운 유효 만기 연도를 결정합니다.
    """
    m = ZQ_OUTRIGHT_RE.match(str(symbol).strip().upper())
    if not m:
        return None
    month = CME_MONTH_CODES[m.group(1)]
    yr_str = m.group(2)

    if isinstance(ref_trade_date, str):
        ref_year = int(ref_trade_date[:4])
        ref_month = int(ref_trade_date[5:7])
    else:
        ref_year = ref_trade_date.year
        ref_month = ref_trade_date.month

    if len(yr_str) == 2:
        year = 2000 + int(yr_str)
    else:
        # 1자리 연도: ZQ 선물은 최대 약 3~5년 앞 만기까지 거래되며 만기월 직전까지만 유효
        digit = int(yr_str)
        decade = (ref_year // 10) * 10
        candidates = [decade - 10 + digit, decade + digit, decade + 10 + digit]
        # 거래월과 같거나 이후(최대 1개월 과거 허용) 중 가장 가까운 연도 선택
        valid = [
            y for y in candidates if (y * 12 + month) >= (ref_year * 12 + ref_month - 1)
        ]
        year = min(valid) if valid else (decade + digit)

    return f"{year:04d}-{month:02d}"


def _scale_price_if_fixed(series: pd.Series) -> pd.Series:
    """Databento 고정소수점(1e9 스케일)으로 반환된 경우 float으로 안전 보정합니다."""
    vals = pd.to_numeric(series, errors="coerce")
    finite = vals[np.isfinite(vals) & (vals != 0)]
    if not finite.empty and float(finite.abs().median()) > 1000.0:
        return vals / 1e9
    return vals


def normalize_zq_statistics_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Databento `statistics` DataFrame에서 ZQ 아웃라이트 일별 공식 정산가·미결제약정·거래량을 추출합니다."""
    if raw_df.empty:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "symbol",
                "contract_ym",
                "settle_price",
                "implied_rate",
                "cleared_volume",
                "open_interest",
            ]
        )

    df = raw_df.reset_index()
    # 타임스탬프 컬럼 결정 (ts_event 우선)
    ts_col = "ts_event" if "ts_event" in df.columns else ("ts_recv" if "ts_recv" in df.columns else df.columns[0])
    ts_utc = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    # CME ZQ 정산가는 미국 중부/동부 장 마감 기준이므로 America/New_York 날짜 기준 정렬
    df["trade_date"] = ts_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")

    if "symbol" not in df.columns:
        raise ValueError("Databento statistics 응답에 'symbol' 컬럼이 없습니다 (map_symbols=True 필요).")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df[df["symbol"].str.match(ZQ_OUTRIGHT_RE)].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "symbol",
                "contract_ym",
                "settle_price",
                "implied_rate",
                "cleared_volume",
                "open_interest",
            ]
        )

    df["stat_type_int"] = pd.to_numeric(df["stat_type"], errors="coerce")
    df["price_num"] = _scale_price_if_fixed(df["price"]) if "price" in df.columns else np.nan
    df["qty_num"] = pd.to_numeric(df["quantity"], errors="coerce") if "quantity" in df.columns else np.nan

    # 공식 정산가 (stat_type == 3, 0 < price <= 105 범위 정상값만; 동일 날짜 복수 업데이트 시 최종값)
    settle = df[
        (df["stat_type_int"] == STAT_TYPE_SETTLEMENT_PRICE)
        & df["price_num"].notna()
        & (df["price_num"] > 50.0)
        & (df["price_num"] <= 105.0)
    ].sort_values(ts_col)
    settle_daily = (
        settle.groupby(["trade_date", "symbol"], as_index=False)
        .last()[["trade_date", "symbol", "price_num"]]
        .rename(columns={"price_num": "settle_price"})
    )

    vol = df[(df["stat_type_int"] == STAT_TYPE_CLEARED_VOLUME) & df["qty_num"].notna()].sort_values(ts_col)
    vol_daily = (
        vol.groupby(["trade_date", "symbol"], as_index=False)
        .last()[["trade_date", "symbol", "qty_num"]]
        .rename(columns={"qty_num": "cleared_volume"})
    )

    oi = df[(df["stat_type_int"] == STAT_TYPE_OPEN_INTEREST) & df["qty_num"].notna()].sort_values(ts_col)
    oi_daily = (
        oi.groupby(["trade_date", "symbol"], as_index=False)
        .last()[["trade_date", "symbol", "qty_num"]]
        .rename(columns={"qty_num": "open_interest"})
    )

    merged = settle_daily.merge(vol_daily, on=["trade_date", "symbol"], how="left").merge(
        oi_daily, on=["trade_date", "symbol"], how="left"
    )
    merged["contract_ym"] = [
        parse_zq_contract_ym(s, d) for s, d in zip(merged["symbol"], merged["trade_date"])
    ]
    merged = merged[merged["contract_ym"].notna()].copy()
    merged["implied_rate"] = 100.0 - merged["settle_price"]
    merged = merged.sort_values(["trade_date", "contract_ym", "symbol"]).reset_index(drop=True)
    return merged[
        [
            "trade_date",
            "symbol",
            "contract_ym",
            "settle_price",
            "implied_rate",
            "cleared_volume",
            "open_interest",
        ]
    ]


def normalize_zq_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Databento `ohlcv-1d` DataFrame에서 ZQ 아웃라이트 일봉을 정제합니다."""
    if raw_df.empty:
        return pd.DataFrame(
            columns=["trade_date", "symbol", "contract_ym", "open", "high", "low", "close", "volume", "implied_rate"]
        )

    df = raw_df.reset_index()
    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    ts_utc = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df["trade_date"] = ts_utc.dt.strftime("%Y-%m-%d")
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df[df["symbol"].str.match(ZQ_OUTRIGHT_RE)].copy()
    if df.empty:
        return pd.DataFrame(
            columns=["trade_date", "symbol", "contract_ym", "open", "high", "low", "close", "volume", "implied_rate"]
        )

    for col in ("open", "high", "low", "close"):
        df[col] = _scale_price_if_fixed(df[col])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df[df["close"].notna() & (df["close"] > 50.0) & (df["close"] <= 105.0)].copy()

    df["contract_ym"] = [
        parse_zq_contract_ym(s, d) for s, d in zip(df["symbol"], df["trade_date"])
    ]
    df = df[df["contract_ym"].notna()].copy()
    df["implied_rate"] = 100.0 - df["close"]
    df = (
        df.sort_values(["trade_date", "contract_ym", ts_col])
        .drop_duplicates(subset=["trade_date", "contract_ym"], keep="last")
        .reset_index(drop=True)
    )
    return df[["trade_date", "symbol", "contract_ym", "open", "high", "low", "close", "volume", "implied_rate"]]


def _iter_year_chunks(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """대용량 요청 타임아웃 방지 및 이어받기를 위해 연도 단위로 구간을 분할합니다."""
    s = date.fromisoformat(start_date)
    e = date.fromisoformat(end_date)
    chunks: list[tuple[str, str]] = []
    cur_year = s.year
    while cur_year <= e.year:
        cs = max(s, date(cur_year, 1, 1))
        ce = min(e, date(cur_year, 12, 31))
        # Databento end는 exclusive이므로 하루 더해 전달
        chunks.append((cs.isoformat(), (ce + timedelta(days=1)).isoformat()))
        cur_year += 1
    return chunks


@dataclass
class DatabentoZQClient:
    """Databento Historical API ZQ 선물 수집 클라이언트."""

    api_key: str | None = None
    dataset: str = DATABENTO_DATASET
    parent_symbol: str = DATABENTO_ZQ_PARENT

    def _get_client(self) -> Any:
        try:
            import databento as db
        except ImportError as exc:
            raise ImportError(
                "databento 패키지가 필요합니다: pip install databento"
            ) from exc

        key = self.api_key or os.getenv("DATABENTO_API_KEY", "").strip()
        if not key or key.startswith("your_"):
            raise ValueError(
                "DATABENTO_API_KEY가 설정되지 않았습니다. .env 파일 또는 --api-key로 입력해 주세요."
            )
        return db.Historical(key=key)

    def estimate_cost(
        self,
        *,
        start_date: str,
        end_date: str,
        schemas: tuple[str, ...] = ("statistics", "ohlcv-1d"),
    ) -> dict[str, float]:
        """실제 데이터 다운로드 전 Databento 예상 비용(USD)을 조회합니다."""
        client = self._get_client()
        end_excl = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()
        costs: dict[str, float] = {}
        total = 0.0
        for schema in schemas:
            cost = float(
                client.metadata.get_cost(
                    dataset=self.dataset,
                    symbols=[self.parent_symbol],
                    stype_in="parent",
                    schema=schema,
                    start=start_date,
                    end=end_excl,
                )
            )
            costs[schema] = round(cost, 6)
            total += cost
        costs["total_usd"] = round(total, 6)
        return costs

    def collect_zq_schema(
        self,
        *,
        schema: str,
        start_date: str,
        end_date: str,
        out_dir: Path,
        resume: bool = True,
    ) -> pd.DataFrame:
        """연도별 분할 다운로드 + 체크포인트 캐싱으로 ZQ 데이터를 수집하고 통합 DataFrame을 반환합니다."""
        client = self._get_client()
        chunk_dir = out_dir / f"chunks_{schema.replace('-', '_')}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        frames: list[pd.DataFrame] = []
        for cs, ce_excl in _iter_year_chunks(start_date, end_date):
            yr = cs[:4]
            chunk_path = chunk_dir / f"zq_{schema}_{yr}.parquet"
            if resume and chunk_path.exists():
                logger.info("[ZQ %s %s] 캐시된 연도 파일 로드: %s", schema, yr, chunk_path.name)
                frames.append(pd.read_parquet(chunk_path))
                continue

            logger.info("[ZQ %s %s] Databento 요청 중 (%s ~ %s)...", schema, yr, cs, ce_excl)
            store = client.timeseries.get_range(
                dataset=self.dataset,
                symbols=[self.parent_symbol],
                stype_in="parent",
                schema=schema,
                start=cs,
                end=ce_excl,
            )
            raw_df = store.to_df(map_symbols=True)
            if schema == "statistics":
                clean_df = normalize_zq_statistics_df(raw_df)
            elif schema == "ohlcv-1d":
                clean_df = normalize_zq_ohlcv_df(raw_df)
            else:
                clean_df = raw_df.reset_index()

            clean_df.to_parquet(chunk_path, index=False)
            logger.info("[ZQ %s %s] 저장 완료: %d rows -> %s", schema, yr, len(clean_df), chunk_path.name)
            frames.append(clean_df)

        if not frames:
            return pd.DataFrame()
        combined = pd.concat(frames, ignore_index=True)
        if "trade_date" in combined.columns and "contract_ym" in combined.columns:
            combined = (
                combined.sort_values(["trade_date", "contract_ym"])
                .drop_duplicates(subset=["trade_date", "contract_ym"], keep="last")
                .reset_index(drop=True)
            )
        return combined


def download_fred_effr_and_target(
    *,
    start_date: str,
    end_date: str,
    out_path: Path,
    force_refresh: bool = False,
    timeout_sec: float = 30.0,
) -> pd.DataFrame:
    """FRED 공개 CSV에서 일별 EFFR(`DFF`)과 FOMC 기준금리 상·하단(`DFEDTARU`/`DFEDTARL`)을 수집합니다."""
    if out_path.exists() and not force_refresh:
        logger.info("캐시된 FRED EFFR/기준금리 파일 사용: %s", out_path)
        return pd.read_parquet(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "FOMC-Textmining-Research/1.0"}
    merged: pd.DataFrame | None = None

    for col_name, series_id in FRED_SERIES.items():
        url = FRED_CSV_URL.format(series_id=series_id)
        logger.info("FRED %s (%s) 다운로드 중...", series_id, col_name)
        resp = requests.get(url, headers=headers, timeout=timeout_sec)
        resp.raise_for_status()
        df_s = pd.read_csv(io.StringIO(resp.text))
        date_col = df_s.columns[0]
        val_col = df_s.columns[1]
        df_s = df_s.rename(columns={date_col: "date", val_col: col_name})
        df_s["date"] = df_s["date"].astype(str).str.strip()
        df_s[col_name] = pd.to_numeric(df_s[col_name], errors="coerce")
        df_s = df_s[(df_s["date"] >= start_date) & (df_s["date"] <= end_date)].copy()
        merged = df_s if merged is None else merged.merge(df_s, on="date", how="outer")

    assert merged is not None
    merged = merged.sort_values("date").reset_index(drop=True)
    # 주말/공휴일 공백 보정을 위해 전일 값 forward-fill된 보조 컬럼도 함께 제공
    for col_name in FRED_SERIES:
        merged[col_name] = merged[col_name].ffill()
    merged["target_mid"] = (merged["target_lower"] + merged["target_upper"]) / 2.0

    merged.to_parquet(out_path, index=False)
    logger.info("FRED EFFR/기준금리 저장 완료: %d rows -> %s", len(merged), out_path)
    return merged


def save_zq_metadata(meta: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
