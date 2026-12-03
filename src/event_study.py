"""FOMC 이벤트 × 나스닥 벤치마크(선물/지수/ETF) & 시점별 나스닥100 구성종목 매핑 및 CAR 산출 모듈.

주요 기능:
1. 미국 정규장 거래일 캘린더(QQQ/COMP 4,001거래일) 기준으로 전 자산(ENXH/NDX/COMP/QQQ/ONEQ + 190종목) 정렬
2. 모든 종목(벤치마크 & 시점별 나스닥100 구성종목) 동일하게 양측 ±20거래일(tau = -20 .. +20) 일별 패널 생성
3. 양측 2, 5, 10, 20거래일 기준 구간별 누적수익률(CR), 변동성, 초과수익률(AR) 및 누적초과수익률(CAR) 산출:
   - 벤치마크: Constant Mean Return Model CAR (추정윈도우 [-120, -21] 평균수익률 차감) + vs COMP 초과수익률
   - 개별종목:
     (1) Market-Adjusted CAR: AR_mkt = R_i - R_NDX
     (2) Market Model (OLS) CAR: 추정윈도우 [-120, -21]에서 R_i = alpha + beta * R_NDX 추정 후
         AR_mm = R_i - (alpha + beta * R_NDX)
4. 시점별 나스닥 100 멤버십(opt_in <= effective_trading_date < opt_out) 기반 생존편향 완화 매핑 및 커버리지 기록
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.fomc_parser import parse_fomc_transcripts

logger = logging.getLogger(__name__)

DEFAULT_WINDOWS: tuple[int, ...] = (2, 5, 10, 20)
DEFAULT_EST_START: int = -120
DEFAULT_EST_END: int = -21
DEFAULT_MIN_EST_OBS: int = 40

BENCHMARK_META: dict[str, tuple[str, str]] = {
    "ENXH": ("futures", "E_MINI_NASDAQ_100_FUTURES"),
    "NDX": ("index", "NASDAQ_100_INDEX"),
    "COMP": ("index", "NASDAQ_COMPOSITE_INDEX"),
    "QQQ": ("etf", "NASDAQ_100_ETF"),
    "ONEQ": ("etf", "NASDAQ_COMPOSITE_ETF"),
}


@dataclass
class PreparedSymbolSeries:
    """미국 거래일 캘린더(길이 T)에 1:1 정렬된 종목별 시계열 배열."""

    symbol: str
    exchange: str
    asset_group: str
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    daily_ret: np.ndarray
    log_ret: np.ndarray
    gap_ret: np.ndarray
    intraday_ret: np.ndarray
    hl_range: np.ndarray
    parkinson_var: np.ndarray
    gk_var: np.ndarray
    vol_ratio: np.ndarray


@dataclass
class EventStudyOutputs:
    """FOMC 이벤트 스터디 매핑 결과 데이터프레임 묶음."""

    events_df: pd.DataFrame
    documents_df: pd.DataFrame
    benchmark_window_df: pd.DataFrame
    benchmark_summary_df: pd.DataFrame
    constituent_window_df: pd.DataFrame
    constituent_summary_df: pd.DataFrame


def prepare_aligned_series(
    df: pd.DataFrame,
    cal_dates: list[str],
    *,
    symbol: str,
    exchange: str,
    asset_group: str,
) -> PreparedSymbolSeries:
    """종목 OHLCV DataFrame을 기준 거래일 캘린더에 정렬하고 수익률·변동성 파생 배열을 생성합니다."""
    sub = df.drop_duplicates(subset=["date"], keep="last").set_index("date")
    aligned = sub.reindex(cal_dates)

    open_arr = pd.to_numeric(aligned["open"], errors="coerce").to_numpy(dtype=np.float64)
    high_arr = pd.to_numeric(aligned["high"], errors="coerce").to_numpy(dtype=np.float64)
    low_arr = pd.to_numeric(aligned["low"], errors="coerce").to_numpy(dtype=np.float64)
    close_arr = pd.to_numeric(aligned["close"], errors="coerce").to_numpy(dtype=np.float64)
    vol_arr = (
        pd.to_numeric(aligned["volume"], errors="coerce").to_numpy(dtype=np.float64)
        if "volume" in aligned.columns
        else np.full(len(cal_dates), np.nan, dtype=np.float64)
    )

    # 0 이하의 비정상 가격 방지
    valid_close = np.where(close_arr > 0, close_arr, np.nan)
    valid_open = np.where(open_arr > 0, open_arr, np.nan)
    valid_high = np.where((high_arr > 0) & (low_arr > 0) & (high_arr >= low_arr), high_arr, np.nan)
    valid_low = np.where((high_arr > 0) & (low_arr > 0) & (high_arr >= low_arr), low_arr, np.nan)

    prev_close = np.empty_like(valid_close)
    prev_close[0] = np.nan
    prev_close[1:] = valid_close[:-1]

    ln2 = float(np.log(2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_ret = valid_close / prev_close - 1.0
        log_ret = np.log(valid_close / prev_close)
        gap_ret = valid_open / prev_close - 1.0
        intraday_ret = valid_close / valid_open - 1.0
        hl_range = (valid_high - valid_low) / valid_open
        log_hl = np.log(valid_high / valid_low)
        log_co = np.log(valid_close / valid_open)
        # Parkinson (1980) 일별 분산 추정자: (ln(H/L))^2 / (4 ln 2)
        parkinson_var = (log_hl ** 2) / (4.0 * ln2)
        # Garman-Klass (1980) 일별 분산 추정자: 0.5*(ln(H/L))^2 - (2*ln2 - 1)*(ln(C/O))^2
        gk_raw = 0.5 * (log_hl ** 2) - (2.0 * ln2 - 1.0) * (log_co ** 2)
        gk_var = np.where(np.isfinite(gk_raw), np.maximum(gk_raw, 0.0), np.nan)

    # 20거래일 이동평균 대비 거래량 배수 (이전 20거래일 기준, 당일 미포함 -> Look-ahead 방지)
    vol_series = pd.Series(np.where(vol_arr > 0, vol_arr, np.nan))
    vol_ma20 = vol_series.shift(1).rolling(window=20, min_periods=10).mean().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = np.where((vol_arr > 0) & (vol_ma20 > 0), vol_arr / vol_ma20, np.nan)

    return PreparedSymbolSeries(
        symbol=symbol,
        exchange=exchange,
        asset_group=asset_group,
        open=open_arr,
        high=high_arr,
        low=low_arr,
        close=valid_close,
        volume=vol_arr,
        daily_ret=daily_ret,
        log_ret=log_ret,
        gap_ret=gap_ret,
        intraday_ret=intraday_ret,
        hl_range=hl_range,
        parkinson_var=parkinson_var,
        gk_var=gk_var,
        vol_ratio=vol_ratio,
    )


def _fit_market_model_ols(
    r_stock: np.ndarray,
    r_mkt: np.ndarray,
    *,
    min_obs: int = DEFAULT_MIN_EST_OBS,
) -> tuple[float, float, float, float, int]:
    """추정윈도우에서 R_i = alpha + beta * R_m OLS 회귀를 수행합니다.

    Returns:
        (alpha, beta, r2, resid_std, n_obs)
    """
    mask = np.isfinite(r_stock) & np.isfinite(r_mkt)
    n = int(mask.sum())
    if n < min_obs:
        return np.nan, np.nan, np.nan, np.nan, n

    x = r_mkt[mask]
    y = r_stock[mask]
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-16:
        return np.nan, np.nan, np.nan, np.nan, n

    beta = float(np.dot(dx, dy) / sxx)
    alpha = y_mean - beta * x_mean
    resid = y - (alpha + beta * x)
    sse = float(np.dot(resid, resid))
    sst = float(np.dot(dy, dy))
    r2 = float(1.0 - sse / sst) if sst > 1e-16 else np.nan
    resid_std = float(np.sqrt(sse / max(n - 2, 1)))
    return alpha, beta, r2, resid_std, n


def _window_compound_return(arr: np.ndarray, start_pos: int, end_pos: int) -> float:
    """인덱스 [start_pos, end_pos] (양 끝 포함) 구간의 복리 누적수익률 (전 구간 유효 시 계산)."""
    if start_pos < 0 or end_pos >= len(arr) or start_pos > end_pos:
        return np.nan
    seg = arr[start_pos : end_pos + 1]
    if not np.all(np.isfinite(seg)):
        return np.nan
    return float(np.prod(1.0 + seg) - 1.0)


def _window_sum(arr: np.ndarray, start_pos: int, end_pos: int) -> float:
    """인덱스 [start_pos, end_pos] (양 끝 포함) 구간의 합계 (표준 CAR = sum(AR), 전 구간 유효 시 계산)."""
    if start_pos < 0 or end_pos >= len(arr) or start_pos > end_pos:
        return np.nan
    seg = arr[start_pos : end_pos + 1]
    if not np.all(np.isfinite(seg)):
        return np.nan
    return float(np.sum(seg))


def _window_std(arr: np.ndarray, start_pos: int, end_pos: int) -> float:
    """인덱스 [start_pos, end_pos] 구간의 표본 표준편차(일별 변동성)."""
    if start_pos < 0 or end_pos >= len(arr) or end_pos - start_pos < 1:
        return np.nan
    seg = arr[start_pos : end_pos + 1]
    if not np.all(np.isfinite(seg)):
        return np.nan
    return float(np.std(seg, ddof=1))


def _window_range_vol(var_arr: np.ndarray, start_pos: int, end_pos: int) -> float:
    """인덱스 [start_pos, end_pos] 구간의 일별 range 기반 변동성 sqrt(mean(var))."""
    if start_pos < 0 or end_pos >= len(var_arr) or start_pos > end_pos:
        return np.nan
    seg = var_arr[start_pos : end_pos + 1]
    if not np.all(np.isfinite(seg)):
        return np.nan
    mean_v = float(np.mean(seg))
    return float(np.sqrt(max(mean_v, 0.0)))


def _window_mfe_mae(
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    anchor_close: float,
    start_pos: int,
    end_pos: int,
) -> tuple[float, float]:
    """기준 종가(anchor_close) 대비 [start_pos, end_pos] 구간의 MFE(최대 유리 변동) 및 MAE(최대 불리 변동)."""
    if (
        not np.isfinite(anchor_close)
        or anchor_close <= 0
        or start_pos < 0
        or end_pos >= len(high_arr)
        or start_pos > end_pos
    ):
        return np.nan, np.nan
    h_seg = high_arr[start_pos : end_pos + 1]
    l_seg = low_arr[start_pos : end_pos + 1]
    if not (np.all(np.isfinite(h_seg)) and np.all(np.isfinite(l_seg))):
        return np.nan, np.nan
    mfe = float(np.max(h_seg) / anchor_close - 1.0)
    mae = float(np.min(l_seg) / anchor_close - 1.0)
    return mfe, mae


def _cum_ar_anchored(ar_win: np.ndarray, anchor_idx: int) -> np.ndarray:
    """윈도우 내 AR 배열을 기준 시점(anchor_idx, 예: tau=-1 또는 tau=0) = 0.0으로 누적합니다.

    - tau > anchor_idx: sum(ar[anchor_idx+1 .. tau])
    - tau == anchor_idx: 0.0
    - tau < anchor_idx: -sum(ar[tau+1 .. anchor_idx])  (기준 시점 대비 과거 상대 누적)
    """
    n = len(ar_win)
    out = np.full(n, np.nan, dtype=np.float64)
    if anchor_idx < 0 or anchor_idx >= n:
        return out
    out[anchor_idx] = 0.0

    # forward
    running = 0.0
    for i in range(anchor_idx + 1, n):
        if not np.isfinite(ar_win[i]):
            break
        running += ar_win[i]
        out[i] = running

    # backward
    running = 0.0
    for i in range(anchor_idx - 1, -1, -1):
        if not np.isfinite(ar_win[i + 1]):
            break
        running -= ar_win[i + 1]
        out[i] = running
    return out


def _cum_ret_anchored(close_win: np.ndarray, anchor_idx: int) -> np.ndarray:
    """윈도우 내 종가 배열을 기준 시점(anchor_idx) 종가 대비 누적수익률로 변환합니다."""
    out = np.full(len(close_win), np.nan, dtype=np.float64)
    if anchor_idx < 0 or anchor_idx >= len(close_win):
        return out
    base = close_win[anchor_idx]
    if not np.isfinite(base) or base <= 0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        out = close_win / base - 1.0
    return out


def _extract_window_slice(arr: np.ndarray, t0: int, max_tau: int) -> np.ndarray:
    """t0 기준 [-max_tau, +max_tau] 구간(길이 2*max_tau+1)을 경계 패딩(NaN) 포함해 추출합니다."""
    win_len = 2 * max_tau + 1
    out = np.full(win_len, np.nan, dtype=np.float64)
    n_total = len(arr)
    src_start = max(0, t0 - max_tau)
    src_end = min(n_total, t0 + max_tau + 1)
    if src_start >= src_end:
        return out
    dst_start = src_start - (t0 - max_tau)
    dst_end = dst_start + (src_end - src_start)
    out[dst_start:dst_end] = arr[src_start:src_end]
    return out


def _extract_window_dates(cal_dates: list[str], t0: int, max_tau: int) -> list[str | None]:
    win_len = 2 * max_tau + 1
    out: list[str | None] = [None] * win_len
    n_total = len(cal_dates)
    for pos, tau in enumerate(range(-max_tau, max_tau + 1)):
        idx = t0 + tau
        if 0 <= idx < n_total:
            out[pos] = cal_dates[idx]
    return out


def build_fomc_event_study(
    *,
    transcript_dir: Path,
    futures_parquet: Path,
    indices_parquet: Path,
    etfs_parquet: Path,
    constituents_parquet: Path,
    membership_csv: Path,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    est_start: int = DEFAULT_EST_START,
    est_end: int = DEFAULT_EST_END,
    min_est_obs: int = DEFAULT_MIN_EST_OBS,
    extract_text: bool = True,
) -> EventStudyOutputs:
    """FOMC PDF 원문과 나스닥 일봉 데이터를 매핑하여 이벤트 스터디 데이터셋 전체를 구축합니다."""
    windows_sorted = tuple(sorted({int(w) for w in windows if int(w) > 0}))
    max_tau = max(windows_sorted)
    if est_end >= -max_tau:
        raise ValueError(
            f"추정윈도우 종료({est_end})는 이벤트 윈도우 시작(-{max_tau})보다 이전이어야 합니다."
        )

    # 1) 가격 데이터 로드
    logger.info("가격 Parquet 파일 로드 중...")
    df_fut = pd.read_parquet(futures_parquet)
    df_idx = pd.read_parquet(indices_parquet)
    df_etf = pd.read_parquet(etfs_parquet)
    df_const = pd.read_parquet(constituents_parquet)
    df_mem = pd.read_csv(membership_csv)

    # 미국 정규장 기준 거래일 캘린더 (QQQ / COMP 기준)
    qqq_df = df_etf[df_etf["symbol"] == "QQQ"]
    if qqq_df.empty:
        raise ValueError(f"QQQ 데이터를 찾을 수 없습니다: {etfs_parquet}")
    cal_dates = sorted(qqq_df["date"].astype(str).unique().tolist())
    logger.info("미국 정규장 기준 거래일 캘린더 로드: %d거래일 (%s ~ %s)", len(cal_dates), cal_dates[0], cal_dates[-1])

    # 2) FOMC PDF 파싱 & 거래일 캘린더 매핑
    parsed = parse_fomc_transcripts(
        transcript_dir=transcript_dir,
        trading_calendar=cal_dates,
        extract_text=extract_text,
        windows=windows_sorted,
    )
    events_df = parsed.events_df.copy()
    documents_df = parsed.documents_df.copy()
    logger.info(
        "FOMC 이벤트 파싱 완료: 총 %d건 (decision_day=%d, minutes_release=%d)",
        len(events_df),
        int((events_df["event_type"] == "decision_day").sum()),
        int((events_df["event_type"] == "minutes_release").sum()),
    )

    # 3) 벤치마크 5종 정렬 시계열 준비
    bench_frames: dict[str, tuple[pd.DataFrame, str, str]] = {
        "ENXH": (df_fut[df_fut["symbol"] == "ENXH"], "CME", "futures"),
        "NDX": (df_idx[df_idx["symbol"] == "NDX"], "INDEX", "index"),
        "COMP": (df_idx[df_idx["symbol"] == "COMP"], "INDEX", "index"),
        "QQQ": (df_etf[df_etf["symbol"] == "QQQ"], "NAS", "etf"),
        "ONEQ": (df_etf[df_etf["symbol"] == "ONEQ"], "NAS", "etf"),
    }
    bench_series: dict[str, PreparedSymbolSeries] = {}
    for sym, (bdf, ex, grp) in bench_frames.items():
        if bdf.empty:
            logger.warning("벤치마크 심볼 %s 데이터가 비어 있습니다.", sym)
            continue
        bench_series[sym] = prepare_aligned_series(
            bdf,
            cal_dates,
            symbol=sym,
            exchange=ex,
            asset_group=grp,
        )

    if "NDX" not in bench_series or "COMP" not in bench_series:
        raise ValueError("시장 벤치마크 NDX 및 COMP 데이터가 필수입니다.")
    r_ndx_full = bench_series["NDX"].daily_ret
    r_comp_full = bench_series["COMP"].daily_ret

    # 4) 나스닥 100 역사적 구성종목 190종목 정렬 시계열 준비
    const_series: dict[str, PreparedSymbolSeries] = {}
    for sym, grp_df in df_const.groupby("symbol", sort=False):
        ex = str(grp_df["exchange"].iloc[0]) if "exchange" in grp_df.columns else "NAS"
        const_series[str(sym)] = prepare_aligned_series(
            grp_df,
            cal_dates,
            symbol=str(sym),
            exchange=ex,
            asset_group="nasdaq100_constituent",
        )
    logger.info("나스닥 100 구성종목 정렬 시계열 준비 완료: %d종목", len(const_series))

    # 윈도우 내 주요 상대 위치 인덱스
    taus = np.arange(-max_tau, max_tau + 1, dtype=np.int32)
    pos_0 = max_tau       # tau == 0
    pos_m1 = max_tau - 1  # tau == -1
    pos_p1 = max_tau + 1  # tau == +1

    # 5) 벤치마크 이벤트 윈도우 패널 & 요약 테이블 생성
    bench_win_chunks: list[pd.DataFrame] = []
    bench_sum_rows: list[dict[str, Any]] = []

    for ev in events_df.itertuples(index=False):
        t0 = int(ev.trading_day_idx)
        win_dates = _extract_window_dates(cal_dates, t0, max_tau)
        est_s = max(0, t0 + est_start)
        est_e = max(0, t0 + est_end + 1)  # exclusive

        r_comp_win = _extract_window_slice(r_comp_full, t0, max_tau)

        for sym, ser in bench_series.items():
            # Constant Mean Return Model 추정 ([-120, -21])
            est_slice = ser.daily_ret[est_s:est_e]
            est_valid = est_slice[np.isfinite(est_slice)]
            est_obs = int(len(est_valid))
            est_mean = float(est_valid.mean()) if est_obs >= min_est_obs else np.nan
            est_std = float(est_valid.std(ddof=1)) if est_obs >= min_est_obs else np.nan

            open_w = _extract_window_slice(ser.open, t0, max_tau)
            high_w = _extract_window_slice(ser.high, t0, max_tau)
            low_w = _extract_window_slice(ser.low, t0, max_tau)
            close_w = _extract_window_slice(ser.close, t0, max_tau)
            vol_w = _extract_window_slice(ser.volume, t0, max_tau)
            ret_w = _extract_window_slice(ser.daily_ret, t0, max_tau)
            log_ret_w = _extract_window_slice(ser.log_ret, t0, max_tau)
            gap_w = _extract_window_slice(ser.gap_ret, t0, max_tau)
            intra_w = _extract_window_slice(ser.intraday_ret, t0, max_tau)
            hl_w = _extract_window_slice(ser.hl_range, t0, max_tau)
            pk_var_w = _extract_window_slice(ser.parkinson_var, t0, max_tau)
            gk_var_w = _extract_window_slice(ser.gk_var, t0, max_tau)
            vrat_w = _extract_window_slice(ser.vol_ratio, t0, max_tau)

            ar_mean_w = ret_w - est_mean if np.isfinite(est_mean) else np.full_like(ret_w, np.nan)
            ar_comp_w = ret_w - r_comp_win

            cr_m1_w = _cum_ret_anchored(close_w, pos_m1)
            cr_0_w = _cum_ret_anchored(close_w, pos_0)
            car_mean_m1_w = _cum_ar_anchored(ar_mean_w, pos_m1)
            car_mean_0_w = _cum_ar_anchored(ar_mean_w, pos_0)

            bench_win_chunks.append(
                pd.DataFrame(
                    {
                        "event_id": ev.event_id,
                        "meeting_id": ev.meeting_id,
                        "event_type": ev.event_type,
                        "effective_trading_date": ev.effective_trading_date,
                        "symbol": sym,
                        "asset_group": ser.asset_group,
                        "tau": taus,
                        "date": win_dates,
                        "open": open_w,
                        "high": high_w,
                        "low": low_w,
                        "close": close_w,
                        "volume": vol_w,
                        "daily_ret": ret_w,
                        "log_ret": log_ret_w,
                        "gap_ret": gap_w,
                        "intraday_ret": intra_w,
                        "hl_range": hl_w,
                        "parkinson_vol": np.sqrt(np.maximum(pk_var_w, 0.0)),
                        "gk_vol": np.sqrt(np.maximum(gk_var_w, 0.0)),
                        "vol_ratio": vrat_w,
                        "ar_mean_adj": ar_mean_w,
                        "ar_vs_comp": ar_comp_w,
                        "cum_ret_from_m1": cr_m1_w,
                        "cum_ret_from_0": cr_0_w,
                        "car_mean_from_m1": car_mean_m1_w,
                        "car_mean_from_0": car_mean_0_w,
                    }
                )
            )

            # 요약 행 ([-k,-1], -1/0/+1, [-k,+k], [0,+k], [+1,+k] + 연구 설계서 핵심 타깃)
            mfe_5, mae_5 = _window_mfe_mae(high_w, low_w, float(close_w[pos_0]), pos_p1, pos_0 + 5)
            row: dict[str, Any] = {
                "event_id": ev.event_id,
                "meeting_id": ev.meeting_id,
                "event_type": ev.event_type,
                "doc_source": ev.doc_source,
                "release_date": ev.release_date,
                "effective_trading_date": ev.effective_trading_date,
                "is_unscheduled": bool(ev.is_unscheduled),
                "symbol": sym,
                "asset_group": ser.asset_group,
                "est_obs": est_obs,
                "est_mean_ret": est_mean,
                "est_std_ret": est_std,
                # 핵심 3일 (-1, 0, +1)
                "ret_m1": float(ret_w[pos_m1]),
                "gap_0": float(gap_w[pos_0]),
                "intraday_0": float(intra_w[pos_0]),
                "ret_0": float(ret_w[pos_0]),
                "hl_range_0": float(hl_w[pos_0]),
                "parkinson_0": _window_range_vol(pk_var_w, pos_0, pos_0),
                "gk_0": _window_range_vol(gk_var_w, pos_0, pos_0),
                "vol_ratio_0": float(vrat_w[pos_0]),
                "gap_p1": float(gap_w[pos_p1]),
                "intraday_p1": float(intra_w[pos_p1]),
                "ret_p1": float(ret_w[pos_p1]),
                # 연구 설계서 표준 타깃 컬럼 (이벤트일 종가 진입 기준)
                "ret_fwd_1": float(ret_w[pos_p1]),
                "ret_fwd_5": _window_compound_return(ret_w, pos_p1, pos_0 + 5),
                "ret_fwd_10": _window_compound_return(ret_w, pos_p1, pos_0 + 10),
                "mfe_5": mfe_5,
                "mae_5": mae_5,
                "parkinson_5": _window_range_vol(pk_var_w, pos_p1, pos_0 + 5),
                "gk_5": _window_range_vol(gk_var_w, pos_p1, pos_0 + 5),
                "ar_mean_m1": float(ar_mean_w[pos_m1]),
                "ar_mean_0": float(ar_mean_w[pos_0]),
                "ar_mean_p1": float(ar_mean_w[pos_p1]),
                "cr_m1_p1": _window_compound_return(ret_w, pos_m1, pos_p1),
                "car_mean_m1_p1": _window_sum(ar_mean_w, pos_m1, pos_p1),
                "reversal_p1": (
                    bool(ret_w[pos_0] * ret_w[pos_p1] < 0)
                    if np.isfinite(ret_w[pos_0]) and np.isfinite(ret_w[pos_p1])
                    else None
                ),
            }
            for k in windows_sorted:
                # 사전 기조 [-k, -1]
                row[f"pre_cr_{k}d"] = _window_compound_return(ret_w, pos_0 - k, pos_m1)
                row[f"pre_car_mean_{k}d"] = _window_sum(ar_mean_w, pos_0 - k, pos_m1)
                row[f"pre_vol_{k}d"] = _window_std(ret_w, pos_0 - k, pos_m1)
                row[f"pre_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_0 - k, pos_m1)
                row[f"pre_gk_{k}d"] = _window_range_vol(gk_var_w, pos_0 - k, pos_m1)
                # 양측 [-k, +k]
                row[f"sym_cr_{k}d"] = _window_compound_return(ret_w, pos_0 - k, pos_0 + k)
                row[f"sym_car_mean_{k}d"] = _window_sum(ar_mean_w, pos_0 - k, pos_0 + k)
                # 사후 [0, +k] (당일 포함) & [+1, +k] (익일부터 순수 사후 패턴)
                row[f"post0_cr_{k}d"] = _window_compound_return(ret_w, pos_0, pos_0 + k)
                row[f"post0_car_mean_{k}d"] = _window_sum(ar_mean_w, pos_0, pos_0 + k)
                row[f"post0_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_0, pos_0 + k)
                row[f"post0_gk_{k}d"] = _window_range_vol(gk_var_w, pos_0, pos_0 + k)
                row[f"post1_cr_{k}d"] = _window_compound_return(ret_w, pos_p1, pos_0 + k)
                row[f"post1_car_mean_{k}d"] = _window_sum(ar_mean_w, pos_p1, pos_0 + k)
                row[f"post1_vol_{k}d"] = _window_std(ret_w, pos_p1, pos_0 + k)
                row[f"post1_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_p1, pos_0 + k)
                row[f"post1_gk_{k}d"] = _window_range_vol(gk_var_w, pos_p1, pos_0 + k)

            bench_sum_rows.append(row)

    benchmark_window_df = pd.concat(bench_win_chunks, ignore_index=True)
    benchmark_summary_df = pd.DataFrame(bench_sum_rows)
    logger.info(
        "벤치마크 패널/요약 구축 완료: window=%d rows, summary=%d rows",
        len(benchmark_window_df),
        len(benchmark_summary_df),
    )

    # 6) 시점별 나스닥 100 구성종목 패널 & 요약 테이블 + 이벤트별 커버리지 계산
    mem_df = df_mem.copy()
    mem_df["opt_in"] = mem_df["opt_in"].astype(str).str.strip()
    mem_df["opt_out"] = mem_df["opt_out"].fillna("").astype(str).str.strip()
    mem_df["kis_symbol"] = mem_df["kis_symbol"].fillna("").astype(str).str.strip()

    const_win_chunks: list[pd.DataFrame] = []
    const_sum_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []

    for ev in events_df.itertuples(index=False):
        t0 = int(ev.trading_day_idx)
        eff_d = str(ev.effective_trading_date)
        win_dates = _extract_window_dates(cal_dates, t0, max_tau)
        est_s = max(0, t0 + est_start)
        est_e = max(0, t0 + est_end + 1)

        r_mkt_est = r_ndx_full[est_s:est_e]
        r_mkt_win = _extract_window_slice(r_ndx_full, t0, max_tau)

        # 시점별 멤버십 필터: opt_in <= eff_d < opt_out (opt_out 공백이면 현재까지 편입)
        active_mask = (mem_df["opt_in"] <= eff_d) & (
            (mem_df["opt_out"] == "") | (eff_d < mem_df["opt_out"])
        )
        ev_mem = mem_df[active_mask]
        n_official = int(ev_mem["historical_symbol"].nunique())

        # KIS 수집 가능 심볼 중 실제 가격 시계열 보유 종목 (동일 kis_symbol 중복 제거)
        matched_members = (
            ev_mem[ev_mem["kis_symbol"].isin(const_series.keys())]
            .drop_duplicates(subset=["kis_symbol"], keep="first")
        )

        n_matched_t0 = 0
        for mrow in matched_members.itertuples(index=False):
            sym = str(mrow.kis_symbol)
            hist_sym = str(mrow.historical_symbol)
            ser = const_series[sym]

            close_w = _extract_window_slice(ser.close, t0, max_tau)
            ret_w = _extract_window_slice(ser.daily_ret, t0, max_tau)
            # 이벤트 당일(tau=0) 종가 또는 수익률이 없는 종목(미상장/이전 전)은 제외
            if not np.isfinite(close_w[pos_0]) or not np.isfinite(ret_w[pos_0]):
                continue
            n_matched_t0 += 1

            # Market Model OLS ([-120, -21])
            alpha, beta, r2, resid_std, est_obs = _fit_market_model_ols(
                ser.daily_ret[est_s:est_e],
                r_mkt_est,
                min_obs=min_est_obs,
            )

            open_w = _extract_window_slice(ser.open, t0, max_tau)
            high_w = _extract_window_slice(ser.high, t0, max_tau)
            low_w = _extract_window_slice(ser.low, t0, max_tau)
            vol_w = _extract_window_slice(ser.volume, t0, max_tau)
            log_ret_w = _extract_window_slice(ser.log_ret, t0, max_tau)
            gap_w = _extract_window_slice(ser.gap_ret, t0, max_tau)
            intra_w = _extract_window_slice(ser.intraday_ret, t0, max_tau)
            hl_w = _extract_window_slice(ser.hl_range, t0, max_tau)
            pk_var_w = _extract_window_slice(ser.parkinson_var, t0, max_tau)
            gk_var_w = _extract_window_slice(ser.gk_var, t0, max_tau)
            vrat_w = _extract_window_slice(ser.vol_ratio, t0, max_tau)

            ar_mkt_w = ret_w - r_mkt_win
            if np.isfinite(alpha) and np.isfinite(beta):
                ar_mm_w = ret_w - (alpha + beta * r_mkt_win)
            else:
                ar_mm_w = np.full_like(ret_w, np.nan)

            cr_m1_w = _cum_ret_anchored(close_w, pos_m1)
            cr_0_w = _cum_ret_anchored(close_w, pos_0)
            car_mkt_m1_w = _cum_ar_anchored(ar_mkt_w, pos_m1)
            car_mkt_0_w = _cum_ar_anchored(ar_mkt_w, pos_0)
            car_mm_m1_w = _cum_ar_anchored(ar_mm_w, pos_m1)
            car_mm_0_w = _cum_ar_anchored(ar_mm_w, pos_0)

            const_win_chunks.append(
                pd.DataFrame(
                    {
                        "event_id": ev.event_id,
                        "meeting_id": ev.meeting_id,
                        "event_type": ev.event_type,
                        "effective_trading_date": eff_d,
                        "symbol": sym,
                        "historical_symbol": hist_sym,
                        "exchange": ser.exchange,
                        "tau": taus,
                        "date": win_dates,
                        "open": open_w,
                        "high": high_w,
                        "low": low_w,
                        "close": close_w,
                        "volume": vol_w,
                        "daily_ret": ret_w,
                        "log_ret": log_ret_w,
                        "gap_ret": gap_w,
                        "intraday_ret": intra_w,
                        "hl_range": hl_w,
                        "parkinson_vol": np.sqrt(np.maximum(pk_var_w, 0.0)),
                        "gk_vol": np.sqrt(np.maximum(gk_var_w, 0.0)),
                        "vol_ratio": vrat_w,
                        "mkt_ret_ndx": r_mkt_win,
                        "ar_mkt_adj": ar_mkt_w,
                        "ar_mm": ar_mm_w,
                        "cum_ret_from_m1": cr_m1_w,
                        "cum_ret_from_0": cr_0_w,
                        "car_mkt_from_m1": car_mkt_m1_w,
                        "car_mkt_from_0": car_mkt_0_w,
                        "car_mm_from_m1": car_mm_m1_w,
                        "car_mm_from_0": car_mm_0_w,
                    }
                )
            )

            c_mfe_5, c_mae_5 = _window_mfe_mae(high_w, low_w, float(close_w[pos_0]), pos_p1, pos_0 + 5)
            crow: dict[str, Any] = {
                "event_id": ev.event_id,
                "meeting_id": ev.meeting_id,
                "event_type": ev.event_type,
                "doc_source": ev.doc_source,
                "release_date": ev.release_date,
                "effective_trading_date": eff_d,
                "is_unscheduled": bool(ev.is_unscheduled),
                "symbol": sym,
                "historical_symbol": hist_sym,
                "exchange": ser.exchange,
                "est_obs": est_obs,
                "mm_alpha": alpha,
                "mm_beta": beta,
                "mm_r2": r2,
                "mm_resid_std": resid_std,
                # 핵심 3일 (-1, 0, +1)
                "ret_m1": float(ret_w[pos_m1]),
                "gap_0": float(gap_w[pos_0]),
                "intraday_0": float(intra_w[pos_0]),
                "ret_0": float(ret_w[pos_0]),
                "hl_range_0": float(hl_w[pos_0]),
                "parkinson_0": _window_range_vol(pk_var_w, pos_0, pos_0),
                "gk_0": _window_range_vol(gk_var_w, pos_0, pos_0),
                "vol_ratio_0": float(vrat_w[pos_0]),
                "gap_p1": float(gap_w[pos_p1]),
                "intraday_p1": float(intra_w[pos_p1]),
                "ret_p1": float(ret_w[pos_p1]),
                # 연구 설계서 표준 패널 타깃 컬럼 (이벤트일 종가 진입 기준)
                "ret_fwd_1": float(ret_w[pos_p1]),
                "ret_fwd_5": _window_compound_return(ret_w, pos_p1, pos_0 + 5),
                "ret_fwd_10": _window_compound_return(ret_w, pos_p1, pos_0 + 10),
                "mfe_5": c_mfe_5,
                "mae_5": c_mae_5,
                "parkinson_5": _window_range_vol(pk_var_w, pos_p1, pos_0 + 5),
                "gk_5": _window_range_vol(gk_var_w, pos_p1, pos_0 + 5),
                "ar_mkt_m1": float(ar_mkt_w[pos_m1]),
                "ar_mkt_0": float(ar_mkt_w[pos_0]),
                "ar_mkt_p1": float(ar_mkt_w[pos_p1]),
                "ar_mm_m1": float(ar_mm_w[pos_m1]),
                "ar_mm_0": float(ar_mm_w[pos_0]),
                "ar_mm_p1": float(ar_mm_w[pos_p1]),
                "cr_m1_p1": _window_compound_return(ret_w, pos_m1, pos_p1),
                "car_mkt_m1_p1": _window_sum(ar_mkt_w, pos_m1, pos_p1),
                "car_mm_m1_p1": _window_sum(ar_mm_w, pos_m1, pos_p1),
                "reversal_p1": (
                    bool(ret_w[pos_0] * ret_w[pos_p1] < 0)
                    if np.isfinite(ret_w[pos_0]) and np.isfinite(ret_w[pos_p1])
                    else None
                ),
            }
            for k in windows_sorted:
                # 사전 기조 [-k, -1]
                crow[f"pre_cr_{k}d"] = _window_compound_return(ret_w, pos_0 - k, pos_m1)
                crow[f"pre_car_mkt_{k}d"] = _window_sum(ar_mkt_w, pos_0 - k, pos_m1)
                crow[f"pre_car_mm_{k}d"] = _window_sum(ar_mm_w, pos_0 - k, pos_m1)
                crow[f"pre_vol_{k}d"] = _window_std(ret_w, pos_0 - k, pos_m1)
                crow[f"pre_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_0 - k, pos_m1)
                crow[f"pre_gk_{k}d"] = _window_range_vol(gk_var_w, pos_0 - k, pos_m1)
                # 양측 [-k, +k]
                crow[f"sym_cr_{k}d"] = _window_compound_return(ret_w, pos_0 - k, pos_0 + k)
                crow[f"sym_car_mkt_{k}d"] = _window_sum(ar_mkt_w, pos_0 - k, pos_0 + k)
                crow[f"sym_car_mm_{k}d"] = _window_sum(ar_mm_w, pos_0 - k, pos_0 + k)
                # 사후 [0, +k] & [+1, +k]
                crow[f"post0_cr_{k}d"] = _window_compound_return(ret_w, pos_0, pos_0 + k)
                crow[f"post0_car_mkt_{k}d"] = _window_sum(ar_mkt_w, pos_0, pos_0 + k)
                crow[f"post0_car_mm_{k}d"] = _window_sum(ar_mm_w, pos_0, pos_0 + k)
                crow[f"post0_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_0, pos_0 + k)
                crow[f"post0_gk_{k}d"] = _window_range_vol(gk_var_w, pos_0, pos_0 + k)
                crow[f"post1_cr_{k}d"] = _window_compound_return(ret_w, pos_p1, pos_0 + k)
                crow[f"post1_car_mkt_{k}d"] = _window_sum(ar_mkt_w, pos_p1, pos_0 + k)
                crow[f"post1_car_mm_{k}d"] = _window_sum(ar_mm_w, pos_p1, pos_0 + k)
                crow[f"post1_vol_{k}d"] = _window_std(ret_w, pos_p1, pos_0 + k)
                crow[f"post1_parkinson_{k}d"] = _window_range_vol(pk_var_w, pos_p1, pos_0 + k)
                crow[f"post1_gk_{k}d"] = _window_range_vol(gk_var_w, pos_p1, pos_0 + k)

            const_sum_rows.append(crow)

        coverage_rows.append(
            {
                "event_id": ev.event_id,
                "n_official_ndx100_members": n_official,
                "n_matched_ndx100_t0": n_matched_t0,
                "ndx100_coverage_ratio": round(n_matched_t0 / n_official, 4) if n_official > 0 else np.nan,
            }
        )

    cov_df = pd.DataFrame(coverage_rows)
    events_df = events_df.merge(cov_df, on="event_id", how="left")

    constituent_window_df = (
        pd.concat(const_win_chunks, ignore_index=True)
        if const_win_chunks
        else pd.DataFrame()
    )
    constituent_summary_df = pd.DataFrame(const_sum_rows)

    logger.info(
        "구성종목 패널/요약 구축 완료: window=%d rows, summary=%d rows (평균 커버리지=%.1f%%)",
        len(constituent_window_df),
        len(constituent_summary_df),
        float(events_df["ndx100_coverage_ratio"].mean() * 100.0) if not events_df.empty else 0.0,
    )

    return EventStudyOutputs(
        events_df=events_df,
        documents_df=documents_df,
        benchmark_window_df=benchmark_window_df,
        benchmark_summary_df=benchmark_summary_df,
        constituent_window_df=constituent_window_df,
        constituent_summary_df=constituent_summary_df,
    )


def save_event_study_outputs(
    outputs: EventStudyOutputs,
    out_dir: Path,
    *,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    est_start: int = DEFAULT_EST_START,
    est_end: int = DEFAULT_EST_END,
    min_est_obs: int = DEFAULT_MIN_EST_OBS,
) -> dict[str, str]:
    """구축된 이벤트 스터디 테이블 6종을 Parquet으로 저장하고 메타 리포트를 기록합니다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "fomc_events": out_dir / "fomc_events.parquet",
        "fomc_documents": out_dir / "fomc_documents.parquet",
        "event_window_benchmarks": out_dir / "event_window_benchmarks.parquet",
        "event_summary_benchmarks": out_dir / "event_summary_benchmarks.parquet",
        "event_window_constituents": out_dir / "event_window_constituents.parquet",
        "event_summary_constituents": out_dir / "event_summary_constituents.parquet",
    }

    outputs.events_df.to_parquet(paths["fomc_events"], index=False)
    outputs.documents_df.to_parquet(paths["fomc_documents"], index=False)
    outputs.benchmark_window_df.to_parquet(paths["event_window_benchmarks"], index=False)
    outputs.benchmark_summary_df.to_parquet(paths["event_summary_benchmarks"], index=False)
    outputs.constituent_window_df.to_parquet(paths["event_window_constituents"], index=False)
    outputs.constituent_summary_df.to_parquet(paths["event_summary_constituents"], index=False)

    manifest = {
        "windows_trading_days": list(windows),
        "max_tau": max(windows),
        "estimation_window": [est_start, est_end],
        "min_est_obs": min_est_obs,
        "market_benchmark_for_car": "NDX",
        "counts": {
            "fomc_events": len(outputs.events_df),
            "decision_day_events": int((outputs.events_df["event_type"] == "decision_day").sum()),
            "minutes_release_events": int((outputs.events_df["event_type"] == "minutes_release").sum()),
            "press_conference_docs": int((outputs.events_df["doc_source"] == "press_conference").sum()),
            "statement_fallback_docs": int((outputs.events_df["doc_source"] == "statement_fallback").sum()),
            "minutes_docs": int((outputs.events_df["doc_source"] == "minutes").sum()),
            "event_window_benchmarks_rows": len(outputs.benchmark_window_df),
            "event_summary_benchmarks_rows": len(outputs.benchmark_summary_df),
            "event_window_constituents_rows": len(outputs.constituent_window_df),
            "event_summary_constituents_rows": len(outputs.constituent_summary_df),
        },
        "files": {k: str(v) for k, v in paths.items()},
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()} | {"manifest": str(manifest_path)}


def build_price_summaries_for_external_events(
    *,
    external_events_df: pd.DataFrame,
    benchmark_daily_df: pd.DataFrame,
    constituents_daily_df: pd.DataFrame,
    membership_df: pd.DataFrame,
    max_tau: int = 20,
    benchmark_symbols: tuple[str, ...] = ("NDX", "COMP"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """연설(SPEECH)·의회 증언(TESTIMONY) 등 외부 이벤트용 벤치마크·PIT 구성종목 가격 요약을 생성합니다.

    기존 `event_summary_benchmarks` / `event_summary_constituents`와 동일한 핵심 타깃 컬럼
    (`ret_0`, `ar_mkt_0`, `ret_fwd_1/5/10`, `mfe_5`, `mae_5`, `parkinson_0/5`, `gk_0/5`,
    `pre_parkinson_5d/20d`, `pre_gk_5d/20d`)을 산출해 `panel.parquet` 및 Stage 1~4에 바로 결합합니다.
    """
    if external_events_df is None or external_events_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    ndx_df = benchmark_daily_df[benchmark_daily_df["symbol"] == "NDX"]
    if ndx_df.empty:
        raise ValueError("benchmark_daily_df에 NDX 데이터가 필요합니다.")
    cal_dates = sorted(ndx_df["date"].astype(str).unique().tolist())
    cal_idx = {d: i for i, d in enumerate(cal_dates)}

    bench_series: dict[str, PreparedSymbolSeries] = {}
    for sym in benchmark_symbols:
        bdf = benchmark_daily_df[benchmark_daily_df["symbol"] == sym]
        if not bdf.empty:
            bench_series[sym] = prepare_aligned_series(
                bdf, cal_dates, symbol=sym, exchange="INDEX", asset_group="index"
            )
    r_ndx_full = bench_series["NDX"].daily_ret

    const_series: dict[str, PreparedSymbolSeries] = {}
    for sym, grp in constituents_daily_df.groupby("symbol", sort=False):
        ex = str(grp["exchange"].iloc[0]) if "exchange" in grp.columns else "NAS"
        const_series[str(sym)] = prepare_aligned_series(
            grp, cal_dates, symbol=str(sym), exchange=ex, asset_group="nasdaq100_constituent"
        )

    mem_df = membership_df.copy()
    mem_df["opt_in"] = mem_df["opt_in"].astype(str).str.strip()
    mem_df["opt_out"] = mem_df["opt_out"].fillna("").astype(str).str.strip()
    mem_df["kis_symbol"] = mem_df["kis_symbol"].fillna("").astype(str).str.strip()

    pos_0 = max_tau
    pos_m1 = max_tau - 1
    pos_p1 = max_tau + 1

    bench_rows: list[dict[str, Any]] = []
    const_rows: list[dict[str, Any]] = []

    for ev in external_events_df.itertuples(index=False):
        eid = str(ev.event_id)
        eff_d = str(ev.effective_trading_date)
        rel_d = str(ev.event_date)
        etype = str(ev.event_type)
        t0 = cal_idx.get(eff_d)
        if t0 is None:
            continue

        # 1) 벤치마크 요약
        for sym, ser in bench_series.items():
            ret_w = _extract_window_slice(ser.daily_ret, t0, max_tau)
            high_w = _extract_window_slice(ser.high, t0, max_tau)
            low_w = _extract_window_slice(ser.low, t0, max_tau)
            close_w = _extract_window_slice(ser.close, t0, max_tau)
            pk_w = _extract_window_slice(ser.parkinson_var, t0, max_tau)
            gk_w = _extract_window_slice(ser.gk_var, t0, max_tau)
            mfe_5, mae_5 = _window_mfe_mae(high_w, low_w, float(close_w[pos_0]), pos_p1, pos_0 + 5)

            bench_rows.append(
                {
                    "event_id": eid,
                    "meeting_id": str(getattr(ev, "linked_meeting_id", "") or ""),
                    "event_type": etype,
                    "doc_source": etype.lower(),
                    "release_date": rel_d,
                    "effective_trading_date": eff_d,
                    "is_unscheduled": not bool(getattr(ev, "is_scheduled", True)),
                    "symbol": sym,
                    "asset_group": ser.asset_group,
                    "ret_0": float(ret_w[pos_0]),
                    "ret_p1": float(ret_w[pos_p1]),
                    "ret_fwd_1": float(ret_w[pos_p1]),
                    "ret_fwd_5": _window_compound_return(ret_w, pos_p1, pos_0 + 5),
                    "ret_fwd_10": _window_compound_return(ret_w, pos_p1, pos_0 + 10),
                    "mfe_5": mfe_5,
                    "mae_5": mae_5,
                    "parkinson_0": _window_range_vol(pk_w, pos_0, pos_0),
                    "gk_0": _window_range_vol(gk_w, pos_0, pos_0),
                    "parkinson_5": _window_range_vol(pk_w, pos_p1, pos_0 + 5),
                    "gk_5": _window_range_vol(gk_w, pos_p1, pos_0 + 5),
                    "pre_parkinson_5d": _window_range_vol(pk_w, pos_0 - 5, pos_m1),
                    "pre_gk_5d": _window_range_vol(gk_w, pos_0 - 5, pos_m1),
                    "pre_parkinson_20d": _window_range_vol(pk_w, pos_0 - 20, pos_m1),
                    "pre_gk_20d": _window_range_vol(gk_w, pos_0 - 20, pos_m1),
                }
            )

        # 2) PIT 나스닥 100 구성종목 요약
        active_mask = (mem_df["opt_in"] <= eff_d) & (
            (mem_df["opt_out"] == "") | (eff_d < mem_df["opt_out"])
        )
        matched = (
            mem_df[active_mask & mem_df["kis_symbol"].isin(const_series.keys())]
            .drop_duplicates(subset=["kis_symbol"], keep="first")
        )
        r_mkt_0 = float(r_ndx_full[t0]) if np.isfinite(r_ndx_full[t0]) else np.nan

        for mrow in matched.itertuples(index=False):
            sym = str(mrow.kis_symbol)
            ser = const_series[sym]
            close_w = _extract_window_slice(ser.close, t0, max_tau)
            ret_w = _extract_window_slice(ser.daily_ret, t0, max_tau)
            if not np.isfinite(close_w[pos_0]) or not np.isfinite(ret_w[pos_0]):
                continue
            high_w = _extract_window_slice(ser.high, t0, max_tau)
            low_w = _extract_window_slice(ser.low, t0, max_tau)
            pk_w = _extract_window_slice(ser.parkinson_var, t0, max_tau)
            gk_w = _extract_window_slice(ser.gk_var, t0, max_tau)
            mfe_5, mae_5 = _window_mfe_mae(high_w, low_w, float(close_w[pos_0]), pos_p1, pos_0 + 5)

            const_rows.append(
                {
                    "event_id": eid,
                    "meeting_id": str(getattr(ev, "linked_meeting_id", "") or ""),
                    "event_type": etype,
                    "doc_source": etype.lower(),
                    "release_date": rel_d,
                    "effective_trading_date": eff_d,
                    "is_unscheduled": not bool(getattr(ev, "is_scheduled", True)),
                    "symbol": sym,
                    "historical_symbol": str(mrow.historical_symbol),
                    "exchange": ser.exchange,
                    "ret_0": float(ret_w[pos_0]),
                    "ar_mkt_0": float(ret_w[pos_0] - r_mkt_0) if np.isfinite(r_mkt_0) else np.nan,
                    "ret_p1": float(ret_w[pos_p1]),
                    "ret_fwd_1": float(ret_w[pos_p1]),
                    "ret_fwd_5": _window_compound_return(ret_w, pos_p1, pos_0 + 5),
                    "ret_fwd_10": _window_compound_return(ret_w, pos_p1, pos_0 + 10),
                    "mfe_5": mfe_5,
                    "mae_5": mae_5,
                    "parkinson_0": _window_range_vol(pk_w, pos_0, pos_0),
                    "gk_0": _window_range_vol(gk_w, pos_0, pos_0),
                    "parkinson_5": _window_range_vol(pk_w, pos_p1, pos_0 + 5),
                    "gk_5": _window_range_vol(gk_w, pos_p1, pos_0 + 5),
                    "pre_parkinson_5d": _window_range_vol(pk_w, pos_0 - 5, pos_m1),
                    "pre_gk_5d": _window_range_vol(gk_w, pos_0 - 5, pos_m1),
                    "pre_parkinson_20d": _window_range_vol(pk_w, pos_0 - 20, pos_m1),
                    "pre_gk_20d": _window_range_vol(gk_w, pos_0 - 20, pos_m1),
                }
            )

    return pd.DataFrame(bench_rows), pd.DataFrame(const_rows)
