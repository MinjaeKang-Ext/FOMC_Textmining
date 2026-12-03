"""종목별 무조건부/발표일 베타(Vasicek 수축), 채널 민감도 추정 및 `panel.parquet` 빌더.

연구 설계서 p.8~10 구현:
1. `beta_uncond`, `beta_fomc`:
   - 롤링 36개월(약 756거래일), 엄격히 `date < effective_trading_date` 과거 데이터만 사용
   - `beta_fomc`는 최소 12개 FOMC 발표일 관측치 요구
   - 단면 Vasicek (1973) 베이지안 수축 적용
2. `sens_rate`, `sens_growth`, `sens_inflation`, `sens_liquidity`, `sens_dollar`, `sens_fin_stability`:
   - 이벤트 이전(`t-1`까지) 과거 이벤트의 종목 초과수익률(또는 당일 수익률)을
     과거 직교화 채널 서프라이즈에 대해 확장/롤링 Ridge 회귀로 추정
3. 최종 `panel.parquet` (PK: `event_id, ticker`):
   - PIT 멤버십(`in_index`), 베타, 채널 민감도, 타깃(`ret_fwd_1/5/10`, `mfe_5`, `mae_5`, `parkinson_5`, `gk_5`),
     사전 통제변수(`mom_12_1`, `size_log_dvol`, `pre_rv_20`, `fomc_cycle_dummy`), `fold_id`
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.label.baselines import CHANNELS

CHANNEL_TO_SENS_COL: dict[str, str] = {
    "rate_path": "sens_rate",
    "growth": "sens_growth",
    "inflation": "sens_inflation",
    "liquidity": "sens_liquidity",
    "dollar": "sens_dollar",
    "fin_stability": "sens_fin_stability",
}

TARGET_TO_RESPONSE_COL: dict[str, str] = {
    "ret_0": "ar_mkt_0",
    "ret_fwd_1": "ar_mkt_p1",
    "ret_fwd_5": "post1_car_mkt_5d",
    "ret_fwd_10": "post1_car_mkt_10d",
}

TARGET_TO_HORIZON_TDAYS: dict[str, int] = {
    "ret_0": 0,
    "ret_fwd_1": 1,
    "ret_fwd_5": 5,
    "ret_fwd_10": 10,
}


def compute_liquidity_spread_proxy(
    avg_dvol_60d: float,
    pre_rv_20: float,
    *,
    base_spread: float = 0.0004,
    ref_dvol: float = 2.5e8,
    ref_rv: float = 0.017,
    min_spread: float = 0.00015,
    max_spread: float = 0.0020,
) -> float:
    """유동성(60일 평균 거래대금) · 변동성(20일 RV) 기반 나스닥 100 실효 스프레드 프록시.

    기존 `0.1 * (H - L) / C`는 일중 변동성의 10%를 스프레드로 오인해 나스닥 100 대형주에서
    평균 23 bps로 5~10배 과대 추정되는 문제가 있었음.
    미국 대형주 실증 미시구조(Frazzini et al. 2018; Novy-Marx & Velikov 2016)에 맞춰
    거래대금 $250M/일 · 일변동성 1.7% 기준 풀 스프레드 4 bps(0.0004)를 중심으로
    `dvol^{-0.25} * rv^{+0.5}` 스케일링(1.5 bps ~ 20 bps 클리핑)을 적용합니다.
    """
    if not (np.isfinite(avg_dvol_60d) and avg_dvol_60d > 0):
        return float(base_spread)
    rv = float(pre_rv_20) if (np.isfinite(pre_rv_20) and pre_rv_20 > 0) else ref_rv
    val = base_spread * ((ref_dvol / float(avg_dvol_60d)) ** 0.25) * ((rv / ref_rv) ** 0.5)
    return float(np.clip(val, min_spread, max_spread))


def apply_vasicek_shrinkage(
    betas: np.ndarray,
    ses: np.ndarray,
) -> np.ndarray:
    """단면 Vasicek (1973) 수축 추정치: w_i * beta_i + (1 - w_i) * prior_mean.

    w_i = prior_var / (prior_var + se_i^2),
    prior_var = max(Var(betas) - mean(se^2), 1e-6).
    """
    b = np.asarray(betas, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    out = np.full_like(b, np.nan, dtype=np.float64)
    valid = np.isfinite(b) & np.isfinite(s) & (s >= 0)
    if int(valid.sum()) < 2:
        out[valid] = b[valid]
        return out

    bv = b[valid]
    sv2 = s[valid] ** 2
    prior_mean = float(np.mean(bv))
    cs_var = float(np.var(bv, ddof=1))
    prior_var = max(cs_var - float(np.mean(sv2)), 1e-6)
    weights = prior_var / (prior_var + sv2)
    out[valid] = weights * bv + (1.0 - weights) * prior_mean
    return out


def _ols_beta_se(r_stock: np.ndarray, r_mkt: np.ndarray, min_obs: int) -> tuple[float, float, int]:
    """단순 회귀 R_i = alpha + beta * R_m 의 (beta, se_beta, n_obs) 반환."""
    mask = np.isfinite(r_stock) & np.isfinite(r_mkt)
    n = int(mask.sum())
    if n < min_obs:
        return np.nan, np.nan, n
    x = r_mkt[mask]
    y = r_stock[mask]
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-16:
        return np.nan, np.nan, n
    beta = float(np.dot(dx, dy) / sxx)
    alpha = float(y.mean() - beta * x.mean())
    resid = y - (alpha + beta * x)
    dof = max(n - 2, 1)
    s2 = float(np.dot(resid, resid) / dof)
    se = float(np.sqrt(max(s2 / sxx, 1e-16)))
    return beta, se, n


def estimate_rolling_betas(
    *,
    events_std_df: pd.DataFrame,
    constituents_daily_df: pd.DataFrame,
    benchmark_daily_df: pd.DataFrame,
    constituent_summary_df: pd.DataFrame,
    lookback_tdays: int = 756,
    min_uncond_obs: int = 120,
    min_fomc_obs: int = 12,
) -> pd.DataFrame:
    """각 이벤트 시점 직전 36개월(756거래일) 데이터로 `beta_uncond`, `beta_fomc` (Vasicek 수축) 및 통제변수를 추정합니다.

    통제변수(사전 데이터만 사용):
    - `mom_12_1`: 직전 [-252, -21] 거래일 모멘텀 수익률 (12개월 - 최근 1개월)
    - `size_log_dvol`: 직전 60거래일 평균 달러 거래대금 로그 (유동성/사이즈 프록시)
    - `pre_rv_20`: 직전 20거래일 실현변동성
    - `median_spread_proxy`: 직전 60거래일 Corwin-Schultz/HL 기반 왕복 스프레드 프록시 (비용 민감도 분석용)
    """
    # 벤치마크(NDX) 일별 수익률 시계열
    ndx = (
        benchmark_daily_df[benchmark_daily_df["symbol"] == "NDX"]
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    cal_dates = ndx["date"].astype(str).tolist()
    cal_idx = {d: i for i, d in enumerate(cal_dates)}
    ndx_close = pd.to_numeric(ndx["close"], errors="coerce").to_numpy(dtype=np.float64)
    ndx_ret = np.empty_like(ndx_close)
    ndx_ret[0] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ndx_ret[1:] = ndx_close[1:] / ndx_close[:-1] - 1.0

    # FOMC 발표일(STMT/PRESSER) 거래일 인덱스 마스크
    fomc_decision_dates = set(
        events_std_df[events_std_df["event_type"].isin(["STMT", "PRESSER"])]["effective_trading_date"]
        .astype(str)
        .tolist()
    )
    is_fomc_day = np.array([d in fomc_decision_dates for d in cal_dates], dtype=bool)

    # 종목별 정렬 수익률·종가·거래대금·HL 배열 사전 구성
    sym_data: dict[str, dict[str, np.ndarray]] = {}
    for sym, grp in constituents_daily_df.groupby("symbol", sort=False):
        sub = grp.drop_duplicates(subset=["date"], keep="last").set_index("date").reindex(cal_dates)
        c = pd.to_numeric(sub["close"], errors="coerce").to_numpy(dtype=np.float64)
        h = pd.to_numeric(sub["high"], errors="coerce").to_numpy(dtype=np.float64)
        l = pd.to_numeric(sub["low"], errors="coerce").to_numpy(dtype=np.float64)
        v = pd.to_numeric(sub["volume"], errors="coerce").to_numpy(dtype=np.float64)
        r = np.empty_like(c)
        r[0] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = np.where((c[1:] > 0) & (c[:-1] > 0), c[1:] / c[:-1] - 1.0, np.nan)
            dvol = np.where((c > 0) & (v > 0), c * v, np.nan)
            # 일별 상대 스프레드 프록시 (Abdi-Ranaldo/HL 간이 보정, 최소 2bp ~ 최대 50bp 클리핑)
            hl_spread = np.where((h > l) & (c > 0), 0.1 * (h - l) / c, np.nan)
        sym_data[str(sym)] = {"ret": r, "close": c, "dvol": dvol, "hl_spread": hl_spread}

    # 이벤트별 PIT 구성종목 목록 (기존 event_summary_constituents에서 바로 연결)
    ev_members: dict[str, list[str]] = {}
    for leg_id, grp in constituent_summary_df.groupby("event_id", sort=False):
        ev_members[str(leg_id)] = grp["symbol"].astype(str).unique().tolist()

    out_rows: list[dict[str, Any]] = []
    for ev in events_std_df.itertuples(index=False):
        eid = str(ev.event_id)
        leg_id = str(ev.legacy_event_id)
        eff_d = str(ev.effective_trading_date)
        t0 = cal_idx.get(eff_d)
        if t0 is None:
            continue

        members = ev_members.get(leg_id, [])
        if not members:
            continue

        # 엄격히 t0 미만(date < effective_trading_date)만 사용
        win_start = max(0, t0 - lookback_tdays)
        win_end = t0  # exclusive
        r_mkt_slice = ndx_ret[win_start:win_end]
        fomc_mask_slice = is_fomc_day[win_start:win_end]

        ev_batch: list[dict[str, Any]] = []
        for sym in members:
            sd = sym_data.get(sym)
            if sd is None:
                continue
            r_s = sd["ret"][win_start:win_end]
            b_unc, se_unc, n_unc = _ols_beta_se(r_s, r_mkt_slice, min_obs=min_uncond_obs)
            b_fomc, se_fomc, n_fomc = _ols_beta_se(
                r_s[fomc_mask_slice],
                r_mkt_slice[fomc_mask_slice],
                min_obs=min_fomc_obs,
            )

            # 사전 통제변수 (모두 t0 미만)
            c_arr = sd["close"]
            mom_12_1 = np.nan
            if t0 >= 253 and np.isfinite(c_arr[t0 - 21]) and np.isfinite(c_arr[t0 - 252]) and c_arr[t0 - 252] > 0:
                mom_12_1 = float(c_arr[t0 - 21] / c_arr[t0 - 252] - 1.0)

            dvol_win = sd["dvol"][max(0, t0 - 60) : t0]
            dvol_valid = dvol_win[np.isfinite(dvol_win) & (dvol_win > 0)]
            avg_dvol = float(np.mean(dvol_valid)) if len(dvol_valid) >= 20 else np.nan
            size_log_dvol = float(np.log(avg_dvol)) if np.isfinite(avg_dvol) and avg_dvol > 0 else np.nan

            rv_win = sd["ret"][max(0, t0 - 20) : t0]
            rv_valid = rv_win[np.isfinite(rv_win)]
            pre_rv_20 = float(np.std(rv_valid, ddof=1)) if len(rv_valid) >= 10 else np.nan

            med_spread = compute_liquidity_spread_proxy(avg_dvol, pre_rv_20)

            ev_batch.append(
                {
                    "event_id": eid,
                    "legacy_event_id": leg_id,
                    "ticker": sym,
                    "beta_uncond_raw": b_unc,
                    "beta_uncond_se": se_unc,
                    "n_obs_uncond": n_unc,
                    "beta_fomc_raw": b_fomc,
                    "beta_fomc_se": se_fomc,
                    "n_obs_fomc": n_fomc,
                    "mom_12_1": mom_12_1,
                    "size_log_dvol": size_log_dvol,
                    "pre_rv_20": pre_rv_20,
                    "median_spread_proxy": med_spread,
                }
            )

        if not ev_batch:
            continue
        bdf = pd.DataFrame(ev_batch)
        bdf["beta_uncond"] = apply_vasicek_shrinkage(
            bdf["beta_uncond_raw"].to_numpy(), bdf["beta_uncond_se"].to_numpy()
        )
        bdf["beta_fomc"] = apply_vasicek_shrinkage(
            bdf["beta_fomc_raw"].to_numpy(), bdf["beta_fomc_se"].to_numpy()
        )
        bdf["beta_spread"] = bdf["beta_fomc"] - bdf["beta_uncond"]
        out_rows.extend(bdf.to_dict("records"))

    return pd.DataFrame(out_rows)


def estimate_channel_sensitivities(
    *,
    events_std_df: pd.DataFrame,
    event_channel_surprises_df: pd.DataFrame,
    constituent_summary_df: pd.DataFrame,
    channels: Sequence[str] = CHANNELS,
    response_col: str = "post1_car_mkt_5d",
    response_horizon_tdays: int | None = None,
    min_history_events: int = 12,
    ridge_alpha: float = 1.0,
    orthogonalize_past_to_mkt: bool = True,
) -> pd.DataFrame:
    """각 이벤트 시점 t에 대해 사후 타깃 창이 t 이전에 완전히 종료된 과거 이벤트만으로
    종목별 채널 민감도 `sens_{i,k,t-1}`를 추정합니다.

    개선 사항:
    1. 타깃 시차 정렬: 전략 C 매매 타깃(`ret_fwd_5` 등)과 동일한 사후 초과수익률(`post1_car_mkt_5d`) 사용
       (컬럼 미존재 시 `ar_mkt_0`으로 자동 폴백).
    2. 사후 창 겹침 차단(Purging): 과거 이벤트 s의 사후 창 `[s, s + h]`가 현재 이벤트 t 이전에
       완전히 닫힌 경우(`t_idx[s] + h < t_idx[t]`)만 학습에 포함.
    3. 직교화 일관성: 각 시점 t의 과거 학습창 내부에서만 과거 채널 점수에서 `kuttner_surp` 설명분을
       차감한 직교 채널 서프라이즈로 Ridge 회귀를 적합.
    """
    ev_cols = ["event_id", "legacy_event_id", "event_date"]
    if "trading_day_idx" in events_std_df.columns:
        ev_cols.append("trading_day_idx")
    ev_order = (
        events_std_df[ev_cols]
        .drop_duplicates("event_id")
        .sort_values(["event_date", "event_id"])
        .reset_index(drop=True)
    )
    leg_to_std = dict(zip(ev_order["legacy_event_id"].astype(str), ev_order["event_id"].astype(str)))

    # 응답 컬럼 자동 폴백
    actual_resp_col = response_col
    if actual_resp_col not in constituent_summary_df.columns:
        actual_resp_col = "ar_mkt_0"
    if response_horizon_tdays is None:
        resp_h_map = {
            "ar_mkt_0": 0,
            "ar_mkt_p1": 1,
            "post1_car_mkt_5d": 5,
            "post1_car_mkt_10d": 10,
            "ret_fwd_1": 1,
            "ret_fwd_5": 5,
            "ret_fwd_10": 10,
        }
        horizon = resp_h_map.get(actual_resp_col, 5)
    else:
        horizon = int(response_horizon_tdays)

    ch_cols = [f"S_ch_{c}" for c in channels]
    surp = event_channel_surprises_df.copy()
    surp["event_id"] = surp["event_id"].astype(str)
    for col in ch_cols:
        if col not in surp.columns:
            raw_col = col.replace("S_ch_", "ch_")
            surp[col] = surp[raw_col] if raw_col in surp.columns else np.nan

    keep_surp_cols = ["event_id", *ch_cols]
    has_kuttner = "kuttner_surp" in surp.columns
    if has_kuttner:
        keep_surp_cols.append("kuttner_surp")

    # 종목별 이벤트 반응 테이블 결합
    cs = constituent_summary_df[["event_id", "symbol", actual_resp_col]].copy()
    cs["std_event_id"] = cs["event_id"].astype(str).map(leg_to_std)
    cs = cs.dropna(subset=["std_event_id"]).rename(
        columns={"std_event_id": "std_eid", "symbol": "ticker", actual_resp_col: "resp"}
    )
    merge_ev_cols = ["event_id", "event_date"] + (["trading_day_idx"] if "trading_day_idx" in ev_order.columns else [])
    cs = cs.merge(
        ev_order[merge_ev_cols].rename(columns={"event_id": "std_eid"}),
        on="std_eid",
        how="left",
    ).merge(
        surp[keep_surp_cols].rename(columns={"event_id": "std_eid"}),
        on="std_eid",
        how="left",
    )

    # 종목별로 시간순 정렬해 각 이벤트 시점 이전(사후 창 완전 종료) 행만으로 Ridge 회귀
    rows: list[dict[str, Any]] = []
    n_ch = len(channels)
    eye = np.eye(n_ch, dtype=np.float64)
    use_tidx = "trading_day_idx" in cs.columns and cs["trading_day_idx"].notna().all()
    cal_gap = int(np.ceil((horizon + 1) * 1.45))

    for ticker, grp in cs.groupby("ticker", sort=False):
        g = grp.sort_values(["event_date", "std_eid"]).reset_index(drop=True)
        X_all = g[ch_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        y_all = pd.to_numeric(g["resp"], errors="coerce").to_numpy(dtype=np.float64)
        mkt_all = (
            pd.to_numeric(g["kuttner_surp"], errors="coerce").to_numpy(dtype=np.float64)
            if has_kuttner
            else np.full(len(g), np.nan, dtype=np.float64)
        )
        dates = g["event_date"].astype(str).tolist()
        dates_dt = pd.to_datetime(g["event_date"]).to_numpy()
        t_idxs = g["trading_day_idx"].astype(int).to_numpy() if use_tidx else None
        eids = g["std_eid"].astype(str).tolist()

        for i in range(len(g)):
            # 사후 타깃 창이 현재 이벤트 시점 t 이전에 완전히 종료된 과거 이벤트만 허용
            if i == 0:
                hist_mask = np.zeros(0, dtype=bool)
            elif t_idxs is not None:
                hist_mask = (t_idxs[:i] + horizon) < t_idxs[i]
            else:
                delta_d = ((dates_dt[i] - dates_dt[:i]) / np.timedelta64(1, "D")).astype(float)
                hist_mask = (delta_d > float(cal_gap)) if horizon > 0 else np.array([d < dates[i] for d in dates[:i]], dtype=bool)

            if int(hist_mask.sum()) < min_history_events:
                sens_vals = np.full(n_ch, np.nan, dtype=np.float64)
            else:
                Xh = X_all[:i][hist_mask].copy()
                yh = y_all[:i][hist_mask]
                mh = mkt_all[:i][hist_mask]
                valid = np.isfinite(yh) & np.all(np.isfinite(Xh), axis=1)
                if int(valid.sum()) < min_history_events:
                    sens_vals = np.full(n_ch, np.nan, dtype=np.float64)
                else:
                    Xv = Xh[valid].copy()
                    yv = yh[valid]
                    mv = mh[valid]
                    # 과거 학습창 내부에서만 1층 S_mkt 설명분 직교화 (테스트 시점 직교화와 일관성 확보)
                    if orthogonalize_past_to_mkt:
                        m_ok = np.isfinite(mv)
                        if int(m_ok.sum()) >= 6 and float(np.std(mv[m_ok])) > 1e-12:
                            Xm = np.column_stack([np.ones(int(m_ok.sum())), mv[m_ok]])
                            for c_idx in range(n_ch):
                                coef_m, *_ = np.linalg.lstsq(Xm, Xv[m_ok, c_idx], rcond=None)
                                Xv[m_ok, c_idx] = Xv[m_ok, c_idx] - (Xm @ coef_m)
                                if not np.all(m_ok):
                                    Xv[~m_ok, c_idx] = Xv[~m_ok, c_idx] - float(np.mean(Xv[:, c_idx]))
                    # 채널별 학습 구간 표준화로 스케일 균일화
                    mu_x = Xv.mean(axis=0)
                    sd_x = Xv.std(axis=0, ddof=1)
                    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
                    Xz = (Xv - mu_x) / sd_x
                    yc = yv - yv.mean()
                    # Ridge 추정
                    A = Xz.T @ Xz + ridge_alpha * eye
                    b = Xz.T @ yc
                    sens_vals = np.linalg.solve(A, b)

            row: dict[str, Any] = {"event_id": eids[i], "ticker": str(ticker)}
            for c_idx, ch in enumerate(channels):
                row[CHANNEL_TO_SENS_COL[ch]] = float(sens_vals[c_idx]) if np.isfinite(sens_vals[c_idx]) else np.nan
            rows.append(row)

    return pd.DataFrame(rows)


def build_research_panel(
    *,
    events_std_df: pd.DataFrame,
    constituent_summary_df: pd.DataFrame,
    betas_df: pd.DataFrame,
    sens_df: pd.DataFrame | None = None,
    folds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """PDF p.8 표준 `panel.parquet` (PK: event_id, ticker) 통합 횡단면 테이블을 생성합니다."""
    ev_meta = events_std_df[
        [
            "event_id",
            "legacy_event_id",
            "event_date",
            "effective_trading_date",
            "event_type",
            "is_scheduled",
            "linked_meeting_id",
        ]
    ].copy()

    # FOMC 사이클 더미 (연도별 정례 회의 순번/분기 특성)
    ev_meta["fomc_cycle_dummy"] = (
        pd.to_datetime(ev_meta["event_date"]).dt.month.isin([3, 6, 9, 12]).astype(int)
    )

    cs = constituent_summary_df.copy()
    cs = cs.rename(columns={"event_id": "legacy_event_id", "symbol": "ticker"})
    # 기존 constituent_summary의 구형 메타 컬럼(event_type 등)과 표준 ev_meta 충돌 방지
    drop_overlap = [
        c for c in ("event_type", "effective_trading_date", "meeting_id")
        if c in cs.columns
    ]
    if drop_overlap:
        cs = cs.drop(columns=drop_overlap)
    panel = cs.merge(ev_meta, on="legacy_event_id", how="inner")
    panel["in_index"] = True  # `constituent_summary_df`는 이미 PIT 멤버십 필터 통과

    # 타깃 컬럼 보장 (기존 build_dataset.py 구버전 파일에서도 자동 폴백 호환)
    if "ret_fwd_1" not in panel.columns and "ret_p1" in panel.columns:
        panel["ret_fwd_1"] = panel["ret_p1"]
    if "ret_fwd_5" not in panel.columns and "post1_cr_5d" in panel.columns:
        panel["ret_fwd_5"] = panel["post1_cr_5d"]
    if "ret_fwd_10" not in panel.columns and "post1_cr_10d" in panel.columns:
        panel["ret_fwd_10"] = panel["post1_cr_10d"]
    for col in ("mfe_5", "mae_5", "parkinson_5", "gk_5", "parkinson_0", "gk_0"):
        if col not in panel.columns:
            panel[col] = np.nan

    # 베타 & 통제변수 결합
    if betas_df is not None and not betas_df.empty:
        beta_cols = [
            "event_id",
            "ticker",
            "beta_uncond",
            "beta_fomc",
            "beta_spread",
            "n_obs_fomc",
            "mom_12_1",
            "size_log_dvol",
            "pre_rv_20",
            "median_spread_proxy",
        ]
        keep = [c for c in beta_cols if c in betas_df.columns]
        panel = panel.merge(betas_df[keep], on=["event_id", "ticker"], how="left")

    # 채널 민감도 결합
    if sens_df is not None and not sens_df.empty:
        panel = panel.merge(sens_df, on=["event_id", "ticker"], how="left")
    else:
        for scol in CHANNEL_TO_SENS_COL.values():
            panel[scol] = np.nan

    # Purged Walk-Forward fold_id 결합
    if folds_df is not None and not folds_df.empty:
        f_keep = [c for c in ("event_id", "cluster_id", "fold_id") if c in folds_df.columns]
        panel = panel.merge(folds_df[f_keep], on="event_id", how="left")
    else:
        panel["cluster_id"] = -1
        panel["fold_id"] = -1

    # PDF p.8 핵심 컬럼이 앞쪽에 오도록 정렬
    front_cols = [
        "event_id",
        "ticker",
        "legacy_event_id",
        "event_date",
        "effective_trading_date",
        "event_type",
        "in_index",
        "beta_uncond",
        "beta_fomc",
        "beta_spread",
        *CHANNEL_TO_SENS_COL.values(),
        "ret_0",
        "ar_mkt_0",
        "ret_fwd_1",
        "ret_fwd_5",
        "ret_fwd_10",
        "mfe_5",
        "mae_5",
        "parkinson_0",
        "gk_0",
        "parkinson_5",
        "gk_5",
        "mom_12_1",
        "size_log_dvol",
        "pre_rv_20",
        "fomc_cycle_dummy",
        "median_spread_proxy",
        "cluster_id",
        "fold_id",
    ]
    ordered = [c for c in front_cols if c in panel.columns] + [
        c for c in panel.columns if c not in front_cols
    ]
    return panel[ordered].sort_values(["event_date", "event_id", "ticker"]).reset_index(drop=True)
