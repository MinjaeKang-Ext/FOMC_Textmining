"""통계 검정 모듈: Deflated Sharpe Ratio, 블록 부트스트랩, Fama-MacBeth 2단계, 증분 R2, 익명화 델타, 중단 게이트.

외부 통계 패키지(scipy/statsmodels) 의존성 없이 순수 NumPy + 표준 math로 구현해
현재 프로젝트 환경에서 즉시 실행·검증 가능합니다.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

_EULER_GAMMA = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """표준정규 분위수 함수(Acklam 유리 근사, 최대 오차 < 1.15e-9)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 1,
    periods_per_year: float = 8.0,
    sr_benchmark_var: float = 1.0,
) -> dict[str, float]:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) 산출.

    - `n_trials`: `spec_registry`에 기록된 총 시도 스펙 횟수 N (다중검정 보정)
    - `dsr_prob`: 진정한 샤프 > E[max SR]일 확률 (0~1, 0.5 초과 또는 0.95 기준 판정)
    - `dsr_z`: 표준정규화 DSR z-점수 (PDF p.13 통과 기준: DSR > 0 -> dsr_z > 0)
    """
    r = np.asarray(list(returns), dtype=np.float64)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 5:
        return {
            "n_obs": float(t),
            "sr_per_event": np.nan,
            "sr_annualized": np.nan,
            "skew": np.nan,
            "kurtosis": np.nan,
            "sr_star_threshold": np.nan,
            "dsr_z": np.nan,
            "dsr_prob": np.nan,
        }

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {
            "n_obs": float(t),
            "sr_per_event": 0.0,
            "sr_annualized": 0.0,
            "skew": 0.0,
            "kurtosis": 3.0,
            "sr_star_threshold": 0.0,
            "dsr_z": 0.0,
            "dsr_prob": 0.5,
        }

    sr = mu / sd
    sr_ann = sr * math.sqrt(periods_per_year)
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # 비초과 첨도(정규=3)

    # N회 시도 하에서 기대 최대 샤프 임계치 SR*
    n_eff = max(int(n_trials), 1)
    if n_eff == 1:
        sr_star = 0.0
    else:
        z1 = _norm_ppf(1.0 - 1.0 / n_eff)
        z2 = _norm_ppf(1.0 - 1.0 / (n_eff * math.e))
        sr_star = math.sqrt(sr_benchmark_var / max(t - 1, 1)) * (
            (1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
        )

    denom_inner = max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2), 1e-8)
    dsr_z = ((sr - sr_star) * math.sqrt(t - 1.0)) / math.sqrt(denom_inner)
    dsr_prob = _norm_cdf(dsr_z)

    return {
        "n_obs": float(t),
        "sr_per_event": float(sr),
        "sr_annualized": float(sr_ann),
        "skew": skew,
        "kurtosis": kurt,
        "sr_star_threshold": float(sr_star),
        "dsr_z": float(dsr_z),
        "dsr_prob": float(dsr_prob),
    }


def block_bootstrap_mean_sharpe(
    event_returns_df: pd.DataFrame,
    *,
    return_col: str = "net_ret",
    cluster_col: str = "cluster_id",
    n_boot: int = 1000,
    periods_per_year: float = 8.0,
    seed: int = 42,
) -> dict[str, float]:
    """이벤트 클러스터 단위 블록 부트스트랩으로 평균수익률·샤프 신뢰구간 및 p-value를 계산합니다."""
    df = event_returns_df.dropna(subset=[return_col]).copy()
    if df.empty:
        return {
            "boot_mean_ci_low": np.nan,
            "boot_mean_ci_high": np.nan,
            "boot_sharpe_ci_low": np.nan,
            "boot_sharpe_ci_high": np.nan,
            "boot_p_value_gt0": np.nan,
        }

    if cluster_col not in df.columns:
        df[cluster_col] = np.arange(len(df))

    blocks = [
        grp[return_col].to_numpy(dtype=np.float64)
        for _, grp in df.groupby(cluster_col, sort=True)
    ]
    n_blocks = len(blocks)
    if n_blocks < 3:
        return {
            "boot_mean_ci_low": np.nan,
            "boot_mean_ci_high": np.nan,
            "boot_sharpe_ci_low": np.nan,
            "boot_sharpe_ci_high": np.nan,
            "boot_p_value_gt0": np.nan,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    boot_sharpes = np.empty(n_boot, dtype=np.float64)
    scale = math.sqrt(periods_per_year)

    for b in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        sample = np.concatenate([blocks[i] for i in chosen])
        m = float(np.mean(sample))
        s = float(np.std(sample, ddof=1)) if len(sample) > 1 else np.nan
        boot_means[b] = m
        boot_sharpes[b] = (m / s) * scale if (np.isfinite(s) and s > 1e-12) else 0.0

    p_gt0 = float(np.mean(boot_means <= 0.0))
    return {
        "boot_mean_ci_low": float(np.percentile(boot_means, 2.5)),
        "boot_mean_ci_high": float(np.percentile(boot_means, 97.5)),
        "boot_sharpe_ci_low": float(np.percentile(boot_sharpes, 2.5)),
        "boot_sharpe_ci_high": float(np.percentile(boot_sharpes, 97.5)),
        "boot_p_value_gt0": p_gt0,
    }


def fama_macbeth_two_pass(
    panel_df: pd.DataFrame,
    *,
    target_col: str,
    signal_col: str,
    control_cols: Sequence[str] = (),
    event_col: str = "event_id",
    cluster_col: str = "cluster_id",
    min_cs_obs: int = 15,
    standardize_x: bool = True,
) -> dict[str, Any]:
    """이벤트별 Fama-MacBeth 2단계 횡단면 회귀 + 이벤트 클러스터링 표준오차 검정 (PDF p.9, p.12).

    1단계: 각 이벤트 t마다 종목 횡단면 OLS 추정 -> beta_t
    2단계: 이벤트 시계열 {beta_t}의 평균 및 클러스터 보정 표준오차로 t-통계량·p-value 계산
    """
    reg_cols = [signal_col, *[c for c in control_cols if c in panel_df.columns]]
    work = panel_df.copy()

    ev_coefs: list[dict[str, Any]] = []
    for eid, grp in work.groupby(event_col, sort=False):
        y = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=np.float64)
        X_raw = grp[reg_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(y) & np.all(np.isfinite(X_raw), axis=1)
        if int(mask.sum()) < max(min_cs_obs, len(reg_cols) + 3):
            continue

        yv = y[mask]
        Xv = X_raw[mask]
        if standardize_x:
            sd = Xv.std(axis=0, ddof=1)
            # 상수(분산 0) 통제변수는 해당 이벤트에서 0으로 중심화
            mu = Xv.mean(axis=0)
            Xv = np.where(sd > 1e-12, (Xv - mu) / np.where(sd > 1e-12, sd, 1.0), 0.0)

        X_design = np.column_stack([np.ones(len(yv)), Xv])
        coef, *_ = np.linalg.lstsq(X_design, yv, rcond=None)
        rec: dict[str, Any] = {
            "event_id": str(eid),
            "n_cs": int(len(yv)),
            "cluster_id": int(grp[cluster_col].iloc[0]) if cluster_col in grp.columns and pd.notna(grp[cluster_col].iloc[0]) else -1,
            "intercept": float(coef[0]),
        }
        for i, col in enumerate(reg_cols):
            rec[col] = float(coef[i + 1])
        ev_coefs.append(rec)

    if len(ev_coefs) < 3:
        return {
            "n_events": len(ev_coefs),
            "signal_col": signal_col,
            "target_col": target_col,
            "mean_coef": np.nan,
            "se_cluster": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "per_event_coefs": pd.DataFrame(ev_coefs),
        }

    cdf = pd.DataFrame(ev_coefs)
    # 이벤트 클러스터 단위 표준오차 (동일 cluster_id 내 겹치는 이벤트 상관 보정)
    if (cdf["cluster_id"] >= 0).all() and cdf["cluster_id"].nunique() >= 3:
        vals = cdf.groupby("cluster_id")[signal_col].mean().to_numpy(dtype=np.float64)
    else:
        vals = cdf[signal_col].to_numpy(dtype=np.float64)

    n_eff = len(vals)
    mean_c = float(np.mean(vals))
    se_c = float(np.std(vals, ddof=1) / math.sqrt(n_eff)) if n_eff > 1 else np.nan
    t_stat = mean_c / se_c if (np.isfinite(se_c) and se_c > 1e-15) else np.nan
    p_val = float(2.0 * (1.0 - _norm_cdf(abs(t_stat)))) if np.isfinite(t_stat) else np.nan

    return {
        "n_events": int(len(cdf)),
        "n_clusters": int(n_eff),
        "signal_col": signal_col,
        "target_col": target_col,
        "controls": list(control_cols),
        "mean_coef": mean_c,
        "se_cluster": se_c,
        "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "p_value": p_val,
        "per_event_coefs": cdf,
    }


def incremental_r2_ols(
    df: pd.DataFrame,
    *,
    target_col: str,
    base_cols: Sequence[str],
    add_cols: Sequence[str],
) -> dict[str, Any]:
    """Stage 1 (H1 측정): 통제변수(`base_cols`) 대비 텍스트/불확실성(`add_cols`)의 증분 R² 및 F-검정."""
    all_cols = [target_col, *base_cols, *add_cols]
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise KeyError(f"회귀에 필요한 컬럼이 없습니다: {missing}")

    sub = df[all_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    p_base = len(base_cols)
    p_add = len(add_cols)
    if n <= p_base + p_add + 3:
        return {
            "n_obs": n,
            "r2_base": np.nan,
            "r2_full": np.nan,
            "delta_r2": np.nan,
            "adj_r2_base": np.nan,
            "adj_r2_full": np.nan,
            "f_stat": np.nan,
            "p_value_approx": np.nan,
            "add_coefs": {},
        }

    y = sub[target_col].to_numpy(dtype=np.float64)
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 1e-16:
        return {
            "n_obs": n,
            "r2_base": np.nan,
            "r2_full": np.nan,
            "delta_r2": np.nan,
            "adj_r2_base": np.nan,
            "adj_r2_full": np.nan,
            "f_stat": np.nan,
            "p_value_approx": np.nan,
            "add_coefs": {},
        }

    Xb = (
        np.column_stack([np.ones(n), sub[list(base_cols)].to_numpy(dtype=np.float64)])
        if p_base > 0
        else np.ones((n, 1), dtype=np.float64)
    )
    coef_b, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    sse_b = float(np.sum((y - Xb @ coef_b) ** 2))
    r2_b = 1.0 - sse_b / sst
    adj_r2_b = 1.0 - (1.0 - r2_b) * (n - 1) / max(n - p_base - 1, 1)

    Xf = np.column_stack([Xb, sub[list(add_cols)].to_numpy(dtype=np.float64)])
    coef_f, *_ = np.linalg.lstsq(Xf, y, rcond=None)
    sse_f = float(np.sum((y - Xf @ coef_f) ** 2))
    r2_f = 1.0 - sse_f / sst
    adj_r2_f = 1.0 - (1.0 - r2_f) * (n - 1) / max(n - p_base - p_add - 1, 1)

    df1 = max(p_add, 1)
    df2 = max(n - p_base - p_add - 1, 1)
    num = max((sse_b - sse_f) / df1, 0.0)
    den = max(sse_f / df2, 1e-16)
    f_stat = num / den
    # 큰 표본 근사 (F(df1, df2) * df1 ≈ chi2(df1); 단일 변수면 sqrt(F) ~ |N(0,1)|)
    if df1 == 1:
        p_approx = float(2.0 * (1.0 - _norm_cdf(math.sqrt(max(f_stat, 0.0)))))
    else:
        # Wilson-Hilferty chi2 정규근사
        chi2_val = f_stat * df1
        z_wh = ((chi2_val / df1) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df1))) / math.sqrt(2.0 / (9.0 * df1))
        p_approx = float(1.0 - _norm_cdf(z_wh))

    add_coefs = {
        col: float(coef_f[1 + p_base + i])
        for i, col in enumerate(add_cols)
    }

    return {
        "n_obs": int(n),
        "r2_base": float(r2_b),
        "r2_full": float(r2_f),
        "delta_r2": float(r2_f - r2_b),
        "adj_r2_base": float(adj_r2_b),
        "adj_r2_full": float(adj_r2_f),
        "f_stat": float(f_stat),
        "p_value_approx": p_approx,
        "add_coefs": add_coefs,
    }


def compute_anonymization_delta(
    raw_score: float,
    masked_score: float,
    *,
    baseline_score: float | None = None,
) -> dict[str, Any]:
    """2층 방어 — Glasserman & Lin (2023) 익명화 델타(raw - masked) 및 호스레이스 판정.

    - delta > 0: 룩어헤드 편향(+)이 distraction(-)보다 우세
    - delta < 0: distraction(-)이 룩어헤드(+)보다 우세 (익명화가 판독 개선)
    - 판정 기준(PDF p.12): LLM의 우위가 마스킹 후 베이스라인 대비 사라지면 오염으로 판정.
    """
    delta = float(raw_score - masked_score) if np.isfinite(raw_score) and np.isfinite(masked_score) else np.nan
    survives_vs_baseline = (
        bool(masked_score > baseline_score)
        if (baseline_score is not None and np.isfinite(masked_score) and np.isfinite(baseline_score))
        else None
    )
    interpretation = "indeterminate"
    if np.isfinite(delta):
        if delta > 0:
            interpretation = "lookahead_dominant (raw > masked)"
        elif delta < 0:
            interpretation = "distraction_dominant (masked > raw)"
        else:
            interpretation = "neutral (raw == masked)"
    return {
        "raw_metric": raw_score,
        "masked_metric": masked_score,
        "baseline_metric": baseline_score,
        "anonymization_delta": delta,
        "survives_after_masking": survives_vs_baseline,
        "interpretation": interpretation,
    }


def evaluate_stage_gates(
    *,
    stage1_delta_r2: float | None = None,
    stage1_p_value: float | None = None,
    stage2_masked_beats_baseline: bool | None = None,
    stage3_dsr_z: float | None = None,
    stage3_net_mean_ret: float | None = None,
    stage3_fm_p_value: float | None = None,
) -> dict[str, Any]:
    """연구 설계서 p.13 실행 게이트 및 중단 조건 자동 판정기."""
    gates: dict[str, dict[str, Any]] = {}
    stop_reasons: list[str] = []

    if stage1_delta_r2 is not None and stage1_p_value is not None:
        ok1 = bool(np.isfinite(stage1_delta_r2) and stage1_delta_r2 > 0 and stage1_p_value < 0.10)
        gates["stage_1_measurement"] = {
            "passed": ok1,
            "delta_r2": stage1_delta_r2,
            "p_value": stage1_p_value,
        }
        if not ok1:
            stop_reasons.append("1단계 중단 조건: 텍스트 피처의 유의한 증분 설명력이 없음")

    if stage2_masked_beats_baseline is not None:
        ok2 = bool(stage2_masked_beats_baseline)
        gates["stage_2_lookahead_horserace"] = {"passed": ok2}
        if not ok2:
            stop_reasons.append("2단계 중단 조건: _masked 버전에서 우위가 사라짐 (오염 판정)")

    if stage3_dsr_z is not None and stage3_net_mean_ret is not None:
        ok3 = bool(
            np.isfinite(stage3_dsr_z)
            and stage3_dsr_z > 0.0
            and np.isfinite(stage3_net_mean_ret)
            and stage3_net_mean_ret > 0.0
            and (stage3_fm_p_value is None or (np.isfinite(stage3_fm_p_value) and stage3_fm_p_value < 0.10))
        )
        gates["stage_3_strategy_c"] = {
            "passed": ok3,
            "dsr_z": stage3_dsr_z,
            "net_mean_ret": stage3_net_mean_ret,
            "fm_p_value": stage3_fm_p_value,
        }
        if not ok3:
            stop_reasons.append("3단계 중단 조건: 비용·통제변수·DSR 반영 후 생존하는 알파가 없음")

    return {
        "proceed_to_next_stage": len(stop_reasons) == 0,
        "stop_reasons": stop_reasons,
        "gates": gates,
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg (1995) FDR 보정 q-value를 계산합니다 (다중 시차 검정 보정용)."""
    p_arr = np.asarray(list(p_values), dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return []
    q_arr = np.full(m, np.nan, dtype=np.float64)
    valid = np.isfinite(p_arr)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return q_arr.tolist()

    v_idx = np.where(valid)[0]
    p_v = np.clip(p_arr[v_idx], 0.0, 1.0)
    order = np.argsort(p_v)
    ranked_p = p_v[order]
    raw_q = ranked_p * n_valid / np.arange(1, n_valid + 1, dtype=np.float64)
    # 역방향 누적 최소값으로 단조성 보장
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out_v = np.empty(n_valid, dtype=np.float64)
    out_v[order] = monotone_q
    q_arr[v_idx] = out_v
    return [float(x) if np.isfinite(x) else float("nan") for x in q_arr]


def daily_volatility_impulse_response(
    *,
    event_wide_df: pd.DataFrame,
    benchmark_window_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    add_cols: Sequence[str],
    benchmark_symbol: str = "NDX",
    vol_col: str = "parkinson_vol",
    taus: Sequence[int] = tuple(range(0, 11)),
    cum_horizons: Sequence[int] = (2, 3, 5),
    use_log_vol: bool = True,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Jordà (2005) Local Projections 방식 일별 변동성 충격반응함수 (tau = 0, +1, ..., +10) 및 단기 누적 구간 분석.

    - HAR-RV (Corsi 2009) 사전 통제: `tau = -1` 일별 변동성 + 사전 5일 + 사전 20일 변동성 (로그 변환 기본)
    - `tau = 0`은 발표 당일 동시적 설명력(`contemporaneous_explanatory`),
      `tau >= +1`은 발표 이후 실거래 가능한 순수 사전 예측력(`ex_ante_predictive`)으로 명시 분리
    - 다중 시차 검정 보정을 위해 Benjamini-Hochberg FDR q-value 병기
    """
    bw = benchmark_window_df[benchmark_window_df["symbol"] == benchmark_symbol].copy()
    bs = benchmark_summary_df[benchmark_summary_df["symbol"] == benchmark_symbol].copy()
    if bw.empty or bs.empty or event_wide_df.empty:
        return {"status": "insufficient_data", "daily": [], "cumulative": []}

    # tau별 일별 변동성 피벗 (legacy_event_id x tau)
    piv = bw.pivot_table(index="event_id", columns="tau", values=vol_col, aggfunc="first")
    piv.index = piv.index.astype(str)

    base_df = event_wide_df.copy()
    base_df["legacy_event_id"] = base_df["legacy_event_id"].astype(str)
    bs_sub = bs.rename(columns={"event_id": "legacy_event_id"})
    bs_sub["legacy_event_id"] = bs_sub["legacy_event_id"].astype(str)
    keep_bs = [
        c
        for c in (
            "legacy_event_id",
            "pre_parkinson_5d",
            "pre_parkinson_20d",
            "parkinson_0",
            "parkinson_5",
            "post1_parkinson_2d",
        )
        if c in bs_sub.columns
    ]
    merged = base_df.merge(bs_sub[keep_bs].drop_duplicates("legacy_event_id"), on="legacy_event_id", how="inner")

    # HAR-RV 1일 사전 변동성 (tau == -1) 결합
    if -1 in piv.columns:
        merged["pre_parkinson_1d"] = merged["legacy_event_id"].map(piv[-1])
    else:
        merged["pre_parkinson_1d"] = np.nan

    # 각 tau별 타깃 및 단기 누적 구간([+1..+h]) RMS 변동성 결합
    for h in taus:
        if h in piv.columns:
            merged[f"_vol_tau_{h}"] = merged["legacy_event_id"].map(piv[h])
    for h in cum_horizons:
        h_cols = [t for t in range(1, h + 1) if t in piv.columns]
        if len(h_cols) == h:
            # Parkinson 변동성 = sqrt(mean(var)) = sqrt(mean(vol^2))
            rms = np.sqrt((piv[h_cols] ** 2).mean(axis=1))
            merged[f"_vol_cum_1_{h}"] = merged["legacy_event_id"].map(rms)

    # HAR-RV 통제변수 준비 (로그 변환 옵션 적용)
    raw_base_cols = [c for c in ("pre_parkinson_1d", "pre_parkinson_5d", "pre_parkinson_20d") if c in merged.columns]
    if use_log_vol:
        base_cols = []
        for c in raw_base_cols:
            lc = f"log_{c}"
            v = pd.to_numeric(merged[c], errors="coerce")
            merged[lc] = np.where(np.isfinite(v) & (v > 0), np.log(np.maximum(v, eps)), np.nan)
            base_cols.append(lc)
    else:
        base_cols = raw_base_cols

    eff_add_cols = [c for c in add_cols if c in merged.columns and merged[c].notna().sum() >= 15]
    if not eff_add_cols:
        return {"status": "no_valid_predictors", "daily": [], "cumulative": []}

    def _run_one(col_name: str, label: str, horizon_val: int, timing: str) -> dict[str, Any]:
        if col_name not in merged.columns:
            return {
                "horizon_label": label,
                "tau": horizon_val,
                "timing": timing,
                "n_obs": 0,
                "r2_base": np.nan,
                "r2_full": np.nan,
                "delta_r2": np.nan,
                "f_stat": np.nan,
                "p_value": np.nan,
                "add_coefs": {},
            }
        work = merged.copy()
        tgt = "_y_reg"
        y_raw = pd.to_numeric(work[col_name], errors="coerce")
        if use_log_vol:
            work[tgt] = np.where(np.isfinite(y_raw) & (y_raw > 0), np.log(np.maximum(y_raw, eps)), np.nan)
        else:
            work[tgt] = y_raw
        reg = incremental_r2_ols(work, target_col=tgt, base_cols=base_cols, add_cols=eff_add_cols)
        return {
            "horizon_label": label,
            "tau": horizon_val,
            "timing": timing,
            "n_obs": reg["n_obs"],
            "r2_base": reg["r2_base"],
            "r2_full": reg["r2_full"],
            "delta_r2": reg["delta_r2"],
            "adj_r2_base": reg["adj_r2_base"],
            "adj_r2_full": reg["adj_r2_full"],
            "f_stat": reg["f_stat"],
            "p_value": reg["p_value_approx"],
            "add_coefs": reg["add_coefs"],
        }

    daily_rows: list[dict[str, Any]] = []
    for h in taus:
        timing = "contemporaneous_explanatory" if h == 0 else "ex_ante_predictive"
        daily_rows.append(_run_one(f"_vol_tau_{h}", f"tau={h:+d}" if h != 0 else "tau=0", int(h), timing))

    # Ex-ante 구간(tau >= 1)과 전체 구간 각각 BH-FDR q-value 부여
    all_q = benjamini_hochberg_fdr([r["p_value"] for r in daily_rows])
    ex_ante_indices = [i for i, r in enumerate(daily_rows) if r["tau"] >= 1]
    ex_ante_q = benjamini_hochberg_fdr([daily_rows[i]["p_value"] for i in ex_ante_indices])
    ex_ante_q_map = dict(zip(ex_ante_indices, ex_ante_q))
    for i, r in enumerate(daily_rows):
        r["fdr_q_all"] = all_q[i]
        r["fdr_q_ex_ante"] = ex_ante_q_map.get(i, float("nan"))

    cum_rows: list[dict[str, Any]] = []
    for h in cum_horizons:
        cum_rows.append(_run_one(f"_vol_cum_1_{h}", f"[+1,+{h}]", int(h), "ex_ante_predictive"))
    cum_q = benjamini_hochberg_fdr([r["p_value"] for r in cum_rows])
    for i, r in enumerate(cum_rows):
        r["fdr_q"] = cum_q[i]

    # 가장 강한 ex-ante 단일일 / 누적 구간 요약
    ex_ante_valid = [r for r in daily_rows if r["tau"] >= 1 and np.isfinite(r["p_value"])]
    best_ex_ante_day = min(ex_ante_valid, key=lambda r: r["p_value"]) if ex_ante_valid else None
    cum_valid = [r for r in cum_rows if np.isfinite(r["p_value"])]
    best_cum = min(cum_valid, key=lambda r: r["p_value"]) if cum_valid else None

    return {
        "status": "ok",
        "benchmark": benchmark_symbol,
        "vol_col": vol_col,
        "use_log_vol": bool(use_log_vol),
        "base_controls": base_cols,
        "predictors": eff_add_cols,
        "daily": daily_rows,
        "cumulative": cum_rows,
        "best_ex_ante_day": best_ex_ante_day,
        "best_ex_ante_cumulative": best_cum,
    }
