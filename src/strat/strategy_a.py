"""전략 A (보조) — 발표일 베타 프리미엄 (Savor & Wilson 2014).

연구 설계서 p.10 구현:
- 신호: `beta_spread = beta_fomc - beta_uncond` (롤링 36M, 최소 12개 FOMC, Vasicek 수축)
- 포지션: 상위 20% 롱 / 하위 20% 숏 + 지수 베타중립 (베타중립 미적용 시 알파가 아닌 레버리지!)
- 3층 활용: 포지션 사이즈를 |S^mkt| 또는 사전 `unc_mkt`에 비례 연동한 버전 vs 동일 비중 버전 비교 테스트
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import (
    block_bootstrap_mean_sharpe,
    deflated_sharpe_ratio,
    fama_macbeth_two_pass,
)
from src.strat.strategy_c import neutralize_long_short_weights


def run_strategy_a(
    *,
    panel_df: pd.DataFrame,
    event_wide_df: pd.DataFrame | None = None,
    target_col: str = "ret_0",
    event_types: tuple[str, ...] = ("STMT", "PRESSER"),
    quantile: float = 0.20,
    cost_mult: float = 1.5,
    registry: SpecRegistry | None = None,
    periods_per_year: float = 8.0,
) -> dict[str, Any]:
    """발표일 베타 프리미엄 전략(베타중립 강제) 및 불확실성 사이징 가설 검정."""
    work = panel_df[panel_df["event_type"].isin(event_types)].copy()
    work = work.dropna(subset=["beta_spread", "beta_uncond", target_col])
    if work.empty:
        return {"status": "insufficient_data", "n_events": 0}

    unc_map: dict[str, float] = {}
    if event_wide_df is not None and not event_wide_df.empty and "unc_mkt" in event_wide_df.columns:
        unc_map = dict(
            zip(
                event_wide_df["event_id"].astype(str),
                pd.to_numeric(event_wide_df["unc_mkt"], errors="coerce"),
            )
        )

    rows: list[dict[str, Any]] = []
    # 사전 unc_mkt 확장창 평균으로 정규화(미래 정보 미사용)
    past_uncs: list[float] = []

    for eid, grp in work.groupby("event_id", sort=False):
        if len(grp) < 12:
            continue
        sig = grp["beta_spread"].to_numpy(dtype=np.float64)
        beta_u = grp["beta_uncond"].to_numpy(dtype=np.float64)
        exp_cols = [c for c in ("beta_uncond", "size_log_dvol") if c in grp.columns]
        exposures = grp[exp_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

        w_neut = neutralize_long_short_weights(sig, exposures=exposures, quantile=quantile)
        if float(np.sum(np.abs(w_neut))) <= 1e-12:
            continue

        # 비교용: 베타 비중립 단순 롱숏 (함정 확인용)
        w_raw = neutralize_long_short_weights(sig, exposures=None, quantile=quantile)

        y = grp[target_col].to_numpy(dtype=np.float64)
        spreads = (
            pd.to_numeric(grp["median_spread_proxy"], errors="coerce")
            .fillna(0.0005)
            .to_numpy(dtype=np.float64)
            if "median_spread_proxy" in grp.columns
            else np.full(len(grp), 0.0005, dtype=np.float64)
        )
        gross_neut = float(np.dot(w_neut, y))
        cost_neut = float(np.sum(np.abs(w_neut) * spreads) * 0.5 * cost_mult)
        net_neut = gross_neut - cost_neut

        gross_raw = float(np.dot(w_raw, y))

        # 사전 unc_mkt 기반 사이징 배수 (0.5x ~ 1.5x 클리핑, 과거 확장창 중앙값 대비)
        u_val = unc_map.get(str(eid), np.nan)
        if np.isfinite(u_val) and len(past_uncs) >= 5:
            med_u = float(np.median(past_uncs))
            size_mult = float(np.clip(u_val / max(med_u, 1e-6), 0.5, 1.5))
        else:
            size_mult = 1.0
        if np.isfinite(u_val):
            past_uncs.append(float(u_val))

        rows.append(
            {
                "event_id": str(eid),
                "event_date": str(grp["event_date"].iloc[0]),
                "cluster_id": int(grp["cluster_id"].iloc[0]) if "cluster_id" in grp.columns else -1,
                "n_stocks": int(len(grp)),
                "gross_ret_beta_neutral": gross_neut,
                "net_ret": net_neut,
                "net_ret_unc_sized": net_neut * size_mult,
                "size_mult": size_mult,
                "gross_ret_unneutralized": gross_raw,
                "residual_beta": float(np.dot(w_neut, beta_u)),
                "unneutralized_beta": float(np.dot(w_raw, beta_u)),
            }
        )

    if not rows:
        return {"status": "no_trades", "n_events": 0}

    perf_df = pd.DataFrame(rows).sort_values(["event_date", "event_id"]).reset_index(drop=True)
    n_trials = (registry.count_trials() + 1) if registry is not None else 1
    dsr_neut = deflated_sharpe_ratio(perf_df["net_ret"].to_numpy(), n_trials=n_trials, periods_per_year=periods_per_year)
    dsr_sized = deflated_sharpe_ratio(perf_df["net_ret_unc_sized"].to_numpy(), n_trials=n_trials, periods_per_year=periods_per_year)
    boot = block_bootstrap_mean_sharpe(perf_df, return_col="net_ret", cluster_col="cluster_id", periods_per_year=periods_per_year)
    fm = fama_macbeth_two_pass(
        work,
        target_col=target_col,
        signal_col="beta_spread",
        control_cols=("beta_uncond", "mom_12_1", "size_log_dvol"),
    )

    if registry is not None:
        registry.log_spec(
            stage="stage_4",
            strategy="A_announcement_beta_premium",
            model_version="vasicek_36m",
            variant="na",
            section="na",
            include_reddit=False,
            target=target_col,
            period_start=str(perf_df["event_date"].min()),
            period_end=str(perf_df["event_date"].max()),
            cost_mult=cost_mult,
            controls=["beta_uncond", "mom_12_1", "size_log_dvol"],
            params={"quantile": quantile, "event_types": list(event_types)},
            n_events=len(perf_df),
            gross_sharpe=float(deflated_sharpe_ratio(perf_df["gross_ret_beta_neutral"].to_numpy(), n_trials=1, periods_per_year=periods_per_year)["sr_annualized"]),
            net_sharpe=float(dsr_neut["sr_annualized"]),
            dsr_z=float(dsr_neut["dsr_z"]),
            dsr_prob=float(dsr_neut["dsr_prob"]),
            net_mean_ret=float(perf_df["net_ret"].mean()),
            t_stat=fm.get("t_stat"),
            p_value=fm.get("p_value"),
            notes="beta_neutral_enforced",
        )

    return {
        "status": "ok",
        "strategy": "A_announcement_beta_premium",
        "n_events": int(len(perf_df)),
        "mean_residual_beta": float(perf_df["residual_beta"].abs().mean()),
        "net_mean_ret": float(perf_df["net_ret"].mean()),
        "net_sharpe_ann": float(dsr_neut["sr_annualized"]),
        "dsr_z": float(dsr_neut["dsr_z"]),
        "unc_sized_sharpe_ann": float(dsr_sized["sr_annualized"]),
        "bootstrap": boot,
        "fama_macbeth": {k: v for k, v in fm.items() if k != "per_event_coefs"},
        "event_returns_df": perf_df,
    }
