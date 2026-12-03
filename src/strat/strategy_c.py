"""전략 C (주 엔진) — 채널별 횡단면 롱숏 (Purged Walk-Forward).

연구 설계서 p.9~10, p.12~13 구현:
- 예측 수익률: hat_r_{i,t} = sum_k S^{ch_k}_t * sens_{i,k,t-1}
  (S^{ch_k}_t는 반드시 walk-forward 학습 구간에서만 S^{mkt}_t에 직교화)
- 포지션: 이벤트별 예측 수익률 상위 20% 롱 / 하위 20% 숏 + 시장(달러)·베타·사이즈 중립화
- 진입/청산: 이벤트일 종가 진입, +n일 종가 청산 (`ret_fwd_5` 기본, `ret_fwd_1`/`ret_fwd_10` 선택)
- 비용 가정: 종목별 스프레드 중위값의 1.5x 기본 + 1.0x / 2.0x 민감도 병렬 보고
- 통계 검정: 이벤트별 Fama-MacBeth 2단계 (고정 통제변수), DSR(spec_registry 연동), 블록 부트스트랩
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.eval.purged_cv import WalkForwardSplit
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import (
    block_bootstrap_mean_sharpe,
    deflated_sharpe_ratio,
    fama_macbeth_two_pass,
)
from src.expect.expectations import fit_apply_sequential_orthogonalization
from src.label.baselines import CHANNELS
from src.sens.sensitivity import CHANNEL_TO_SENS_COL

DEFAULT_CONTROLS: tuple[str, ...] = (
    "mom_12_1",
    "size_log_dvol",
    "pre_rv_20",
)


def neutralize_long_short_weights(
    signal: np.ndarray,
    *,
    exposures: np.ndarray | None = None,
    quantile: float = 0.20,
    project_selected_only: bool = True,
) -> np.ndarray:
    """상위 q 롱 / 하위 q 숏 초기 가중치를 시장(합=0) 및 지정 팩터(베타·사이즈)에 직교 중립화합니다.

    - `project_selected_only=True`(기본값): 선택된 상위/하위 `2k` 종목 집합 내부에서만 직교 사영해
      신호가 없는 중간 `(1 - 2q)` 종목 가중치를 엄격히 `0.0`으로 유지합니다(불필요한 전 종목 회전율 방지).
    - 최종 가중치는 gross exposure = sum(|w|) = 2.0 (1.0 롱 + 1.0 숏 수준)으로 정규화합니다.
    """
    sig = np.asarray(signal, dtype=np.float64)
    n = len(sig)
    w = np.zeros(n, dtype=np.float64)
    valid = np.isfinite(sig)
    n_valid = int(valid.sum())
    k = max(2, int(np.floor(n_valid * quantile)))
    if n_valid < 2 * k:
        return w

    valid_idx = np.where(valid)[0]
    order = valid_idx[np.argsort(sig[valid_idx])]
    short_idx = order[:k]
    long_idx = order[-k:]
    w[long_idx] = 1.0 / k
    w[short_idx] = -1.0 / k

    # 사영 대상 집합 결정: 기본은 선택된 2k 종목만 (자유도 부족 시에만 valid 전체로 폴백)
    n_exp = 0
    if exposures is not None and exposures.size > 0:
        n_exp = 1 if exposures.ndim == 1 else int(exposures.shape[1])

    if project_selected_only and (2 * k) >= (n_exp + 3):
        active = np.zeros(n, dtype=bool)
        active[long_idx] = True
        active[short_idx] = True
    else:
        active = valid.copy()

    # 제약 행렬 C: [1, beta, size, ...] 에 대해 w_neutral = w - C (C'C)^-1 C' w (active 종목 내 사영)
    cols = [np.ones(int(active.sum()), dtype=np.float64)]
    if exposures is not None and exposures.size > 0:
        exp_sub = exposures[active]
        if exp_sub.ndim == 1:
            exp_sub = exp_sub.reshape(-1, 1)
        for j in range(exp_sub.shape[1]):
            col = exp_sub[:, j].copy()
            fin = np.isfinite(col)
            if int(fin.sum()) >= 4 and float(np.std(col[fin])) > 1e-12:
                col[~fin] = float(np.mean(col[fin]))
                col = (col - float(np.mean(col))) / float(np.std(col))
                cols.append(col)

    C = np.column_stack(cols)
    wa = w[active]
    # 최소제곱 직교 사영
    proj_coef, *_ = np.linalg.lstsq(C, wa, rcond=None)
    wa_neut = wa - C @ proj_coef

    gross = float(np.sum(np.abs(wa_neut)))
    if gross <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    wa_neut = wa_neut * (2.0 / gross)
    w_out = np.zeros(n, dtype=np.float64)
    w_out[active] = wa_neut
    return w_out


def run_strategy_c(
    *,
    panel_df: pd.DataFrame,
    event_wide_df: pd.DataFrame,
    splits: Sequence[WalkForwardSplit],
    target_col: str = "ret_fwd_5",
    channels: Sequence[str] = CHANNELS,
    quantile: float = 0.20,
    cost_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
    primary_cost_mult: float = 1.5,
    controls: Sequence[str] = DEFAULT_CONTROLS,
    include_reddit: bool = False,
    model_version: str = "apel_grimaldi_v1",
    variant: str = "masked",
    section: str = "all",
    event_types: Sequence[str] | None = None,
    min_surprise_quantile: float = 0.0,
    project_selected_only: bool = True,
    registry: SpecRegistry | None = None,
    periods_per_year: float = 16.0,
) -> dict[str, Any]:
    """전략 C (채널별 횡단면 롱숏)를 Purged Walk-Forward / Expanding Window로 실행합니다.

    개선 사항:
    - 선택된 상위/하위 `2k` 종목 내부에서만 베타·사이즈 중립화(`project_selected_only=True`)
    - 이벤트 유형 필터(`event_types`, 예: 결정일 단독 vs 의사록 단독) 및 과거 학습창 기준
      서프라이즈 강도 상위 분위 진입 필터(`min_surprise_quantile`) 지원
    - 풀 스프레드 기준 왕복 비용(`sum(|w_i| * spread_i)`, 1.0 롱 + 1.0 숏 = 2x 노셔널 × 풀 스프레드)
      및 손익분기 거래비용(`breakeven_roundtrip_bps`) 보고
    """
    if panel_df.empty or event_wide_df.empty or not splits:
        return {"status": "insufficient_data", "n_events": 0}

    allowed_types = set(event_types) if event_types is not None else None
    oos_panel_chunks: list[pd.DataFrame] = []
    event_perf_rows: list[dict[str, Any]] = []

    for sp in splits:
        tr_ev = event_wide_df[event_wide_df["event_id"].isin(sp.train_event_ids)].copy()
        te_ev = event_wide_df[event_wide_df["event_id"].isin(sp.test_event_ids)].copy()
        if allowed_types is not None:
            tr_ev = tr_ev[tr_ev["event_type"].isin(allowed_types)]
            te_ev = te_ev[te_ev["event_type"].isin(allowed_types)]
        if tr_ev.empty or te_ev.empty:
            continue

        # 학습 구간에서만 직교화 파라미터 추정 -> 테스트 구간 적용
        tr_orth = fit_apply_sequential_orthogonalization(tr_ev, tr_ev)
        te_orth = fit_apply_sequential_orthogonalization(tr_ev, te_ev)
        ch_surp_cols = [f"S_ch_{c}" for c in channels]

        # 학습 구간 기준 채널 서프라이즈 L2 norm 임계치 (서프라이즈 강도 필터링 시 룩어헤드 0)
        surp_thresh = 0.0
        if min_surprise_quantile > 0.0:
            tr_mat = tr_orth[ch_surp_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            tr_sd = np.nanstd(tr_mat, axis=0, ddof=1)
            tr_sd = np.where(np.isfinite(tr_sd) & (tr_sd > 1e-12), tr_sd, 1.0)
            tr_norm = np.sqrt(np.nanmean((tr_mat / tr_sd) ** 2, axis=1))
            tr_norm_fin = tr_norm[np.isfinite(tr_norm)]
            if len(tr_norm_fin) >= 5:
                surp_thresh = float(np.quantile(tr_norm_fin, min_surprise_quantile))
            te_mat = te_orth[ch_surp_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            te_orth["_surp_norm"] = np.sqrt(np.nanmean((te_mat / tr_sd) ** 2, axis=1))
        else:
            te_orth["_surp_norm"] = np.inf

        te_panel = panel_df[panel_df["event_id"].isin(sp.test_event_ids)].merge(
            te_orth[["event_id", "_surp_norm", *ch_surp_cols]],
            on="event_id",
            how="inner",
        )
        if allowed_types is not None and "event_type" in te_panel.columns:
            te_panel = te_panel[te_panel["event_type"].isin(allowed_types)]
        if te_panel.empty:
            continue

        # 내적 예측 수익률: hat_r_{i,t} = sum_k S^{ch_k}_t * sens_{i,k,t-1}
        pred_r = np.zeros(len(te_panel), dtype=np.float64)
        valid_any = np.zeros(len(te_panel), dtype=bool)
        for ch in channels:
            s_col = f"S_ch_{ch}"
            sens_col = CHANNEL_TO_SENS_COL[ch]
            if s_col in te_panel.columns and sens_col in te_panel.columns:
                sv = pd.to_numeric(te_panel[s_col], errors="coerce").to_numpy(dtype=np.float64)
                kv = pd.to_numeric(te_panel[sens_col], errors="coerce").to_numpy(dtype=np.float64)
                ok = np.isfinite(sv) & np.isfinite(kv)
                pred_r[ok] += sv[ok] * kv[ok]
                valid_any |= ok
        te_panel["pred_ret_c"] = np.where(valid_any, pred_r, np.nan)
        oos_panel_chunks.append(te_panel)

        # 이벤트별 시장·베타·사이즈 중립 롱숏 포트폴리오 수익률 계산
        for eid, grp in te_panel.groupby("event_id", sort=False):
            if min_surprise_quantile > 0.0:
                sn = float(grp["_surp_norm"].iloc[0])
                if not np.isfinite(sn) or sn < surp_thresh:
                    continue

            y = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=np.float64)
            sig = pd.to_numeric(grp["pred_ret_c"], errors="coerce").to_numpy(dtype=np.float64)
            mask = np.isfinite(y) & np.isfinite(sig)
            if int(mask.sum()) < 10:
                continue

            sub = grp.loc[mask]
            exp_cols = [c for c in ("beta_uncond", "size_log_dvol") if c in sub.columns]
            exposures = (
                sub[exp_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                if exp_cols
                else None
            )
            w = neutralize_long_short_weights(
                sub["pred_ret_c"].to_numpy(dtype=np.float64),
                exposures=exposures,
                quantile=quantile,
                project_selected_only=project_selected_only,
            )
            if float(np.sum(np.abs(w))) <= 1e-12:
                continue

            n_active = int(np.sum(np.abs(w) > 1e-10))
            y_sub = sub[target_col].to_numpy(dtype=np.float64)
            gross_ret = float(np.dot(w, y_sub))
            spreads = (
                pd.to_numeric(sub["median_spread_proxy"], errors="coerce")
                .fillna(0.0004)
                .to_numpy(dtype=np.float64)
                if "median_spread_proxy" in sub.columns
                else np.full(len(sub), 0.0004, dtype=np.float64)
            )
            # 왕복 비용: 1.0 롱(진입+청산 = 1 풀 스프레드) + 1.0 숏(진입+청산 = 1 풀 스프레드) = sum(|w_i| * spread_i)
            base_cost = float(np.sum(np.abs(w) * spreads))

            row: dict[str, Any] = {
                "event_id": str(eid),
                "event_date": str(sub["event_date"].iloc[0]),
                "event_type": str(sub["event_type"].iloc[0]) if "event_type" in sub.columns else "",
                "year": int(str(sub["event_date"].iloc[0])[:4]),
                "fold_id": int(sp.fold_id),
                "cluster_id": int(sub["cluster_id"].iloc[0]) if "cluster_id" in sub.columns else -1,
                "n_stocks": int(len(sub)),
                "n_active_stocks": n_active,
                "gross_ret": gross_ret,
                "base_roundtrip_cost": base_cost,
                "net_beta_exposure": (
                    float(np.dot(w, sub["beta_uncond"].fillna(1.0).to_numpy(dtype=np.float64)))
                    if "beta_uncond" in sub.columns
                    else np.nan
                ),
            }
            for cm in cost_multipliers:
                row[f"net_ret_{cm:.1f}x"] = gross_ret - cm * base_cost
            row["net_ret"] = gross_ret - primary_cost_mult * base_cost
            event_perf_rows.append(row)

    if not event_perf_rows:
        return {"status": "no_oos_trades", "n_events": 0}

    perf_df = pd.DataFrame(event_perf_rows).sort_values(["event_date", "event_id"]).reset_index(drop=True)
    oos_panel = pd.concat(oos_panel_chunks, ignore_index=True)

    # Fama-MacBeth 2단계 횡단면 검정 (통제변수 포함)
    fm_res = fama_macbeth_two_pass(
        oos_panel,
        target_col=target_col,
        signal_col="pred_ret_c",
        control_cols=controls,
    )

    # 실제 연간 거래 빈도 자동 반영 (필터링 시 periods_per_year 과대 연율화 방지)
    years_span = max(
        (pd.to_datetime(perf_df["event_date"].max()) - pd.to_datetime(perf_df["event_date"].min())).days / 365.25,
        1.0,
    )
    eff_periods_per_year = min(float(periods_per_year), float(len(perf_df)) / years_span)

    n_trials_for_dsr = (registry.count_trials() + 1) if registry is not None else 1
    gross_dsr = deflated_sharpe_ratio(
        perf_df["gross_ret"].to_numpy(),
        n_trials=n_trials_for_dsr,
        periods_per_year=eff_periods_per_year,
    )
    net_dsr = deflated_sharpe_ratio(
        perf_df["net_ret"].to_numpy(),
        n_trials=n_trials_for_dsr,
        periods_per_year=eff_periods_per_year,
    )
    boot = block_bootstrap_mean_sharpe(
        perf_df,
        return_col="net_ret",
        cluster_col="cluster_id",
        periods_per_year=eff_periods_per_year,
    )

    # 비용 민감도 요약 (1.0x / 1.5x / 2.0x)
    cost_sensitivity: dict[str, dict[str, float]] = {}
    for cm in cost_multipliers:
        col = f"net_ret_{cm:.1f}x"
        d_cm = deflated_sharpe_ratio(
            perf_df[col].to_numpy(),
            n_trials=n_trials_for_dsr,
            periods_per_year=eff_periods_per_year,
        )
        cost_sensitivity[f"{cm:.1f}x"] = {
            "mean_ret": float(perf_df[col].mean()),
            "sharpe_ann": float(d_cm["sr_annualized"]),
            "dsr_z": float(d_cm["dsr_z"]),
            "dsr_prob": float(d_cm["dsr_prob"]),
        }

    # "비용 전 유의, 비용 후 소멸" 명시적 판정 (PDF p.12)
    gross_mean = float(perf_df["gross_ret"].mean())
    net_mean = float(perf_df["net_ret"].mean())
    mean_base_cost = float(perf_df["base_roundtrip_cost"].mean())
    cost_verdict = "survived_after_cost"
    if gross_mean > 0 and net_mean <= 0:
        cost_verdict = "gross_positive_eroded_after_cost"
    elif gross_mean <= 0:
        cost_verdict = "no_gross_edge"

    yearly = (
        perf_df.groupby("year", as_index=False)
        .agg(
            n_events=("event_id", "count"),
            gross_mean=("gross_ret", "mean"),
            net_mean=("net_ret", "mean"),
            hit_rate=("net_ret", lambda s: float((s > 0).mean())),
        )
        .to_dict("records")
    )

    if registry is not None:
        registry.log_spec(
            stage="stage_3",
            strategy="C_channel_cross_section",
            model_version=model_version,
            variant=variant,
            section=section,
            include_reddit=include_reddit,
            target=target_col,
            period_start=str(perf_df["event_date"].min()),
            period_end=str(perf_df["event_date"].max()),
            cost_mult=primary_cost_mult,
            controls=list(controls),
            params={
                "quantile": quantile,
                "channels": list(channels),
                "event_types": list(event_types) if event_types is not None else "all",
                "min_surprise_quantile": min_surprise_quantile,
                "project_selected_only": project_selected_only,
            },
            n_events=len(perf_df),
            gross_sharpe=float(gross_dsr["sr_annualized"]),
            net_sharpe=float(net_dsr["sr_annualized"]),
            dsr_z=float(net_dsr["dsr_z"]),
            dsr_prob=float(net_dsr["dsr_prob"]),
            net_mean_ret=net_mean,
            t_stat=fm_res.get("t_stat"),
            p_value=fm_res.get("p_value"),
            notes=cost_verdict,
        )

    return {
        "status": "ok",
        "strategy": "C_channel_cross_section",
        "variant": variant,
        "include_reddit": include_reddit,
        "target_col": target_col,
        "event_types": list(event_types) if event_types is not None else "all",
        "min_surprise_quantile": float(min_surprise_quantile),
        "project_selected_only": bool(project_selected_only),
        "n_events": int(len(perf_df)),
        "avg_active_stocks": float(perf_df["n_active_stocks"].mean()),
        "eff_periods_per_year": float(eff_periods_per_year),
        "gross_mean_ret": gross_mean,
        "net_mean_ret": net_mean,
        "mean_base_roundtrip_cost_bps": float(mean_base_cost * 1e4),
        "mean_primary_cost_bps": float(mean_base_cost * primary_cost_mult * 1e4),
        "breakeven_roundtrip_bps": float(max(gross_mean, 0.0) * 1e4),
        "gross_sharpe_ann": float(gross_dsr["sr_annualized"]),
        "net_sharpe_ann": float(net_dsr["sr_annualized"]),
        "dsr_z": float(net_dsr["dsr_z"]),
        "dsr_prob": float(net_dsr["dsr_prob"]),
        "n_trials_used_in_dsr": n_trials_for_dsr,
        "cost_verdict": cost_verdict,
        "cost_sensitivity": cost_sensitivity,
        "bootstrap": boot,
        "fama_macbeth": {k: v for k, v in fm_res.items() if k != "per_event_coefs"},
        "yearly_breakdown": yearly,
        "event_returns_df": perf_df,
    }
