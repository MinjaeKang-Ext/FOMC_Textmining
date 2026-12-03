"""전략 C-Index (비교 엔진) — 나스닥 지수 예측 및 지수 베타 후행/타이밍 전략.

사용자 제안 구조의 정식 실증 비교:
- 종목별 6채널 이벤트 민감도(희소 이벤트 12~100건 추정, 고분산) 대신,
  일봉 36개월(756거래일)로 정밀 추정된 **나스닥 지수 민감도(`beta_uncond`)**를 사용.
- 이벤트 충격은 종목별이 아닌 **나스닥 지수(`NDX`/`QQQ`) 수준에서만** 판단하고,
  3가지 명시적 변형을 동일한 Purged Expanding Window / Walk-Forward로 호스레이스 비교:
  1. `index_direct_text`: FOMC 직교 텍스트 서프라이즈로 나스닥 지수 사후 수익률(`ret_fwd_h`)을
     과거 전용 Ridge로 예측 → `QQQ` ETF를 직접 방향성 매매 (초저비용 ~1.5 bps 왕복).
  2. `beta_timing_text`: 동일한 지수 방향 예측 `hat_R_NDX`를 기반으로
     **달러·사이즈 중립 / 의도적 베타 노출** 고베타 롱 · 저베타 숏(하락 예측 시 역전) 포트폴리오 구축.
     (주의: 지수 베타 기반 전략은 베타 중립을 걸면 신호가 0이 되므로 시장/베타 타이밍 전략으로 분류.)
  3. `beta_trailing_ret0`: 발표 당일 나스닥 지수 실제 변동폭(`NDX ret_0`)에 대해
     과거 학습창에서 모멘텀(+)/반전(-) 부호를 학습하거나 순방향 추종해 종목별 `beta_uncond`로
     사후 포지션을 후행 배치하는 전략(및 `QQQ` 직접 후행 비교).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.eval.purged_cv import WalkForwardSplit
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import block_bootstrap_mean_sharpe, deflated_sharpe_ratio
from src.expect.expectations import fit_apply_sequential_orthogonalization
from src.label.baselines import CHANNELS
from src.strat.strategy_c import neutralize_long_short_weights


def _fit_ridge_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    alpha: float = 5.0,
    include_intercept: bool = False,
) -> np.ndarray:
    """표준화 Ridge 회귀를 학습 구간에서만 적합해 테스트 구간 순수 타이밍 신호를 반환합니다.

    주의: `include_intercept=False`(기본값)로 설정해 나스닥의 장기 상승 드리프트(`mu_y > 0`)가
    항상 롱(+1) 포지션으로 위장되어 가짜 타이밍 알파로 오인되는 함정을 원천 차단합니다.
    """
    valid = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1)
    n_valid = int(valid.sum())
    if n_valid < max(X_tr.shape[1] + 4, 10):
        return np.full(len(X_te), np.nan, dtype=np.float64)

    Xv = X_tr[valid]
    yv = y_tr[valid]
    mu_x = Xv.mean(axis=0)
    sd_x = Xv.std(axis=0, ddof=1)
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    Xz = (Xv - mu_x) / sd_x
    mu_y = float(yv.mean())
    yc = yv - mu_y

    p = Xz.shape[1]
    A = Xz.T @ Xz + float(alpha) * np.eye(p, dtype=np.float64)
    coef = np.linalg.solve(A, Xz.T @ yc)

    out = np.full(len(X_te), np.nan, dtype=np.float64)
    te_ok = np.all(np.isfinite(X_te), axis=1)
    if te_ok.any():
        Xte_z = (X_te[te_ok] - mu_x) / sd_x
        out[te_ok] = (mu_y if include_intercept else 0.0) + Xte_z @ coef
    return out


def _summarize_trade_series(
    perf_df: pd.DataFrame,
    *,
    name: str,
    cost_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
    primary_cost_mult: float = 1.5,
    periods_per_year: float = 16.0,
    n_trials: int = 1,
) -> dict[str, Any]:
    if perf_df.empty:
        return {"status": "no_oos_trades", "strategy": name, "n_events": 0}

    df = perf_df.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    years_span = max(
        (pd.to_datetime(df["event_date"].max()) - pd.to_datetime(df["event_date"].min())).days / 365.25,
        1.0,
    )
    eff_ppy = min(float(periods_per_year), float(len(df)) / years_span)

    gross_dsr = deflated_sharpe_ratio(df["gross_ret"].to_numpy(), n_trials=n_trials, periods_per_year=eff_ppy)
    net_dsr = deflated_sharpe_ratio(df["net_ret"].to_numpy(), n_trials=n_trials, periods_per_year=eff_ppy)
    boot = block_bootstrap_mean_sharpe(df, return_col="net_ret", cluster_col="cluster_id", periods_per_year=eff_ppy)

    cost_sens: dict[str, dict[str, float]] = {}
    for cm in cost_multipliers:
        col = f"net_ret_{cm:.1f}x"
        d_cm = deflated_sharpe_ratio(df[col].to_numpy(), n_trials=n_trials, periods_per_year=eff_ppy)
        cost_sens[f"{cm:.1f}x"] = {
            "mean_ret": float(df[col].mean()),
            "sharpe_ann": float(d_cm["sr_annualized"]),
            "dsr_z": float(d_cm["dsr_z"]),
            "dsr_prob": float(d_cm["dsr_prob"]),
        }

    gross_mean = float(df["gross_ret"].mean())
    net_mean = float(df["net_ret"].mean())
    mean_cost = float(df["base_roundtrip_cost"].mean())
    verdict = "survived_after_cost"
    if gross_mean > 0 and net_mean <= 0:
        verdict = "gross_positive_eroded_after_cost"
    elif gross_mean <= 0:
        verdict = "no_gross_edge"

    return {
        "status": "ok",
        "strategy": name,
        "n_events": int(len(df)),
        "eff_periods_per_year": float(eff_ppy),
        "gross_mean_ret": gross_mean,
        "net_mean_ret": net_mean,
        "mean_primary_cost_bps": float(mean_cost * primary_cost_mult * 1e4),
        "breakeven_roundtrip_bps": float(max(gross_mean, 0.0) * 1e4),
        "gross_sharpe_ann": float(gross_dsr["sr_annualized"]),
        "net_sharpe_ann": float(net_dsr["sr_annualized"]),
        "dsr_z": float(net_dsr["dsr_z"]),
        "dsr_prob": float(net_dsr["dsr_prob"]),
        "hit_rate_gross": float((df["gross_ret"] > 0).mean()),
        "hit_rate_net": float((df["net_ret"] > 0).mean()),
        "long_fraction": (
            float((df["pred_signal"] > 0).mean()) if "pred_signal" in df.columns else np.nan
        ),
        "avg_abs_net_beta": (
            float(df["net_beta_exposure"].abs().mean()) if "net_beta_exposure" in df.columns else np.nan
        ),
        "cost_verdict": verdict,
        "cost_sensitivity": cost_sens,
        "bootstrap": boot,
    }


def run_strategy_c_index_comparison(
    *,
    panel_df: pd.DataFrame,
    event_wide_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    splits: Sequence[WalkForwardSplit],
    target_col: str = "ret_fwd_5",
    index_symbol: str = "QQQ",
    signal_index_symbol: str = "NDX",
    channels: Sequence[str] = CHANNELS,
    quantile: float = 0.20,
    ridge_alpha: float = 10.0,
    index_roundtrip_spread: float = 0.00015,  # QQQ 풀 왕복 스프레드 1.5 bps (1.5x = 2.25 bps)
    cost_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
    primary_cost_mult: float = 1.5,
    event_types: Sequence[str] | None = None,
    model_version: str = "apel_grimaldi_v1",
    variant: str = "masked",
    registry: SpecRegistry | None = None,
    periods_per_year: float = 16.0,
) -> dict[str, Any]:
    """나스닥 지수 예측 + 종목별 지수 베타(`beta_uncond`) 후행/타이밍 4종 비교 실행기.

    비교 변형:
    1. `index_direct_text`: 텍스트 직교 채널 → 지수 사후 수익률 Ridge 예측 → QQQ 직접 매매
    2. `beta_timing_text`: 위 지수 예측 방향 × 종목 `beta_uncond` 상위 20% vs 하위 20% (달러·사이즈 중립, 의도적 베타 노출)
    3. `index_trailing_ret0`: 발표 당일 지수 변동폭(`NDX ret_0`) → 사후 지수 수익률 모멘텀/반전 부호 학습 → QQQ 직접 후행
    4. `beta_trailing_ret0`: 발표 당일 지수 변동폭(`NDX ret_0`)을 순방향(또는 학습 부호)으로 종목 `beta_uncond` 롱숏에 후행 배치
    """
    if panel_df.empty or event_wide_df.empty or benchmark_summary_df.empty or not splits:
        return {"status": "insufficient_data"}

    allowed_types = set(event_types) if event_types is not None else None

    # 벤치마크 지수 수익률 준비 (매매용 QQQ + 신호용 NDX)
    bs_trade = benchmark_summary_df[benchmark_summary_df["symbol"] == index_symbol].copy()
    if bs_trade.empty:
        bs_trade = benchmark_summary_df[benchmark_summary_df["symbol"] == signal_index_symbol].copy()
    bs_sig = benchmark_summary_df[benchmark_summary_df["symbol"] == signal_index_symbol].copy()
    if bs_trade.empty or bs_sig.empty or target_col not in bs_trade.columns:
        return {"status": "missing_benchmark_columns"}

    bs_trade = bs_trade.rename(columns={"event_id": "legacy_event_id"})
    bs_sig = bs_sig.rename(columns={"event_id": "legacy_event_id"})
    bs_trade["legacy_event_id"] = bs_trade["legacy_event_id"].astype(str)
    bs_sig["legacy_event_id"] = bs_sig["legacy_event_id"].astype(str)

    ew = event_wide_df.copy()
    ew["legacy_event_id"] = ew["legacy_event_id"].astype(str)
    ew = ew.merge(
        bs_trade[["legacy_event_id", target_col]].drop_duplicates("legacy_event_id").rename(
            columns={target_col: "idx_target_ret"}
        ),
        on="legacy_event_id",
        how="inner",
    ).merge(
        bs_sig[["legacy_event_id", "ret_0"]].drop_duplicates("legacy_event_id").rename(
            columns={"ret_0": "ndx_ret_0"}
        ),
        on="legacy_event_id",
        how="left",
    )

    if "cluster_id" not in ew.columns and "cluster_id" in panel_df.columns:
        cmap = panel_df.drop_duplicates("event_id").set_index("event_id")["cluster_id"].to_dict()
        ew["cluster_id"] = ew["event_id"].map(cmap).fillna(-1).astype(int)
    elif "cluster_id" not in ew.columns:
        ew["cluster_id"] = -1

    # 종목 패널 인덱스화 (빠른 조회)
    panel_by_ev: dict[str, pd.DataFrame] = {
        str(eid): grp for eid, grp in panel_df.groupby("event_id", sort=False)
    }

    rows_idx_text: list[dict[str, Any]] = []
    rows_beta_text: list[dict[str, Any]] = []
    rows_idx_ret0: list[dict[str, Any]] = []
    rows_beta_ret0_follow: list[dict[str, Any]] = []
    rows_beta_ret0_learned: list[dict[str, Any]] = []
    rows_always_long_idx: list[dict[str, Any]] = []

    ch_cols = [f"S_ch_{c}" for c in channels]

    def _compute_beta_ls(grp: pd.DataFrame, direction: float) -> tuple[float, float, float] | None:
        """달러·사이즈 중립, 의도적 베타 노출 롱숏 (direction > 0 -> 고베타 롱/저베타 숏)."""
        if not np.isfinite(direction) or abs(direction) <= 1e-12:
            return None
        sub = grp.dropna(subset=["beta_uncond", target_col]).copy()
        if len(sub) < 12:
            return None
        sig = np.sign(direction) * pd.to_numeric(sub["beta_uncond"], errors="coerce").to_numpy(dtype=np.float64)
        # 베타는 신호 그 자체이므로 사이즈(`size_log_dvol`)만 중립화하고 베타는 의도적으로 남김
        exp = (
            sub[["size_log_dvol"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if "size_log_dvol" in sub.columns
            else None
        )
        w = neutralize_long_short_weights(sig, exposures=exp, quantile=quantile, project_selected_only=True)
        if float(np.sum(np.abs(w))) <= 1e-12:
            return None
        y = pd.to_numeric(sub[target_col], errors="coerce").to_numpy(dtype=np.float64)
        spreads = (
            pd.to_numeric(sub["median_spread_proxy"], errors="coerce").fillna(0.0004).to_numpy(dtype=np.float64)
            if "median_spread_proxy" in sub.columns
            else np.full(len(sub), 0.0004, dtype=np.float64)
        )
        gross = float(np.dot(w, y))
        base_cost = float(np.sum(np.abs(w) * spreads))
        net_beta = float(np.dot(w, pd.to_numeric(sub["beta_uncond"], errors="coerce").to_numpy(dtype=np.float64)))
        return gross, base_cost, net_beta

    def _pack_row(
        eid: str,
        edate: str,
        cid: int,
        gross: float,
        base_cost: float,
        net_beta: float,
        pred_val: float,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "event_id": eid,
            "event_date": edate,
            "cluster_id": cid,
            "gross_ret": gross,
            "base_roundtrip_cost": base_cost,
            "net_beta_exposure": net_beta,
            "pred_signal": pred_val,
        }
        for cm in cost_multipliers:
            row[f"net_ret_{cm:.1f}x"] = gross - cm * base_cost
        row["net_ret"] = gross - primary_cost_mult * base_cost
        return row

    for sp in splits:
        tr_ev = ew[ew["event_id"].isin(sp.train_event_ids)].copy()
        te_ev = ew[ew["event_id"].isin(sp.test_event_ids)].copy()
        if allowed_types is not None:
            tr_ev = tr_ev[tr_ev["event_type"].isin(allowed_types)]
            te_ev = te_ev[te_ev["event_type"].isin(allowed_types)]
        if tr_ev.empty or te_ev.empty:
            continue

        tr_orth = fit_apply_sequential_orthogonalization(tr_ev, tr_ev)
        te_orth = fit_apply_sequential_orthogonalization(tr_ev, te_ev)

        # (1) 텍스트 6채널 직교 서프라이즈 -> 나스닥 지수 사후 수익률 Ridge 예측
        X_tr_txt = tr_orth[ch_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        y_tr = pd.to_numeric(tr_orth["idx_target_ret"], errors="coerce").to_numpy(dtype=np.float64)
        X_te_txt = te_orth[ch_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        pred_txt = _fit_ridge_predict(X_tr_txt, y_tr, X_te_txt, alpha=ridge_alpha)

        # (2) 발표 당일 지수 변동폭(ret_0) -> 사후 지수 수익률 모멘텀/반전 학습 예측
        X_tr_r0 = pd.to_numeric(tr_orth["ndx_ret_0"], errors="coerce").to_numpy(dtype=np.float64).reshape(-1, 1)
        X_te_r0 = pd.to_numeric(te_orth["ndx_ret_0"], errors="coerce").to_numpy(dtype=np.float64).reshape(-1, 1)
        pred_r0_learned = _fit_ridge_predict(X_tr_r0, y_tr, X_te_r0, alpha=1.0)

        for idx_i, r in enumerate(te_orth.itertuples(index=False)):
            eid = str(r.event_id)
            edate = str(r.event_date)
            cid = int(getattr(r, "cluster_id", -1))
            y_idx = float(getattr(r, "idx_target_ret"))
            r0_val = float(getattr(r, "ndx_ret_0"))
            grp = panel_by_ev.get(eid)

            # A. 텍스트 예측 기반 지수 직접 매매 & 고베타/저베타 롱숏 (순수 0-절편 타이밍)
            if np.isfinite(y_idx):
                rows_always_long_idx.append(
                    _pack_row(eid, edate, cid, y_idx, float(index_roundtrip_spread), 1.0, 1.0)
                )
            p_txt = float(pred_txt[idx_i])
            if np.isfinite(p_txt) and abs(p_txt) > 1e-12 and np.isfinite(y_idx):
                pos = float(np.sign(p_txt))
                rows_idx_text.append(
                    _pack_row(eid, edate, cid, pos * y_idx, float(index_roundtrip_spread), pos, p_txt)
                )
                if grp is not None:
                    bls = _compute_beta_ls(grp, p_txt)
                    if bls is not None:
                        rows_beta_text.append(_pack_row(eid, edate, cid, bls[0], bls[1], bls[2], p_txt))

            # B. 당일 지수 변동폭(ret_0) 후행 전략 (학습 부호 vs 단순 순방향 추종)
            p_r0 = float(pred_r0_learned[idx_i])
            if np.isfinite(p_r0) and abs(p_r0) > 1e-12 and np.isfinite(y_idx):
                pos0 = float(np.sign(p_r0))
                rows_idx_ret0.append(
                    _pack_row(eid, edate, cid, pos0 * y_idx, float(index_roundtrip_spread), pos0, p_r0)
                )
                if grp is not None:
                    bls0 = _compute_beta_ls(grp, p_r0)
                    if bls0 is not None:
                        rows_beta_ret0_learned.append(_pack_row(eid, edate, cid, bls0[0], bls0[1], bls0[2], p_r0))

            if np.isfinite(r0_val) and abs(r0_val) > 1e-12 and grp is not None:
                bls_f = _compute_beta_ls(grp, r0_val)
                if bls_f is not None:
                    rows_beta_ret0_follow.append(_pack_row(eid, edate, cid, bls_f[0], bls_f[1], bls_f[2], r0_val))

    n_trials_base = (registry.count_trials() + 1) if registry is not None else 1
    results = {
        "benchmark_always_long_index": _summarize_trade_series(
            pd.DataFrame(rows_always_long_idx),
            name=f"Benchmark_Always_Long ({index_symbol})",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=1,
        ),
        "index_direct_text": _summarize_trade_series(
            pd.DataFrame(rows_idx_text),
            name=f"C_index_direct_text ({index_symbol})",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=n_trials_base,
        ),
        "beta_timing_text": _summarize_trade_series(
            pd.DataFrame(rows_beta_text),
            name="C_beta_timing_text (High-vs-Low Beta LS)",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=n_trials_base + 1,
        ),
        "index_trailing_ret0_learned": _summarize_trade_series(
            pd.DataFrame(rows_idx_ret0),
            name=f"C_index_trailing_ret0_learned ({index_symbol})",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=n_trials_base + 2,
        ),
        "beta_trailing_ret0_follow": _summarize_trade_series(
            pd.DataFrame(rows_beta_ret0_follow),
            name="C_beta_trailing_ret0_follow (Momentum Beta LS)",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=n_trials_base + 3,
        ),
        "beta_trailing_ret0_learned": _summarize_trade_series(
            pd.DataFrame(rows_beta_ret0_learned),
            name="C_beta_trailing_ret0_learned (Learned Sign Beta LS)",
            cost_multipliers=cost_multipliers,
            primary_cost_mult=primary_cost_mult,
            periods_per_year=periods_per_year,
            n_trials=n_trials_base + 4,
        ),
    }

    if registry is not None:
        for key, res in results.items():
            if res.get("status") != "ok":
                continue
            registry.log_spec(
                stage="stage_3_index_comparison",
                strategy=res["strategy"],
                model_version=model_version,
                variant=variant,
                section="all",
                include_reddit=False,
                target=target_col,
                period_start=str(ew["event_date"].min()),
                period_end=str(ew["event_date"].max()),
                cost_mult=primary_cost_mult,
                controls=["size_log_dvol"] if "beta" in key else [],
                params={
                    "variant_key": key,
                    "index_symbol": index_symbol,
                    "ridge_alpha": ridge_alpha,
                    "event_types": list(event_types) if event_types is not None else "all",
                },
                n_events=int(res["n_events"]),
                gross_sharpe=float(res["gross_sharpe_ann"]),
                net_sharpe=float(res["net_sharpe_ann"]),
                dsr_z=float(res["dsr_z"]),
                dsr_prob=float(res["dsr_prob"]),
                net_mean_ret=float(res["net_mean_ret"]),
                notes=str(res["cost_verdict"]),
            )

    return {
        "status": "ok",
        "target_col": target_col,
        "index_symbol": index_symbol,
        "variant": variant,
        "event_types": list(event_types) if event_types is not None else "all",
        "results": results,
    }
