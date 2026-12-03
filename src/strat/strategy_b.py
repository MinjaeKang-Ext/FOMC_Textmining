"""전략 B (3단계 이후 옵션 데이터 연동) — 변동폭 스프레드 및 꼬리 리스크 의무 보고 모듈.

연구 설계서 p.10 구현:
- 이벤트 전용 분산 분리: 만기 두 개의 옵션 내재분산 차분으로 일반 세션 분산 제거
- 텍스트 예측 변동폭: Walk-forward 학습으로 `agent_disp`, `unc_mkt`, `gap_red_mkt`,
  과거 FOMC Parkinson 변동성(및 전략 D 잔차 이견도)에서 이벤트 변동폭 예측
- 포지션: 예측 < 내재면 스트래들 매도, 예측 > 내재면 매수 (전일 종가 진입 -> 익일 종가 정리)
- 꼬리 보고 의무 (PDF p.10): 최대손실(max_loss), CVaR 5%, 손실 상위 3개 이벤트 기여도를 별도 필수 보고!
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.eval.purged_cv import WalkForwardSplit
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import deflated_sharpe_ratio


def extract_event_only_iv(
    iv_short: float,
    t_short_days: float,
    iv_long: float,
    t_long_days: float,
    *,
    trading_days_per_year: float = 252.0,
) -> float:
    """두 만기 옵션의 총 분산 차분으로 일반 세션 분산을 제거한 이벤트 전용 일별 변동성(sigma_event)을 추출합니다.

    Var_short = sigma_event^2 + (T_short - 1) * sigma_normal^2
    Var_long  = sigma_event^2 + (T_long  - 1) * sigma_normal^2
    => sigma_normal^2 = (Var_long - Var_short) / (T_long - T_short)
    => sigma_event^2  = Var_short - (T_short - 1) * sigma_normal^2
    """
    if not (
        np.isfinite(iv_short)
        and np.isfinite(iv_long)
        and t_long_days > t_short_days >= 1.0
    ):
        return np.nan
    var_short = (iv_short ** 2) * (t_short_days / trading_days_per_year)
    var_long = (iv_long ** 2) * (t_long_days / trading_days_per_year)
    var_normal_per_day = (var_long - var_short) / (t_long_days - t_short_days)
    var_event = var_short - max(t_short_days - 1.0, 0.0) * max(var_normal_per_day, 0.0)
    if var_event <= 0.0:
        return np.nan
    return float(np.sqrt(var_event))


def compute_tail_risk_report(
    event_returns_df: pd.DataFrame,
    *,
    return_col: str = "net_ret",
    event_col: str = "event_id",
    date_col: str = "event_date",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """PDF p.10 의무 보고 항목: 최대손실, CVaR 5%, 손실 상위 3개 이벤트 및 누적손실 기여도."""
    df = event_returns_df.dropna(subset=[return_col]).copy()
    if df.empty:
        return {
            "max_loss": np.nan,
            "var_5pct": np.nan,
            "cvar_5pct": np.nan,
            "top3_loss_events": [],
            "top3_share_of_total_losses": np.nan,
        }

    r = df[return_col].to_numpy(dtype=np.float64)
    q = float(np.quantile(r, alpha))
    tail = r[r <= q]
    cvar = float(np.mean(tail)) if len(tail) > 0 else float(np.min(r))

    worst = df.sort_values(return_col, ascending=True).head(3)
    losses_only = r[r < 0]
    total_abs_loss = float(np.sum(np.abs(losses_only))) if len(losses_only) > 0 else 0.0
    top3_abs_loss = float(np.sum(np.abs(np.minimum(worst[return_col].to_numpy(dtype=np.float64), 0.0))))

    top3_records = [
        {
            "event_id": str(row[event_col]),
            "event_date": str(row[date_col]) if date_col in worst.columns else "",
            "ret": float(row[return_col]),
        }
        for _, row in worst.iterrows()
    ]
    return {
        "max_loss": float(np.min(r)),
        "var_5pct": q,
        "cvar_5pct": cvar,
        "top3_loss_events": top3_records,
        "top3_share_of_total_losses": (
            float(top3_abs_loss / total_abs_loss) if total_abs_loss > 1e-12 else 0.0
        ),
    }


POST_RELEASE_ONLY_FEATURES: frozenset[str] = frozenset(
    {
        "agent_disp",
        "hawk_real",
        "hawk_l1_real",
        "disagree_l3",
        "qshare_l4",
        "kuttner_surp",
        "parkinson_0",
        "gk_0",
    }
)


def run_strategy_b(
    *,
    event_wide_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    splits: Sequence[WalkForwardSplit],
    benchmark_window_df: pd.DataFrame | None = None,
    options_straddle_df: pd.DataFrame | None = None,
    benchmark_symbol: str = "NDX",
    mode: str = "post_release_vol",
    target_vol_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    log_target: bool = True,
    registry: SpecRegistry | None = None,
) -> dict[str, Any]:
    """전략 B 실행기: 시점별 룩어헤드 0 변동성 예측(OOS) + 옵션 데이터 확보 시 스트래들 매매 및 꼬리 보고.

    시점 모드(`mode`):
    - `"ex_ante_pre_event"` (전일 종가 진입 -> 발표 당일 `parkinson_0` 예측):
      당일 문서 피처(`agent_disp`, `parkinson_0` 등)를 코드 레벨에서 자동 차단해 순수 사전 피처만 사용.
    - `"post_release_vol"` (발표 당일 종가 진입 -> 사후 변동성 `parkinson_p1` / `post1_parkinson_2d` / `parkinson_5` 예측):
      당일 공개된 텍스트 `agent_disp` 및 당일 변동성 `parkinson_0`을 룩어헤드 0으로 활용.
    - `log_target=True`(기본): HAR-RV 표준에 따라 `log(vol)` 공간에서 Walk-Forward OLS 적합 후
      로그 공간 OOS R²와 원 스케일 OOS R²를 모두 보고.
    """
    if mode not in ("ex_ante_pre_event", "post_release_vol"):
        raise ValueError(f"지원하지 않는 전략 B mode입니다: {mode}")

    if target_vol_col is None:
        target_vol_col = "parkinson_0" if mode == "ex_ante_pre_event" else "parkinson_p1"
    if feature_cols is None:
        if mode == "ex_ante_pre_event":
            feature_cols = ("pre_parkinson_1d", "pre_parkinson_5d", "pre_parkinson_20d", "unc_mkt", "gap_red_mkt")
        else:
            feature_cols = ("parkinson_0", "pre_parkinson_5d", "pre_parkinson_20d", "agent_disp", "unc_mkt")

    # 1층 방어: ex_ante_pre_event 모드에서는 발표 후 피처 유입을 코드 레벨에서 원천 차단
    sanitized_feats: list[str] = []
    blocked_feats: list[str] = []
    for c in feature_cols:
        if mode == "ex_ante_pre_event" and c in POST_RELEASE_ONLY_FEATURES:
            blocked_feats.append(c)
        else:
            sanitized_feats.append(c)

    bench = benchmark_summary_df[benchmark_summary_df["symbol"] == benchmark_symbol].copy()
    bench = bench.rename(columns={"event_id": "legacy_event_id"})
    bench["legacy_event_id"] = bench["legacy_event_id"].astype(str)

    # 일별 윈도우 파일이 제공되면 pre_parkinson_1d(tau=-1)와 parkinson_p1(tau=+1) 자동 생성
    if benchmark_window_df is not None and not benchmark_window_df.empty:
        bw = benchmark_window_df[benchmark_window_df["symbol"] == benchmark_symbol]
        if not bw.empty and "parkinson_vol" in bw.columns:
            piv = bw.pivot_table(index="event_id", columns="tau", values="parkinson_vol", aggfunc="first")
            piv.index = piv.index.astype(str)
            if -1 in piv.columns and "pre_parkinson_1d" not in bench.columns:
                bench["pre_parkinson_1d"] = bench["legacy_event_id"].map(piv[-1])
            if 1 in piv.columns and "parkinson_p1" not in bench.columns:
                bench["parkinson_p1"] = bench["legacy_event_id"].map(piv[1])

    # parkinson_p1이 없는 구버전 폴백
    if target_vol_col == "parkinson_p1" and "parkinson_p1" not in bench.columns:
        target_vol_col = "post1_parkinson_2d" if "post1_parkinson_2d" in bench.columns else "parkinson_5"

    want_bench = sorted(
        {
            "legacy_event_id",
            target_vol_col,
            "pre_parkinson_1d",
            "pre_parkinson_5d",
            "pre_parkinson_20d",
            "parkinson_0",
            "parkinson_p1",
            "post1_parkinson_2d",
            "parkinson_5",
        }
    )
    ew = event_wide_df.copy()
    ew["legacy_event_id"] = ew["legacy_event_id"].astype(str)
    df = ew.merge(
        bench[[c for c in want_bench if c in bench.columns]].drop_duplicates("legacy_event_id"),
        on="legacy_event_id",
        how="inner",
    )

    avail_feats = [c for c in sanitized_feats if c in df.columns and df[c].notna().sum() >= 15]
    if target_vol_col not in df.columns or not avail_feats or not splits:
        return {"status": "insufficient_data", "mode": mode, "target_vol_col": target_vol_col}

    eps = 1e-6
    vol_like_cols = {
        "pre_parkinson_1d",
        "pre_parkinson_5d",
        "pre_parkinson_20d",
        "parkinson_0",
        "parkinson_p1",
        "post1_parkinson_2d",
        "parkinson_5",
    }

    def _transform_feat(series: pd.Series, col_name: str) -> pd.Series:
        v = pd.to_numeric(series, errors="coerce")
        if log_target and col_name in vol_like_cols:
            return pd.Series(np.where(np.isfinite(v) & (v > 0), np.log(np.maximum(v, eps)), np.nan), index=series.index)
        return v

    work_df = df[["event_id", "event_date", target_vol_col, *avail_feats]].copy()
    for c in avail_feats:
        work_df[c] = _transform_feat(work_df[c], c)
    y_level = pd.to_numeric(work_df[target_vol_col], errors="coerce")
    work_df["actual_level_val"] = y_level
    work_df["target_fit_val"] = (
        np.where(np.isfinite(y_level) & (y_level > 0), np.log(np.maximum(y_level, eps)), np.nan)
        if log_target
        else y_level
    )

    # Walk-Forward / Expanding Window OOS 변동성 예측 (baseline pre-vol only vs full model 병렬 산출)
    base_feats = [c for c in avail_feats if c in vol_like_cols]
    pred_rows: list[dict[str, Any]] = []
    for sp in splits:
        tr = work_df[work_df["event_id"].isin(sp.train_event_ids)]
        te = work_df[work_df["event_id"].isin(sp.test_event_ids)]
        tr_sub = tr[["target_fit_val", *avail_feats]].dropna()
        if len(tr_sub) < len(avail_feats) + 5:
            continue
        X_tr = np.column_stack([np.ones(len(tr_sub)), tr_sub[avail_feats].to_numpy(dtype=np.float64)])
        y_tr = tr_sub["target_fit_val"].to_numpy(dtype=np.float64)
        coef, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)

        # 비교용 베이스라인(사전 변동성만 사용) 계수
        coef_base = None
        if base_feats:
            Xb_tr = np.column_stack([np.ones(len(tr_sub)), tr_sub[base_feats].to_numpy(dtype=np.float64)])
            coef_base, *_ = np.linalg.lstsq(Xb_tr, y_tr, rcond=None)

        for r in te.itertuples(index=False):
            xv = np.array([float(getattr(r, c)) for c in avail_feats], dtype=np.float64)
            y_fit_actual = float(getattr(r, "target_fit_val"))
            y_lvl_actual = float(getattr(r, "actual_level_val"))
            if not (np.all(np.isfinite(xv)) and np.isfinite(y_fit_actual) and np.isfinite(y_lvl_actual)):
                continue
            pred_fit = float(np.concatenate([[1.0], xv]) @ coef)
            pred_lvl = float(np.exp(np.clip(pred_fit, -12.0, 2.0))) if log_target else float(max(pred_fit, eps))

            pred_base_fit = np.nan
            if coef_base is not None:
                xbv = np.array([float(getattr(r, c)) for c in base_feats], dtype=np.float64)
                pred_base_fit = float(np.concatenate([[1.0], xbv]) @ coef_base)

            pred_rows.append(
                {
                    "event_id": str(r.event_id),
                    "event_date": str(r.event_date),
                    "actual_vol": y_lvl_actual,
                    "pred_vol": pred_lvl,
                    "actual_fit": y_fit_actual,
                    "pred_fit": pred_fit,
                    "pred_base_fit": pred_base_fit,
                }
            )

    if not pred_rows:
        return {"status": "no_oos_vol_predictions", "mode": mode, "target_vol_col": target_vol_col}

    pred_df = pd.DataFrame(pred_rows)

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        m = np.isfinite(y_true) & np.isfinite(y_pred)
        if int(m.sum()) < 3:
            return float("nan")
        yt, yp = y_true[m], y_pred[m]
        sst = float(np.sum((yt - yt.mean()) ** 2))
        if sst <= 1e-16:
            return float("nan")
        return float(1.0 - np.sum((yt - yp) ** 2) / sst)

    oos_r2_level = _r2(pred_df["actual_vol"].to_numpy(), pred_df["pred_vol"].to_numpy())
    oos_r2_fit = _r2(pred_df["actual_fit"].to_numpy(), pred_df["pred_fit"].to_numpy())
    oos_r2_base_fit = _r2(pred_df["actual_fit"].to_numpy(), pred_df["pred_base_fit"].to_numpy())
    oos_corr = float(pred_df["actual_vol"].corr(pred_df["pred_vol"]))
    oos_corr_fit = float(pred_df["actual_fit"].corr(pred_df["pred_fit"]))

    if options_straddle_df is None or options_straddle_df.empty:
        return {
            "status": "awaiting_option_data",
            "strategy": "B_volatility_spread",
            "mode": mode,
            "target_vol_col": target_vol_col,
            "log_target": bool(log_target),
            "blocked_post_release_features": blocked_feats,
            "note": "옵션 데이터(CBOE DataShop/ORATS)는 3단계 통과 후 연동 예정; 룩어헤드 0 OOS 변동성 예측 성능만 산출됨.",
            "features_used": avail_feats,
            "n_oos_events": int(len(pred_df)),
            "oos_vol_r2": float(oos_r2_level),
            "oos_log_vol_r2": float(oos_r2_fit) if log_target else float(oos_r2_level),
            "oos_base_only_r2": float(oos_r2_base_fit),
            "oos_delta_r2_vs_base": float(oos_r2_fit - oos_r2_base_fit) if np.isfinite(oos_r2_base_fit) else np.nan,
            "oos_vol_corr": oos_corr,
            "oos_log_vol_corr": oos_corr_fit,
            "predictions_df": pred_df,
        }

    # 옵션 데이터 연동 시 스트래들 롱/숏 매매 및 꼬리 리스크 의무 보고
    trade = pred_df.merge(options_straddle_df, on="event_id", how="inner")
    if trade.empty:
        return {"status": "no_matched_option_events", "oos_vol_r2": float(oos_r2_level)}

    trade["vol_spread"] = trade["pred_vol"] - trade["implied_event_vol"]
    trade["position"] = np.where(trade["vol_spread"] > 0, 1.0, -1.0)
    trade["gross_ret"] = trade["position"] * trade["straddle_ret_long"]
    cost_col = trade["straddle_cost"] if "straddle_cost" in trade.columns else 0.0
    trade["net_ret"] = trade["gross_ret"] - cost_col

    n_trials = (registry.count_trials() + 1) if registry is not None else 1
    dsr = deflated_sharpe_ratio(trade["net_ret"].to_numpy(), n_trials=n_trials, periods_per_year=8.0)
    tail_report = compute_tail_risk_report(trade, return_col="net_ret")

    if registry is not None:
        registry.log_spec(
            stage="stage_4",
            strategy="B_volatility_spread",
            model_version="vol_ols_wf",
            variant="masked",
            section="all",
            include_reddit="gap_red_mkt" in avail_feats,
            target="straddle_pnl",
            period_start=str(trade["event_date"].min()),
            period_end=str(trade["event_date"].max()),
            cost_mult=1.0,
            controls=avail_feats,
            params={"benchmark": benchmark_symbol, "target_vol_col": target_vol_col},
            n_events=len(trade),
            gross_sharpe=float(deflated_sharpe_ratio(trade["gross_ret"].to_numpy(), n_trials=1, periods_per_year=8.0)["sr_annualized"]),
            net_sharpe=float(dsr["sr_annualized"]),
            dsr_z=float(dsr["dsr_z"]),
            dsr_prob=float(dsr["dsr_prob"]),
            net_mean_ret=float(trade["net_ret"].mean()),
            notes=f"max_loss={tail_report['max_loss']:.4f}, cvar5={tail_report['cvar_5pct']:.4f}",
        )

    return {
        "status": "ok",
        "strategy": "B_volatility_spread",
        "n_events": int(len(trade)),
        "mode": mode,
        "target_vol_col": target_vol_col,
        "oos_vol_r2": float(oos_r2_level),
        "oos_log_vol_r2": float(oos_r2_fit) if log_target else float(oos_r2_level),
        "oos_vol_corr": oos_corr,
        "net_mean_ret": float(trade["net_ret"].mean()),
        "net_sharpe_ann": float(dsr["sr_annualized"]),
        "dsr_z": float(dsr["dsr_z"]),
        "tail_risk_report": tail_report,
        "trades_df": trade,
    }
