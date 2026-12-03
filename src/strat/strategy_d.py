"""전략 D — 의사록 잔차 이견도 (전략 B 변동성 예측의 핵심 피처 공급원).

연구 설계서 p.10 구현:
- 신호: 의사록 이견도(`disagree_l3` 또는 `qshare_l4`)에서 3주 전 동일 `linked_meeting_id`의
  성명·기자회견(`STMT`/`PRESSER`) 지표로 설명되는 부분을 확장창 학습 회귀로 차감한 잔차
- 보조 통제: `attn_red`(Reddit 주목도)를 통제해 "의사록이 주목받은 정도"와 "의사록 내용 자체"를 분리
- 타깃: 공개 후 n일 Parkinson 변동성(`parkinson_5`) 예측력(증분 R²) 검증
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.eval.statistics import incremental_r2_ols


def compute_minutes_residual_disagreement(
    *,
    events_std_df: pd.DataFrame,
    event_wide_df: pd.DataFrame,
    disagree_col: str = "disagree_l3",
    min_train_obs: int = 12,
) -> pd.DataFrame:
    """각 의사록(MINUTES) 이벤트에 대해 3주 전 성명/기자회견 설명분을 차감한 잔차 이견도를 산출합니다.

    반드시 해당 의사록 공개일 이전 과거 의사록 쌍으로만 OLS를 추정(확장창, 룩어헤드 방지).
    """
    ev = events_std_df[["event_id", "event_type", "event_date", "linked_meeting_id"]].copy()
    merged = event_wide_df.merge(
        ev[["event_id", "linked_meeting_id"]],
        on="event_id",
        how="left",
    )

    decisions = merged[merged["event_type"].isin(["STMT", "PRESSER"])].copy()
    minutes = merged[merged["event_type"] == "MINUTES"].sort_values("event_date").reset_index(drop=True).copy()
    if minutes.empty:
        return pd.DataFrame()

    # 3주 전 회의(linked_meeting_id)의 성명/기자회견 지표 매핑
    dec_cols = ["linked_meeting_id", "hawk_real", "agent_disp", "kuttner_surp", "unc_mkt"]
    dec_sub = decisions[[c for c in dec_cols if c in decisions.columns]].drop_duplicates("linked_meeting_id")
    dec_sub = dec_sub.rename(
        columns={
            "hawk_real": "prior_dec_hawk",
            "agent_disp": "prior_dec_disp",
            "kuttner_surp": "prior_dec_kuttner",
            "unc_mkt": "prior_dec_unc_mkt",
        }
    )
    minutes = minutes.merge(dec_sub, on="linked_meeting_id", how="left")

    y_all = pd.to_numeric(minutes[disagree_col], errors="coerce").to_numpy(dtype=np.float64)
    x_cols = [c for c in ("prior_dec_hawk", "prior_dec_disp") if c in minutes.columns]
    X_all = minutes[x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    resid = np.full(len(minutes), np.nan, dtype=np.float64)
    for i in range(len(minutes)):
        if i < min_train_obs or not np.isfinite(y_all[i]) or not np.all(np.isfinite(X_all[i])):
            continue
        Xh = X_all[:i]
        yh = y_all[:i]
        valid = np.isfinite(yh) & np.all(np.isfinite(Xh), axis=1)
        if int(valid.sum()) < min_train_obs:
            continue
        X_des = np.column_stack([np.ones(int(valid.sum())), Xh[valid]])
        coef, *_ = np.linalg.lstsq(X_des, yh[valid], rcond=None)
        pred_i = float(np.concatenate([[1.0], X_all[i]]) @ coef)
        resid[i] = float(y_all[i] - pred_i)

    minutes["minutes_resid_disagree"] = resid
    return minutes


def run_strategy_d(
    *,
    events_std_df: pd.DataFrame,
    event_wide_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    benchmark_symbol: str = "NDX",
    target_vol_col: str = "parkinson_5",
    pre_vol_col: str = "pre_parkinson_5d",
    disagree_col: str = "disagree_l3",
) -> dict[str, Any]:
    """전략 D 검증: 의사록 잔차 이견도가 사전 변동성(+ attn_red) 통제 후 사후 Parkinson 변동성을 예측하는가."""
    min_df = compute_minutes_residual_disagreement(
        events_std_df=events_std_df,
        event_wide_df=event_wide_df,
        disagree_col=disagree_col,
    )
    if min_df.empty:
        return {"status": "no_minutes_events"}

    bench = benchmark_summary_df[benchmark_summary_df["symbol"] == benchmark_symbol].copy()
    bench = bench.rename(columns={"event_id": "legacy_event_id"})
    need_cols = [c for c in ("legacy_event_id", target_vol_col, pre_vol_col, "parkinson_0") if c in bench.columns]
    df = min_df.merge(bench[need_cols], on="legacy_event_id", how="inner")

    if target_vol_col not in df.columns or pre_vol_col not in df.columns:
        return {"status": "missing_volatility_columns", "features_df": df}

    base_cols = [pre_vol_col]
    has_attn = "attn_red" in df.columns and df["attn_red"].notna().sum() >= 15
    if has_attn:
        base_cols.append("attn_red")

    reg = incremental_r2_ols(
        df,
        target_col=target_vol_col,
        base_cols=base_cols,
        add_cols=["minutes_resid_disagree"],
    )

    return {
        "status": "ok",
        "strategy": "D_minutes_residual_disagreement",
        "benchmark": benchmark_symbol,
        "target_col": target_vol_col,
        "controlled_for_attn_red": has_attn,
        "regression": reg,
        "features_df": df[
            ["event_id", "legacy_event_id", "event_date", disagree_col, "qshare_l4", "minutes_resid_disagree"]
        ].copy(),
    }
