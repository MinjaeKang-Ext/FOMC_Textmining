"""전략 E — 사전 기대(시장·여론) × 연준 발표 반응(증폭·중립·반전) 방향성 전략 모듈.

핵심 이론 및 구조:
1. 발표 전(ex-ante, info_cutoff_ts < event_release_ts):
   - 1층 시장 기대(`exp_rate_mkt`: ZQ 금리선물 예상 변화)와
     2층 여론 기대(`exp_stance_red`: Reddit 발표 전 매파/비둘기 스탠스)를
     반드시 **과거 확장창(Purged Expanding Window)**에서만 표준화해 사전 기대 `z_prior` 산출.
2. 발표 당일 장 마감(t=0, 익일 매매 기준 룩어헤드 0):
   - 익명화 문서(`masked`)의 실제 연준 기조 `z_real`이 사전 기대 `z_prior` 대비
     - `Amplify (증폭)`: 같은 방향이면서 더 강하게 발표 (`sign == sign`, `|z_real| > |z_prior|`, `|diff| >= eps`)
     - `Reverse (반전)`: 사전 기대와 반대 방향으로 뒤집힘 (`z_prior * z_real < 0`, `|diff| >= eps`)
     - `Neutral (중립)` / `Moderate (완화)`: 예상 범위 내이거나 약화된 경우 → 관망(0)
   - 경제학적 방향 규칙(파라미터 피팅 0개):
     매파 충격(`z_real - z_prior > 0`) → 다음 날 하락 베팅(-1),
     비둘기 충격(`z_real - z_prior < 0`) → 다음 날 상승 베팅(+1).
3. 4대 발전 아이디어 체계적 비교(Ablation):
   - E0: 기본 규칙 (시장 50% + 여론 50%, 이진 ±1, QQQ 직접 매매) + 시장 단독 / 원문(`raw`) 대조군
   - E1: 여론 신뢰도 자동 가중 (`w_red = 0.5 * n_fomc / (n_fomc + n_half)`, 초기 게시글 부족 노이즈 보정)
   - E2: 충격 강도 비례 연속 사이징 (`clip(|z_real - z_prior| / scale, 0, 1)`, 단일 임계치 의존 제거)
   - E3: 시장·여론 합의 필터(Consensus) + 당일 주가(`ret_0`) 미소화(Underreaction) vs 확인(Confirmation) 비교
   - E4: 실행 수단 비교 (`QQQ` 직접 매매 ~2.25 bp vs 고베타·저베타 달러·사이즈 중립 롱숏 ~13.6 bp)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.eval.purged_cv import WalkForwardSplit
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import block_bootstrap_mean_sharpe, deflated_sharpe_ratio
from src.strat.strategy_c import neutralize_long_short_weights


def classify_expectation_regime(
    z_prior: float,
    z_real: float,
    *,
    eps_diff: float = 0.50,
) -> str:
    """사전 기대 `z_prior` 대비 실현 연준 기조 `z_real`의 반응 국면을 4가지로 분류합니다."""
    if not (np.isfinite(z_prior) and np.isfinite(z_real)):
        return "NA"
    if abs(z_real - z_prior) < float(eps_diff):
        return "Neutral"
    if z_prior * z_real < 0.0:
        return "Reverse"
    if abs(z_real) > abs(z_prior):
        return "Amplify"
    return "Moderate"


def compute_confidence_weighted_prior(
    z_mkt: float,
    z_red: float,
    n_posts_fomc: float,
    *,
    max_red_weight: float = 0.50,
    n_half: float = 40.0,
) -> tuple[float, float]:
    """발표 전 FOMC 관련 Reddit 게시글 수에 따라 여론 가중치를 자동 조절합니다(Empirical Bayes 수축).

    - 게시글이 적을수록(초기 연도 등) 금리선물(`z_mkt`) 비중이 자동으로 커지고,
      게시글이 충분할수록 `max_red_weight`(최대 0.5)에 점근합니다.
    Returns:
        (z_prior, w_red_used)
    """
    mkt_ok = np.isfinite(z_mkt)
    red_ok = np.isfinite(z_red)
    if not mkt_ok and not red_ok:
        return np.nan, 0.0
    if not red_ok:
        return float(z_mkt), 0.0
    if not mkt_ok:
        return float(z_red), 1.0

    n_val = float(n_posts_fomc) if (np.isfinite(n_posts_fomc) and n_posts_fomc > 0) else 0.0
    w_red = float(max_red_weight * (n_val / (n_val + float(n_half)))) if n_half > 0 else float(max_red_weight)
    w_mkt = 1.0 - w_red
    return float(w_mkt * z_mkt + w_red * z_red), w_red


def _summarize_e_series(
    perf_df: pd.DataFrame,
    *,
    name: str,
    periods_per_year: float = 8.0,
    n_trials: int = 1,
) -> dict[str, Any]:
    if perf_df.empty:
        return {"status": "no_oos_trades", "variant_name": name, "n_eval_events": 0, "n_trades": 0}

    df = perf_df.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    all_net = df["net_ret"].to_numpy(dtype=np.float64)
    all_gross = df["gross_ret"].to_numpy(dtype=np.float64)
    pos_arr = df["position"].to_numpy(dtype=np.float64)
    act_mask = np.abs(pos_arr) > 1e-10
    act_net = all_net[act_mask]
    n_all = len(all_net)
    n_act = int(act_mask.sum())

    sd_all = float(np.std(all_net, ddof=1)) if n_all > 1 else np.nan
    t_all = float(np.mean(all_net) / (sd_all / np.sqrt(n_all))) if (np.isfinite(sd_all) and sd_all > 1e-12) else 0.0
    sd_act = float(np.std(act_net, ddof=1)) if n_act > 1 else np.nan
    t_act = float(np.mean(act_net) / (sd_act / np.sqrt(n_act))) if (n_act > 1 and np.isfinite(sd_act) and sd_act > 1e-12) else 0.0

    gross_dsr = deflated_sharpe_ratio(all_gross, n_trials=n_trials, periods_per_year=periods_per_year)
    net_dsr = deflated_sharpe_ratio(all_net, n_trials=n_trials, periods_per_year=periods_per_year)
    boot = block_bootstrap_mean_sharpe(df, return_col="net_ret", cluster_col="cluster_id", periods_per_year=periods_per_year)

    # 누적 수익률 기반 MDD (단리/복리 근사)
    equity = np.cumprod(1.0 + all_net)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    mdd = float(np.min(equity / peak - 1.0)) if len(equity) > 0 else 0.0

    # 구간 분리 성과 (초기 ~2019 vs 최근 2020~)
    early_df = df[df["year"] <= 2019]
    late_df = df[df["year"] >= 2020]
    early_act = early_df[early_df["position"].abs() > 1e-10]["net_ret"]
    late_act = late_df[late_df["position"].abs() > 1e-10]["net_ret"]

    yearly = (
        df[act_mask]
        .groupby("year", as_index=False)
        .agg(
            n_trades=("event_id", "count"),
            net_mean_bps=("net_ret", lambda s: float(s.mean() * 1e4)),
            net_sum_bps=("net_ret", lambda s: float(s.sum() * 1e4)),
            hit_rate=("net_ret", lambda s: float((s > 0).mean())),
        )
        .to_dict("records")
        if n_act > 0
        else []
    )

    return {
        "status": "ok",
        "variant_name": name,
        "n_eval_events": int(n_all),
        "n_trades": int(n_act),
        "active_fraction": float(n_act / n_all) if n_all > 0 else 0.0,
        "long_fraction_of_trades": float((pos_arr[act_mask] > 0).mean()) if n_act > 0 else np.nan,
        "avg_abs_position": float(np.mean(np.abs(pos_arr[act_mask]))) if n_act > 0 else 0.0,
        "gross_mean_all_bps": float(np.mean(all_gross) * 1e4),
        "net_mean_all_bps": float(np.mean(all_net) * 1e4),
        "net_mean_per_trade_bps": float(np.mean(act_net) * 1e4) if n_act > 0 else 0.0,
        "gross_sharpe_ann": float(gross_dsr["sr_annualized"]),
        "net_sharpe_ann": float(net_dsr["sr_annualized"]),
        "t_stat_all": t_all,
        "t_stat_trades": t_act,
        "hit_rate_trades": float((act_net > 0).mean()) if n_act > 0 else np.nan,
        "max_drawdown": mdd,
        "dsr_z": float(net_dsr["dsr_z"]),
        "dsr_prob": float(net_dsr["dsr_prob"]),
        "bootstrap": boot,
        "early_2014_2019_trade_bps": float(early_act.mean() * 1e4) if len(early_act) > 0 else np.nan,
        "early_2014_2019_n_trades": int(len(early_act)),
        "late_2020_2024_trade_bps": float(late_act.mean() * 1e4) if len(late_act) > 0 else np.nan,
        "late_2020_2024_n_trades": int(len(late_act)),
        "yearly_breakdown": yearly,
    }


def run_strategy_e_regime(
    *,
    event_wide_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    splits: Sequence[WalkForwardSplit],
    panel_df: pd.DataFrame | None = None,
    reddit_posts_df: pd.DataFrame | None = None,
    target_col: str = "ret_fwd_1",
    index_symbol: str = "QQQ",
    event_types: tuple[str, ...] = ("STMT", "PRESSER"),
    eps_diff: float = 0.50,
    continuous_scale: float = 1.50,
    confidence_n_half: float = 40.0,
    index_roundtrip_cost: float = 0.000225,  # QQQ 1.5bp * 1.5x = 2.25bp
    beta_quantile: float = 0.20,
    beta_cost_mult: float = 1.5,
    model_version: str = "ollama_qwen2.5-7b-instruct_845dbda0",
    variant: str = "masked",
    registry: SpecRegistry | None = None,
    periods_per_year: float = 8.0,
) -> dict[str, Any]:
    """전략 E (사전 기대 × 증폭/중립/반전) 기본형 + 4대 발전 아이디어 비교 실행기 (엄격히 과거창 전용)."""
    if event_wide_df.empty or benchmark_summary_df.empty or not splits:
        return {"status": "insufficient_data"}

    bs = benchmark_summary_df[benchmark_summary_df["symbol"] == index_symbol].copy()
    if bs.empty:
        bs = benchmark_summary_df[benchmark_summary_df["symbol"] == "NDX"].copy()
    if bs.empty or target_col not in bs.columns:
        return {"status": "missing_benchmark_columns"}

    bs = bs.rename(columns={"event_id": "legacy_event_id"})
    bs["legacy_event_id"] = bs["legacy_event_id"].astype(str)

    ew = event_wide_df[event_wide_df["event_type"].isin(event_types)].copy()
    ew["legacy_event_id"] = ew["legacy_event_id"].astype(str)
    ew = ew.merge(
        bs[["legacy_event_id", "ret_0", target_col]].drop_duplicates("legacy_event_id").rename(
            columns={"ret_0": "idx_ret_0", target_col: "idx_target_ret"}
        ),
        on="legacy_event_id",
        how="inner",
    )
    if ew.empty:
        return {"status": "no_matched_events"}

    # Reddit FOMC 관련 사전 게시글 수 보강 (event_wide에 없거나 0이면 reddit_posts_df에서 직접 집계)
    if ("n_posts_fomc" not in ew.columns or (ew["n_posts_fomc"].fillna(0) == 0).all()) and reddit_posts_df is not None and not reddit_posts_df.empty:
        rpre = reddit_posts_df.copy()
        if "session_phase" in rpre.columns:
            rpre = rpre[rpre["session_phase"] == "pre_event"]
        if "is_fomc_related" in rpre.columns:
            rpre = rpre[rpre["is_fomc_related"].astype(bool)]
        cnt_map = rpre.groupby("event_id")["post_id"].nunique().to_dict()
        ew["n_posts_fomc"] = ew["legacy_event_id"].map(cnt_map).fillna(0).astype(float)
    elif "n_posts_fomc" not in ew.columns:
        ew["n_posts_fomc"] = 0.0

    # 종목 패널(개선안 4: 고베타/저베타 롱숏 실행 비교용) 사전 인덱싱
    panel_by_ev: dict[str, pd.DataFrame] = {}
    if panel_df is not None and not panel_df.empty and target_col in panel_df.columns:
        for eid, grp in panel_df.groupby("event_id", sort=False):
            panel_by_ev[str(eid)] = grp

    def _beta_ls_trade(grp: pd.DataFrame | None, pos_signed: float) -> tuple[float, float] | None:
        if grp is None or not np.isfinite(pos_signed) or abs(pos_signed) <= 1e-10:
            return None
        sub = grp.dropna(subset=["beta_uncond", target_col]).copy()
        if len(sub) < 12:
            return None
        sig = np.sign(pos_signed) * pd.to_numeric(sub["beta_uncond"], errors="coerce").to_numpy(dtype=np.float64)
        exp = (
            sub[["size_log_dvol"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if "size_log_dvol" in sub.columns
            else None
        )
        w = neutralize_long_short_weights(sig, exposures=exp, quantile=beta_quantile, project_selected_only=True)
        if float(np.sum(np.abs(w))) <= 1e-12:
            return None
        scale = abs(float(pos_signed))
        y = pd.to_numeric(sub[target_col], errors="coerce").to_numpy(dtype=np.float64)
        spreads = (
            pd.to_numeric(sub["median_spread_proxy"], errors="coerce").fillna(0.0004).to_numpy(dtype=np.float64)
            if "median_spread_proxy" in sub.columns
            else np.full(len(sub), 0.0004, dtype=np.float64)
        )
        gross = float(np.dot(w, y)) * scale
        cost = float(np.sum(np.abs(w) * spreads)) * float(beta_cost_mult) * scale
        return gross, cost

    buckets: dict[str, list[dict[str, Any]]] = {
        "benchmark_always_long_qqq": [],
        "E0_base_equal_50_50": [],
        "E0_market_only": [],
        "E1_conf_weighted_prior": [],
        "E2_continuous_sizing": [],
        "E3a_consensus_weighted": [],
        "E3a_consensus_strict": [],
        "E3b_ret0_underreaction": [],
        "E3c_ret0_confirmation": [],
        "E4_beta_ls_base": [],
        "E4_beta_ls_continuous": [],
        "E_comb_E1_E2": [],
        "E_comb_E1_E2_E3b_under": [],
        "E_comb_E1_E2_E3a_cons": [],
        "E_final_E2_E3c_confirm": [],
    }
    regime_counts: dict[str, int] = {}

    def _add_qqq(key: str, eid: str, edate: str, cid: int, pos: float, y_idx: float, reg: str) -> None:
        gross = float(pos * y_idx)
        cost = float(index_roundtrip_cost * abs(pos))
        buckets[key].append(
            {
                "event_id": eid,
                "event_date": edate,
                "year": int(edate[:4]),
                "cluster_id": cid,
                "regime": reg,
                "position": float(pos),
                "gross_ret": gross,
                "net_ret": gross - cost,
            }
        )

    def _add_beta(key: str, eid: str, edate: str, cid: int, pos: float, grp: pd.DataFrame | None, reg: str) -> None:
        if abs(pos) <= 1e-10:
            buckets[key].append(
                {
                    "event_id": eid,
                    "event_date": edate,
                    "year": int(edate[:4]),
                    "cluster_id": cid,
                    "regime": reg,
                    "position": 0.0,
                    "gross_ret": 0.0,
                    "net_ret": 0.0,
                }
            )
            return
        res_b = _beta_ls_trade(grp, pos)
        if res_b is None:
            return
        gross, cost = res_b
        buckets[key].append(
            {
                "event_id": eid,
                "event_date": edate,
                "year": int(edate[:4]),
                "cluster_id": cid,
                "regime": reg,
                "position": float(pos),
                "gross_ret": gross,
                "net_ret": gross - cost,
            }
        )

    for sp in splits:
        tr = ew[ew["event_id"].isin(sp.train_event_ids)]
        te = ew[ew["event_id"].isin(sp.test_event_ids)]
        if len(tr) < 20 or te.empty:
            continue

        # 과거 학습창에서만 평균·표준편차 계산 (룩어헤드 0)
        stats: dict[str, tuple[float, float]] = {}
        for col in ("exp_rate_mkt", "exp_stance_red", "hawk_real"):
            s = pd.to_numeric(tr[col], errors="coerce").dropna()
            mu = float(s.mean()) if len(s) >= 5 else 0.0
            sd = float(s.std(ddof=1)) if len(s) >= 5 else 1.0
            stats[col] = (mu, sd if (np.isfinite(sd) and sd > 1e-12) else 1.0)

        for r in te.itertuples(index=False):
            eid = str(r.event_id)
            edate = str(r.event_date)
            cid = int(sp.fold_id)
            y_idx = float(r.idx_target_ret)
            r0 = float(r.idx_ret_0) if np.isfinite(r.idx_ret_0) else np.nan
            if not np.isfinite(y_idx):
                continue

            raw_mkt = float(r.exp_rate_mkt) if np.isfinite(r.exp_rate_mkt) else np.nan
            raw_red = float(r.exp_stance_red) if np.isfinite(r.exp_stance_red) else np.nan
            raw_hawk = float(r.hawk_real) if np.isfinite(r.hawk_real) else np.nan
            n_fomc = float(r.n_posts_fomc) if np.isfinite(r.n_posts_fomc) else 0.0
            if not np.isfinite(raw_hawk):
                continue

            zm = (raw_mkt - stats["exp_rate_mkt"][0]) / stats["exp_rate_mkt"][1] if np.isfinite(raw_mkt) else np.nan
            zr = (raw_red - stats["exp_stance_red"][0]) / stats["exp_stance_red"][1] if np.isfinite(raw_red) else np.nan
            zh = (raw_hawk - stats["hawk_real"][0]) / stats["hawk_real"][1]

            # 0) 벤치마크: Always-Long QQQ
            _add_qqq("benchmark_always_long_qqq", eid, edate, cid, 1.0, y_idx, "AlwaysLong")

            # 사전 기대 3종
            zp_eq = 0.5 * (zm if np.isfinite(zm) else 0.0) + 0.5 * (zr if np.isfinite(zr) else 0.0)
            zp_mkt = zm if np.isfinite(zm) else 0.0
            zp_conf, _ = compute_confidence_weighted_prior(zm, zr, n_fomc, max_red_weight=0.50, n_half=confidence_n_half)

            # E0 기본 (50:50 이진) & E0 시장 단독
            reg_eq = classify_expectation_regime(zp_eq, zh, eps_diff=eps_diff)
            regime_counts[reg_eq] = regime_counts.get(reg_eq, 0) + 1
            diff_eq = zh - zp_eq
            dir_eq = (-1.0 if diff_eq > 0.0 else 1.0) if reg_eq in ("Amplify", "Reverse") else 0.0
            _add_qqq("E0_base_equal_50_50", eid, edate, cid, dir_eq, y_idx, reg_eq)

            reg_mkt = classify_expectation_regime(zp_mkt, zh, eps_diff=eps_diff)
            diff_mkt = zh - zp_mkt
            dir_mkt = (-1.0 if diff_mkt > 0.0 else 1.0) if reg_mkt in ("Amplify", "Reverse") else 0.0
            _add_qqq("E0_market_only", eid, edate, cid, dir_mkt, y_idx, reg_mkt)

            # E1: 여론 신뢰도 자동 가중 (이진)
            reg_conf = classify_expectation_regime(zp_conf, zh, eps_diff=eps_diff)
            diff_conf = zh - zp_conf
            dir_conf = (-1.0 if diff_conf > 0.0 else 1.0) if reg_conf in ("Amplify", "Reverse") else 0.0
            _add_qqq("E1_conf_weighted_prior", eid, edate, cid, dir_conf, y_idx, reg_conf)

            # E2: 충격 강도 비례 연속 사이징 (임계치 0 — Amplify/Reverse에서 |diff|/scale 연속 조절)
            reg_eq_zero = classify_expectation_regime(zp_eq, zh, eps_diff=0.0)
            if reg_eq_zero in ("Amplify", "Reverse"):
                pos_e2 = (-1.0 if diff_eq > 0.0 else 1.0) * float(np.clip(abs(diff_eq) / continuous_scale, 0.0, 1.0))
            else:
                pos_e2 = 0.0
            _add_qqq("E2_continuous_sizing", eid, edate, cid, pos_e2, y_idx, reg_eq_zero)

            # E3a: 시장·여론 합의(Consensus) 필터
            has_both = np.isfinite(zm) and np.isfinite(zr)
            consensus = bool(has_both and (zm * zr > 0.0))
            pos_cons_w = dir_eq * (1.0 if consensus else 0.25)
            pos_cons_s = dir_eq if consensus else 0.0
            _add_qqq("E3a_consensus_weighted", eid, edate, cid, pos_cons_w, y_idx, reg_eq)
            _add_qqq("E3a_consensus_strict", eid, edate, cid, pos_cons_s, y_idx, reg_eq)

            # E3b / E3c: 당일 주가(ret_0) 미소화(Underreaction) vs 확인(Confirmation)
            if dir_eq != 0.0 and np.isfinite(r0):
                # 미소화: 방향 신호와 당일 주가가 반대(또는 미반영) -> 다음 날 잔여 이동 기대
                pos_under = dir_eq if (dir_eq * r0 <= 0.0) else 0.0
                pos_confirm = dir_eq if (dir_eq * r0 > 0.0) else 0.0
            else:
                pos_under = 0.0
                pos_confirm = 0.0
            _add_qqq("E3b_ret0_underreaction", eid, edate, cid, pos_under, y_idx, reg_eq)
            _add_qqq("E3c_ret0_confirmation", eid, edate, cid, pos_confirm, y_idx, reg_eq)

            # E4: 실행 수단 비교 (고베타/저베타 달러·사이즈 중립 롱숏)
            grp = panel_by_ev.get(eid)
            _add_beta("E4_beta_ls_base", eid, edate, cid, dir_eq, grp, reg_eq)
            _add_beta("E4_beta_ls_continuous", eid, edate, cid, pos_e2, grp, reg_eq_zero)

            # 결합 조합: E1(신뢰도 가중) + E2(연속 사이징) (+ E3a / E3b)
            reg_conf_zero = classify_expectation_regime(zp_conf, zh, eps_diff=0.0)
            if reg_conf_zero in ("Amplify", "Reverse"):
                pos_c12 = (-1.0 if diff_conf > 0.0 else 1.0) * float(np.clip(abs(diff_conf) / continuous_scale, 0.0, 1.0))
            else:
                pos_c12 = 0.0
            _add_qqq("E_comb_E1_E2", eid, edate, cid, pos_c12, y_idx, reg_conf_zero)
            pos_c12_under = pos_c12 if (pos_c12 != 0.0 and np.isfinite(r0) and (pos_c12 * r0 <= 0.0)) else 0.0
            _add_qqq("E_comb_E1_E2_E3b_under", eid, edate, cid, pos_c12_under, y_idx, reg_conf_zero)
            pos_c12_cons = pos_c12 * (1.0 if consensus else 0.25)
            _add_qqq("E_comb_E1_E2_E3a_cons", eid, edate, cid, pos_c12_cons, y_idx, reg_conf_zero)

            # 최종 확정 단일 스펙: E2(연속 사이징) + E3c(당일 주가 확인)
            pos_e2_e3c = pos_e2 if (pos_e2 != 0.0 and np.isfinite(r0) and (pos_e2 * r0 > 0.0)) else 0.0
            _add_qqq("E_final_E2_E3c_confirm", eid, edate, cid, pos_e2_e3c, y_idx, reg_eq_zero)

    n_trials_base = (registry.count_trials() + 1) if registry is not None else 1
    results: dict[str, Any] = {}
    for idx_k, (key, rows) in enumerate(buckets.items()):
        n_tr = 1 if key == "benchmark_always_long_qqq" else (n_trials_base + idx_k)
        results[key] = _summarize_e_series(
            pd.DataFrame(rows),
            name=key,
            periods_per_year=periods_per_year,
            n_trials=n_tr,
        )

    if registry is not None:
        for key, res in results.items():
            if key == "benchmark_always_long_qqq" or res.get("status") != "ok":
                continue
            registry.log_spec(
                stage="stage_4_strategy_e",
                strategy=f"E_regime_{key}",
                model_version=model_version,
                variant=variant,
                section="all",
                include_reddit=(key != "E0_market_only"),
                target=target_col,
                period_start=str(ew["event_date"].min()),
                period_end=str(ew["event_date"].max()),
                cost_mult=1.5,
                controls=[],
                params={
                    "eps_diff": eps_diff,
                    "continuous_scale": continuous_scale,
                    "confidence_n_half": confidence_n_half,
                    "index_symbol": index_symbol,
                },
                n_events=int(res["n_eval_events"]),
                gross_sharpe=float(res["gross_sharpe_ann"]),
                net_sharpe=float(res["net_sharpe_ann"]),
                dsr_z=float(res["dsr_z"]),
                dsr_prob=float(res["dsr_prob"]),
                net_mean_ret=float(res["net_mean_all_bps"] / 1e4),
                t_stat=float(res["t_stat_all"]),
                notes=f"trades={res['n_trades']}, act_bps={res['net_mean_per_trade_bps']:.1f}",
            )

    return {
        "status": "ok",
        "strategy": "E_prior_regime_directional",
        "variant": variant,
        "target_col": target_col,
        "index_symbol": index_symbol,
        "eps_diff": float(eps_diff),
        "continuous_scale": float(continuous_scale),
        "confidence_n_half": float(confidence_n_half),
        "regime_counts_base": regime_counts,
        "results": results,
    }


def evaluate_strategy_e_true_oos(
    *,
    events_std_df: pd.DataFrame,
    event_wide_df: pd.DataFrame,
    benchmark_summary_df: pd.DataFrame,
    llm_cutoff_date: str = "2024-07-01",
    target_col: str = "ret_fwd_1",
    index_symbol: str = "QQQ",
    event_types: tuple[str, ...] = ("STMT", "PRESSER"),
    continuous_scale: float = 1.50,
    index_roundtrip_cost: float = 0.000225,
    max_horizon_tdays: int = 5,
    periods_per_year: float = 8.0,
) -> dict[str, Any]:
    """단일 확정 스펙(`E2 연속 사이징 + E3c 당일 주가 확인`)의 True OOS Lockbox 단 1회 평가기.

    엄격한 룩어헤드 0 원칙:
    - 각 True OOS 이벤트 t (`event_date >= llm_cutoff_date`)마다 반드시
      `trading_day_idx(train) < trading_day_idx(t) - (max_horizon_tdays + 1)`을 만족하는
      과거 이벤트 전체에서만 평균·표준편차를 계산해 z-score를 산출.
    - 동일 True OOS 구간에서 `Always-Long QQQ` 및 `Pure ret_0 momentum` 위약 대조군을 병렬 보고.
    """
    bs = benchmark_summary_df[benchmark_summary_df["symbol"] == index_symbol].copy()
    if bs.empty:
        bs = benchmark_summary_df[benchmark_summary_df["symbol"] == "NDX"].copy()
    bs = bs.rename(columns={"event_id": "legacy_event_id"})
    bs["legacy_event_id"] = bs["legacy_event_id"].astype(str)

    ev_meta = events_std_df[["event_id", "trading_day_idx"]].drop_duplicates("event_id").copy()
    ev_meta["event_id"] = ev_meta["event_id"].astype(str)

    ew = event_wide_df[event_wide_df["event_type"].isin(event_types)].copy()
    ew["event_id"] = ew["event_id"].astype(str)
    ew["legacy_event_id"] = ew["legacy_event_id"].astype(str)
    ew = (
        ew.merge(ev_meta, on="event_id", how="left")
        .merge(
            bs[["legacy_event_id", "ret_0", target_col]].drop_duplicates("legacy_event_id").rename(
                columns={"ret_0": "idx_ret_0", target_col: "idx_target_ret"}
            ),
            on="legacy_event_id",
            how="inner",
        )
        .sort_values(["event_date", "event_id"])
        .reset_index(drop=True)
    )

    oos_mask = ew["event_date"].astype(str) >= str(llm_cutoff_date)
    oos_indices = np.where(oos_mask.to_numpy())[0]
    if len(oos_indices) == 0:
        return {"status": "no_oos_events", "llm_cutoff_date": llm_cutoff_date}

    purge_margin = int(max_horizon_tdays) + (int(max_horizon_tdays) + 1)
    rows_strat: list[dict[str, Any]] = []
    rows_e2_only: list[dict[str, Any]] = []
    rows_bh: list[dict[str, Any]] = []
    rows_placebo_mom: list[dict[str, Any]] = []

    t_arr = pd.to_numeric(ew["trading_day_idx"], errors="coerce").to_numpy(dtype=np.float64)

    for idx in oos_indices:
        row = ew.iloc[idx]
        t_cur = t_arr[idx]
        if np.isfinite(t_cur):
            tr_mask = (np.arange(len(ew)) < idx) & (t_arr < (t_cur - purge_margin))
        else:
            tr_mask = np.arange(len(ew)) < idx
        tr = ew.loc[tr_mask]
        if len(tr) < 20:
            continue

        y_idx = float(row["idx_target_ret"])
        r0 = float(row["idx_ret_0"]) if np.isfinite(row["idx_ret_0"]) else np.nan
        raw_hawk = float(row["hawk_real"]) if np.isfinite(row["hawk_real"]) else np.nan
        if not (np.isfinite(y_idx) and np.isfinite(raw_hawk)):
            continue

        st: dict[str, tuple[float, float]] = {}
        for col in ("exp_rate_mkt", "exp_stance_red", "hawk_real"):
            s = pd.to_numeric(tr[col], errors="coerce").dropna()
            mu = float(s.mean()) if len(s) >= 5 else 0.0
            sd = float(s.std(ddof=1)) if len(s) >= 5 else 1.0
            st[col] = (mu, sd if (np.isfinite(sd) and sd > 1e-12) else 1.0)

        raw_mkt = float(row["exp_rate_mkt"]) if np.isfinite(row["exp_rate_mkt"]) else np.nan
        raw_red = float(row["exp_stance_red"]) if np.isfinite(row["exp_stance_red"]) else np.nan
        zm = (raw_mkt - st["exp_rate_mkt"][0]) / st["exp_rate_mkt"][1] if np.isfinite(raw_mkt) else 0.0
        zr = (raw_red - st["exp_stance_red"][0]) / st["exp_stance_red"][1] if np.isfinite(raw_red) else 0.0
        zh = (raw_hawk - st["hawk_real"][0]) / st["hawk_real"][1]
        zp = 0.5 * zm + 0.5 * zr
        diff = zh - zp

        reg = classify_expectation_regime(zp, zh, eps_diff=0.0)
        if reg in ("Amplify", "Reverse"):
            pos_e2 = (-1.0 if diff > 0.0 else 1.0) * float(np.clip(abs(diff) / continuous_scale, 0.0, 1.0))
        else:
            pos_e2 = 0.0

        pos_final = pos_e2 if (pos_e2 != 0.0 and np.isfinite(r0) and (pos_e2 * r0 > 0.0)) else 0.0
        pos_mom = float(np.sign(r0)) if (np.isfinite(r0) and abs(r0) > 1e-12) else 0.0

        eid = str(row["event_id"])
        edate = str(row["event_date"])
        yr = int(edate[:4])

        def _rec(pos_v: float, reg_lbl: str) -> dict[str, Any]:
            g = float(pos_v * y_idx)
            c = float(index_roundtrip_cost * abs(pos_v))
            return {
                "event_id": eid,
                "event_date": edate,
                "year": yr,
                "cluster_id": int(idx),
                "regime": reg_lbl,
                "z_prior": float(zp),
                "z_real": float(zh),
                "idx_ret_0_bps": float(r0 * 1e4) if np.isfinite(r0) else np.nan,
                "idx_fwd_bps": float(y_idx * 1e4),
                "position": float(pos_v),
                "gross_ret": g,
                "net_ret": g - c,
            }

        rows_strat.append(_rec(pos_final, reg))
        rows_e2_only.append(_rec(pos_e2, reg))
        rows_bh.append(_rec(1.0, "AlwaysLong"))
        rows_placebo_mom.append(_rec(pos_mom, "PlaceboRet0Mom"))

    strat_df = pd.DataFrame(rows_strat)
    return {
        "status": "ok",
        "lockbox_spec": "E_final_E2_continuous_plus_E3c_ret0_confirmation",
        "llm_cutoff_date": llm_cutoff_date,
        "target_col": target_col,
        "index_symbol": index_symbol,
        "continuous_scale": float(continuous_scale),
        "index_roundtrip_cost_bps": float(index_roundtrip_cost * 1e4),
        "n_oos_decision_days": int(len(strat_df)),
        "oos_period": [str(strat_df["event_date"].min()), str(strat_df["event_date"].max())] if not strat_df.empty else [],
        "final_spec_E2_E3c": _summarize_e_series(strat_df, name="True_OOS_E2_E3c", periods_per_year=periods_per_year, n_trials=1),
        "reference_E2_only": _summarize_e_series(pd.DataFrame(rows_e2_only), name="True_OOS_E2_only", periods_per_year=periods_per_year, n_trials=1),
        "benchmark_always_long_qqq": _summarize_e_series(pd.DataFrame(rows_bh), name="True_OOS_AlwaysLong_QQQ", periods_per_year=periods_per_year, n_trials=1),
        "placebo_pure_ret0_momentum": _summarize_e_series(pd.DataFrame(rows_placebo_mom), name="True_OOS_Placebo_Ret0_Mom", periods_per_year=periods_per_year, n_trials=1),
        "event_by_event_log": rows_strat,
    }
