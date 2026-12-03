"""사전기대 3중 측정 구조(시장·소셜·정책문서) 및 순차 직교화 모듈.

연구 설계서 p.2~3, p.7~8, p.11 구현:
1. 1층 (시장): FedWatch 확률분포(`exp_rate_mkt`, `unc_mkt`), Kuttner(2001) + Gürkaynak(2005) level/slope
2. 2층 (소셜): Reddit 사전기조(`exp_stance_red`, `attn_red`, `disp_red`) — 오직 `pre_event`만 사용
3. 3층 (정책문서): 문서조건부 사전기대(`exp_hawk_txt`, `exp_unc_txt`) — 이벤트 당일 문서 출입 금지
4. 순차 직교화 (반드시 walk-forward 학습 구간에서만 회귀 계수 및 z-score 파라미터 추정):
     S^mkt_t = Delta i^u_t
     S^txt_t = hawk^real_t - hat_hawk(exp_hawk_txt_t, S^mkt_t)
     S^red_t = exp_stance_red_t - hat_stance(S^mkt_t, S^txt_t)
     Gap_t   = | z_train(exp_stance_red_t) - z_train(exp_rate_mkt_t) |
5. 1층 방어 안전장치: 모든 사전기대 행은 `info_cutoff_ts < event_release_ts`를 만족해야 함.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.label.baselines import CHANNELS, score_apel_grimaldi


class LookAheadBiasError(RuntimeError):
    """사전기대 피처의 info_cutoff_ts가 이벤트 공개 시점(event_release_ts)을 침범할 때 발생."""


def assert_info_cutoff(
    df: pd.DataFrame,
    *,
    cutoff_col: str = "info_cutoff_ts",
    event_ts_col: str = "event_release_ts",
    allow_null_cutoff: bool = True,
) -> None:
    """1층 방어 단정 조건: 모든 유효 행에서 `info_cutoff_ts < event_release_ts`를 검증합니다."""
    if df.empty:
        return
    if cutoff_col not in df.columns or event_ts_col not in df.columns:
        raise KeyError(f"필수 타임스탬프 컬럼이 없습니다: {cutoff_col}, {event_ts_col}")

    cut = pd.to_datetime(df[cutoff_col], utc=True, errors="coerce")
    ev = pd.to_datetime(df[event_ts_col], utc=True, errors="coerce")

    if not allow_null_cutoff and cut.isna().any():
        bad_ids = df.loc[cut.isna(), "event_id"].astype(str).tolist()[:5]
        raise LookAheadBiasError(f"info_cutoff_ts 결측 발견 (예: {bad_ids})")

    valid = cut.notna() & ev.notna()
    violated = valid & (cut >= ev)
    if violated.any():
        sample = df.loc[violated, ["event_id", cutoff_col, event_ts_col]].head(5).to_dict("records")
        raise LookAheadBiasError(
            f"1층 방어 위반: info_cutoff_ts >= event_release_ts 인 행이 {int(violated.sum())}건 발견되었습니다: {sample}"
        )


def _ols_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """절편 포함 OLS를 학습 구간에서만 추정하고 평가 구간 예측값과 계수를 반환합니다."""
    mask = np.isfinite(y_train) & np.all(np.isfinite(X_train), axis=1)
    n_feat = X_train.shape[1]
    if int(mask.sum()) < max(n_feat + 3, 5):
        return np.full(len(X_eval), np.nan, dtype=np.float64), np.full(n_feat + 1, np.nan)

    Xt = np.column_stack([np.ones(int(mask.sum())), X_train[mask]])
    yt = y_train[mask]
    coef, *_ = np.linalg.lstsq(Xt, yt, rcond=None)

    pred = np.full(len(X_eval), np.nan, dtype=np.float64)
    eval_mask = np.all(np.isfinite(X_eval), axis=1)
    if eval_mask.any():
        Xe = np.column_stack([np.ones(int(eval_mask.sum())), X_eval[eval_mask]])
        pred[eval_mask] = Xe @ coef
    return pred, coef


def build_three_layer_expectations(
    events_std_df: pd.DataFrame,
    text_features_df: pd.DataFrame,
    *,
    fedwatch_summary_df: pd.DataFrame | None = None,
    reddit_posts_df: pd.DataFrame | None = None,
    prior_llm_expectations_df: pd.DataFrame | None = None,
    text_model_version: str = "apel_grimaldi_v1",
    text_variant: str = "masked",
    text_section: str = "all",
    verify_cutoff: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PDF p.7~8 표준 `expectations` 테이블(event_id x layer)과 이벤트 단위 와이드 테이블을 구축합니다.

    Returns:
        (expectations_long_df, event_level_wide_df)
        - expectations_long_df: PK `(event_id, layer ∈ {mkt, red, txt})`,
          `exp_level`, `exp_unc`, `surprise_raw`, `surprise_orth`, `info_cutoff_ts`
        - event_level_wide_df: 3층 피처 + 실제 텍스트 점수가 이벤트 1행으로 결합된 분석용 테이블
    """
    ev = events_std_df.sort_values(["event_release_ts", "event_id"]).reset_index(drop=True).copy()
    ev["event_id"] = ev["event_id"].astype(str)
    ev["legacy_event_id"] = ev["legacy_event_id"].astype(str)

    # 실제 텍스트 매파도 추출 (지정된 model_version / variant / section)
    tf = text_features_df[
        (text_features_df["model_version"].astype(str) == text_model_version)
        & (text_features_df["variant"].astype(str) == text_variant)
        & (text_features_df["section"].astype(str) == text_section)
    ].copy()
    tf_map = tf.set_index("event_id").to_dict("index") if not tf.empty else {}

    # 1층: FedWatch 룩업 (legacy_event_id 또는 event_id 매칭)
    fw_map: dict[str, dict[str, Any]] = {}
    if fedwatch_summary_df is not None and not fedwatch_summary_df.empty:
        for r in fedwatch_summary_df.to_dict("records"):
            fw_map[str(r["event_id"])] = r

    # 2층: Reddit 사전기조 집계 (반드시 session_phase == 'pre_event' 및 created_utc < event_release_ts만 사용)
    red_map: dict[str, dict[str, Any]] = {}
    if reddit_posts_df is not None and not reddit_posts_df.empty:
        rwork = reddit_posts_df.copy()
        if "session_phase" in rwork.columns:
            rwork = rwork[rwork["session_phase"] == "pre_event"]
        for leg_id, grp in rwork.groupby("event_id", sort=False):
            n_tot = int(grp["post_id"].nunique())
            fomc_g = grp[grp["is_fomc_related"].astype(bool)] if "is_fomc_related" in grp.columns else grp
            n_fomc = int(fomc_g["post_id"].nunique())
            attn = float(n_fomc / n_tot) if n_tot > 0 else np.nan

            # 스탠스 컬럼이 존재하면 우선 사용(LLM L1 결과), 없으면 정책문서 동일 체계 베이스라인(Apel-Grimaldi) 자동 채점
            stance_col = next(
                (c for c in ("stance_score", "hawk_l1", "l1_score") if c in fomc_g.columns),
                None,
            )
            if stance_col is not None and not fomc_g.empty:
                st = pd.to_numeric(fomc_g[stance_col], errors="coerce").dropna()
                exp_stance = float(st.mean()) if len(st) > 0 else np.nan
                disp_red = float(st.var(ddof=1)) if len(st) > 1 else (0.0 if len(st) == 1 else np.nan)
            elif not fomc_g.empty and "title" in fomc_g.columns:
                texts = (
                    fomc_g["title"].fillna("").astype(str)
                    + " "
                    + (fomc_g["selftext"].fillna("").astype(str) if "selftext" in fomc_g.columns else "")
                )
                # L1 동일 3-class 매핑: Hawkish(+1), Dovish(-1), Neutral(0)
                l1_map = {1.0: 1.0, 0.0: -1.0, 2.0: 0.0}
                vals = np.array(
                    [l1_map[score_apel_grimaldi(t)["ag_label_l1"]] for t in texts],
                    dtype=np.float64,
                )
                exp_stance = float(np.mean(vals)) if len(vals) > 0 else np.nan
                disp_red = float(np.var(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
            else:
                exp_stance = np.nan
                disp_red = np.nan

            max_utc = pd.to_numeric(grp["created_utc"], errors="coerce").max()
            cutoff_iso = (
                pd.to_datetime(int(max_utc), unit="s", utc=True).isoformat()
                if pd.notna(max_utc)
                else None
            )
            red_map[str(leg_id)] = {
                "exp_stance_red": exp_stance,
                "attn_red": attn,
                "disp_red": disp_red,
                "n_posts_fomc": n_fomc,
                "n_posts_total": n_tot,
                "info_cutoff_ts": cutoff_iso,
            }

    # 3층: 외부 LLM 생성 사전기대(Fernández-Fuertes 2025) 룩업
    prior_llm_map: dict[str, dict[str, Any]] = {}
    if prior_llm_expectations_df is not None and not prior_llm_expectations_df.empty:
        for r in prior_llm_expectations_df.to_dict("records"):
            prior_llm_map[str(r["event_id"])] = r

    long_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []

    # 직전 공개 문서 상태 추적 (3층 문서조건부 기대 폴백용 — 엄격히 ts < current_ts 만 허용)
    # 동일 시각(같은 날 복수 연설 등) 이벤트끼리 당일 정보가 새는 것을 방지하기 위해
    # 현재 타임스탬프 그룹의 값은 다음 타임스탬프로 넘어갈 때만 committed 상태로 반영!
    committed_hawk: float = np.nan
    committed_disp: float = np.nan
    committed_ts: str | None = None

    pending_ts: str | None = None
    pending_hawks: list[float] = []
    pending_disps: list[float] = []

    for row in ev.itertuples(index=False):
        eid = str(row.event_id)
        leg_id = str(row.legacy_event_id)
        rel_ts = str(row.event_release_ts)

        # 새로운(더 늦은) 공개 시각으로 넘어갔을 때만 직전 시각 그룹의 점수를 committed로 승격
        if pending_ts is not None and rel_ts > pending_ts:
            if pending_hawks:
                committed_hawk = float(np.mean(pending_hawks))
                committed_disp = float(np.mean(pending_disps)) if pending_disps else np.nan
                committed_ts = pending_ts
            pending_hawks = []
            pending_disps = []
            pending_ts = None

        tf_row = tf_map.get(eid, {})
        hawk_real = float(tf_row.get("hawk_l2", np.nan)) if tf_row else np.nan
        hawk_l1_real = float(tf_row.get("hawk_l1", np.nan)) if tf_row else np.nan
        agent_disp_real = float(tf_row.get("agent_disp", np.nan)) if tf_row else np.nan

        # --- Layer 1: Market (FedWatch / Kuttner / Gürkaynak) ---
        fw = fw_map.get(eid) or fw_map.get(leg_id) or {}
        exp_rate_mkt = float(fw.get("m1_expected_move_bps", np.nan))
        unc_mkt = float(fw.get("m1_uncertainty_entropy", np.nan))
        kuttner_surp = float(fw.get("kuttner_surprise_bps", np.nan))
        g_level = float(fw.get("gurkaynak_level_bps", np.nan))
        g_slope = float(fw.get("gurkaynak_slope_bps", np.nan))
        mkt_cutoff = fw.get("info_cutoff_ts")

        long_rows.append(
            {
                "event_id": eid,
                "layer": "mkt",
                "exp_level": exp_rate_mkt,
                "exp_unc": unc_mkt,
                "surprise_raw": kuttner_surp,
                "surprise_orth": kuttner_surp,  # 1층은 순차 직교화의 첫 기준층
                "info_cutoff_ts": mkt_cutoff,
                "event_release_ts": rel_ts,
            }
        )

        # --- Layer 2: Social (Reddit pre-event) ---
        red = red_map.get(eid) or red_map.get(leg_id) or {}
        exp_stance_red = float(red.get("exp_stance_red", np.nan))
        disp_red = float(red.get("disp_red", np.nan))
        attn_red = float(red.get("attn_red", np.nan))
        red_cutoff = red.get("info_cutoff_ts")

        long_rows.append(
            {
                "event_id": eid,
                "layer": "red",
                "exp_level": exp_stance_red,
                "exp_unc": disp_red,
                "surprise_raw": exp_stance_red,
                "surprise_orth": np.nan,  # walk-forward 학습 구간 직교화 후 채움
                "info_cutoff_ts": red_cutoff,
                "event_release_ts": rel_ts,
            }
        )

        # --- Layer 3: Document-Conditional Prior (ex-ante only) ---
        p_llm = prior_llm_map.get(eid)
        if p_llm is not None:
            exp_hawk_txt = float(p_llm.get("exp_hawk_txt", np.nan))
            exp_unc_txt = float(p_llm.get("exp_unc_txt", np.nan))
            txt_cutoff = p_llm.get("info_cutoff_ts")
        else:
            exp_hawk_txt = committed_hawk
            exp_unc_txt = committed_disp
            txt_cutoff = committed_ts

        txt_surp_raw = (
            hawk_real - exp_hawk_txt
            if np.isfinite(hawk_real) and np.isfinite(exp_hawk_txt)
            else np.nan
        )

        long_rows.append(
            {
                "event_id": eid,
                "layer": "txt",
                "exp_level": exp_hawk_txt,
                "exp_unc": exp_unc_txt,
                "surprise_raw": txt_surp_raw,
                "surprise_orth": np.nan,  # walk-forward 학습 구간 직교화 후 채움
                "info_cutoff_ts": txt_cutoff,
                "event_release_ts": rel_ts,
            }
        )

        wide_row: dict[str, Any] = {
            "event_id": eid,
            "legacy_event_id": leg_id,
            "event_date": str(row.event_date),
            "effective_trading_date": str(row.effective_trading_date),
            "event_type": str(row.event_type),
            "event_release_ts": rel_ts,
            "exp_rate_mkt": exp_rate_mkt,
            "unc_mkt": unc_mkt,
            "kuttner_surp": kuttner_surp,
            "gurkaynak_level": g_level,
            "gurkaynak_slope": g_slope,
            "mkt_info_cutoff_ts": mkt_cutoff,
            "exp_stance_red": exp_stance_red,
            "attn_red": attn_red,
            "disp_red": disp_red,
            "n_posts_fomc": int(red.get("n_posts_fomc", 0)) if red else 0,
            "red_info_cutoff_ts": red_cutoff,
            "exp_hawk_txt": exp_hawk_txt,
            "exp_unc_txt": exp_unc_txt,
            "txt_info_cutoff_ts": txt_cutoff,
            "hawk_real": hawk_real,
            "hawk_l1_real": hawk_l1_real,
            "agent_disp": agent_disp_real,
            "disagree_l3": float(tf_row.get("disagree_l3", np.nan)) if tf_row else np.nan,
            "qshare_l4": float(tf_row.get("qshare_l4", np.nan)) if tf_row else np.nan,
        }
        for c in CHANNELS:
            wide_row[f"ch_{c}"] = float(tf_row.get(f"ch_{c}", np.nan)) if tf_row else np.nan
        wide_rows.append(wide_row)

        # 현재 시각 그룹의 버퍼에 누적 (다음 더 늦은 시각에서만 committed로 반영)
        if np.isfinite(hawk_real):
            pending_ts = rel_ts
            pending_hawks.append(hawk_real)
            if np.isfinite(agent_disp_real):
                pending_disps.append(agent_disp_real)

    exp_long = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_rows)

    if verify_cutoff:
        assert_info_cutoff(exp_long, cutoff_col="info_cutoff_ts", event_ts_col="event_release_ts")

    return exp_long, wide_df


def fit_apply_sequential_orthogonalization(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> pd.DataFrame:
    """Walk-forward 학습 구간에서만 회귀/표준화를 추정해 테스트 구간의 직교 서프라이즈 및 Gap을 계산합니다.

    수식 (PDF p.3):
      S_mkt = kuttner_surp
      S_txt = hawk_real - hat_hawk(exp_hawk_txt, S_mkt)
      S_red = exp_stance_red - hat_stance(S_mkt, S_txt)
      Gap   = | z_train(exp_stance_red) - z_train(exp_rate_mkt) |
    """
    out = eval_df.copy()

    # 1) S_mkt
    s_mkt_tr = pd.to_numeric(train_df["kuttner_surp"], errors="coerce").to_numpy(dtype=np.float64)
    s_mkt_ev = pd.to_numeric(eval_df["kuttner_surp"], errors="coerce").to_numpy(dtype=np.float64)
    out["S_mkt"] = s_mkt_ev

    # 2) S_txt = hawk_real - hat(exp_hawk_txt, S_mkt)
    #    (1층 FedWatch가 아직 결측인 경우 exp_hawk_txt만으로 자동 폴백)
    hawk_tr = pd.to_numeric(train_df["hawk_real"], errors="coerce").to_numpy(dtype=np.float64)
    hawk_ev = pd.to_numeric(eval_df["hawk_real"], errors="coerce").to_numpy(dtype=np.float64)
    exp_txt_tr = pd.to_numeric(train_df["exp_hawk_txt"], errors="coerce").to_numpy(dtype=np.float64)
    exp_txt_ev = pd.to_numeric(eval_df["exp_hawk_txt"], errors="coerce").to_numpy(dtype=np.float64)

    has_mkt_tr = int(np.isfinite(s_mkt_tr).sum()) >= 5
    if has_mkt_tr:
        X_txt_tr = np.column_stack([exp_txt_tr, s_mkt_tr])
        X_txt_ev = np.column_stack([exp_txt_ev, s_mkt_ev])
    else:
        X_txt_tr = exp_txt_tr.reshape(-1, 1)
        X_txt_ev = exp_txt_ev.reshape(-1, 1)

    pred_hawk_tr, _ = _ols_fit_predict(X_txt_tr, hawk_tr, X_txt_tr)
    pred_hawk_ev, _ = _ols_fit_predict(X_txt_tr, hawk_tr, X_txt_ev)
    s_txt_tr = hawk_tr - pred_hawk_tr
    s_txt_ev = hawk_ev - pred_hawk_ev
    out["S_txt"] = s_txt_ev

    # 3) S_red = exp_stance_red - hat(S_mkt, S_txt)
    red_tr = pd.to_numeric(train_df["exp_stance_red"], errors="coerce").to_numpy(dtype=np.float64)
    red_ev = pd.to_numeric(eval_df["exp_stance_red"], errors="coerce").to_numpy(dtype=np.float64)
    if has_mkt_tr:
        X_red_tr = np.column_stack([s_mkt_tr, s_txt_tr])
        X_red_ev = np.column_stack([s_mkt_ev, s_txt_ev])
    else:
        X_red_tr = s_txt_tr.reshape(-1, 1)
        X_red_ev = s_txt_ev.reshape(-1, 1)
    pred_red_ev, _ = _ols_fit_predict(X_red_tr, red_tr, X_red_ev)
    out["S_red"] = red_ev - pred_red_ev

    # 4) 층간 괴리 Gap_t = | z_train(exp_stance_red) - z_train(exp_rate_mkt) |
    mkt_exp_tr = pd.to_numeric(train_df["exp_rate_mkt"], errors="coerce").to_numpy(dtype=np.float64)
    mkt_exp_ev = pd.to_numeric(eval_df["exp_rate_mkt"], errors="coerce").to_numpy(dtype=np.float64)

    def _z_from_train(tr: np.ndarray, ev: np.ndarray) -> np.ndarray:
        valid = tr[np.isfinite(tr)]
        if len(valid) < 3:
            return np.full(len(ev), np.nan, dtype=np.float64)
        mu = float(np.mean(valid))
        sd = float(np.std(valid, ddof=1))
        if sd <= 1e-12:
            return np.full(len(ev), np.nan, dtype=np.float64)
        return (ev - mu) / sd

    z_red = _z_from_train(red_tr, red_ev)
    z_mkt = _z_from_train(mkt_exp_tr, mkt_exp_ev)
    out["gap_red_mkt"] = np.abs(z_red - z_mkt)

    # 5) 6채널 서프라이즈 직교화 (S^{ch_k} ⊥ S^mkt)
    out = orthogonalize_channels_walk_forward(train_df, out, channels=CHANNELS)
    return out


def orthogonalize_channels_walk_forward(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    channels: Sequence[str] = CHANNELS,
) -> pd.DataFrame:
    """각 채널 점수 ch_k에서 학습 구간 기준으로 1층 S_mkt(및 직전 채널 수준) 설명분을 제거합니다 (PDF p.9)."""
    out = eval_df.copy()
    s_mkt_tr = pd.to_numeric(train_df["kuttner_surp"], errors="coerce").to_numpy(dtype=np.float64)
    s_mkt_ev = pd.to_numeric(eval_df["kuttner_surp"], errors="coerce").to_numpy(dtype=np.float64)
    has_mkt = int(np.isfinite(s_mkt_tr).sum()) >= 5

    for ch in channels:
        col = f"ch_{ch}"
        out_col = f"S_ch_{ch}"
        if col not in train_df.columns or col not in eval_df.columns:
            out[out_col] = np.nan
            continue
        y_tr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        y_ev = pd.to_numeric(eval_df[col], errors="coerce").to_numpy(dtype=np.float64)
        if has_mkt:
            pred_ev, _ = _ols_fit_predict(s_mkt_tr.reshape(-1, 1), y_tr, s_mkt_ev.reshape(-1, 1))
            # 평가 구간에 S_mkt가 결측인 이벤트(예: 의사록)는 학습 평균만 차감
            tr_valid = y_tr[np.isfinite(y_tr)]
            mu_tr = float(np.mean(tr_valid)) if len(tr_valid) else 0.0
            out[out_col] = np.where(np.isfinite(pred_ev), y_ev - pred_ev, y_ev - mu_tr)
        else:
            tr_valid = y_tr[np.isfinite(y_tr)]
            mu_tr = float(np.mean(tr_valid)) if len(tr_valid) else 0.0
            out[out_col] = y_ev - mu_tr
    return out
