"""연구 설계서(PDF) 통합 파이프라인 전 계층 단위·통합 테스트."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from src.eval.purged_cv import (
    assign_cluster_folds,
    assign_overlap_clusters,
    generate_purged_expanding_event_splits,
    generate_purged_walk_forward_splits,
    split_holdout_events,
)
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import (
    benjamini_hochberg_fdr,
    block_bootstrap_mean_sharpe,
    compute_anonymization_delta,
    daily_volatility_impulse_response,
    deflated_sharpe_ratio,
    evaluate_stage_gates,
    fama_macbeth_two_pass,
    incremental_r2_ols,
)
from src.event_study import prepare_aligned_series
from src.expect.expectations import (
    LookAheadBiasError,
    assert_info_cutoff,
    build_three_layer_expectations,
    fit_apply_sequential_orthogonalization,
)
from src.fedwatch import compute_fedwatch_distribution, compute_fedwatch_for_fomc_events
from src.ingest.schema_bridge import (
    compute_blackout_flag,
    split_presser_opening_and_qa,
    to_standard_event_id,
)
from src.label.baselines import (
    build_baseline_text_features,
    compute_l4_quantifier_metrics,
    score_apel_grimaldi,
    score_loughran_mcdonald,
    score_six_channels,
)
from src.label.llm_runner import LLMRunConfig, PromptRegistry, cohens_kappa, compute_agent_dispersion
from src.label.preprocess import build_interim_corpus, mask_text
from src.sens.sensitivity import apply_vasicek_shrinkage, compute_liquidity_spread_proxy
from src.strat.strategy_a import run_strategy_a
from src.strat.strategy_b import compute_tail_risk_report, extract_event_only_iv, run_strategy_b
from src.strat.strategy_c import neutralize_long_short_weights, run_strategy_c
from src.strat.strategy_c_index import run_strategy_c_index_comparison
from src.strat.strategy_d import compute_minutes_residual_disagreement
from src.strat.strategy_e_regime import (
    classify_expectation_regime,
    compute_confidence_weighted_prior,
    evaluate_strategy_e_true_oos,
    run_strategy_e_regime,
)


class TestResearchPipelineSuite(unittest.TestCase):
    def test_parkinson_and_gk_volatility(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                "open": [100.0, 102.0, 101.0],
                "high": [104.0, 105.0, 103.0],
                "low": [98.0, 100.0, 99.0],
                "close": [102.0, 101.0, 102.5],
                "volume": [1000.0, 1100.0, 1200.0],
            }
        )
        ser = prepare_aligned_series(df, ["2024-01-02", "2024-01-03", "2024-01-04"], symbol="QQQ", exchange="NAS", asset_group="etf")
        expected_pk0 = (np.log(104.0 / 98.0) ** 2) / (4.0 * np.log(2.0))
        self.assertAlmostEqual(ser.parkinson_var[0], expected_pk0, places=10)
        self.assertTrue(np.all(ser.gk_var >= 0.0))

    def test_fedwatch_gurkaynak_level_slope_and_cutoff(self) -> None:
        cal = ["2024-09-16", "2024-09-17", "2024-09-18", "2024-09-19", "2024-09-20"]
        events = pd.DataFrame(
            [
                {
                    "event_id": "2024-09-18_decision",
                    "meeting_id": "2024-09-18",
                    "event_type": "decision_day",
                    "release_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                    "is_unscheduled": False,
                }
            ]
        )
        # M=2024-09, M+1=2024-10, M+2=2024-11, M+6=2025-03
        zq_rows = []
        for td, rates in (
            ("2024-09-17", {"2024-08": 5.33, "2024-09": 5.20, "2024-10": 5.00, "2024-11": 4.75, "2025-03": 4.25}),
            ("2024-09-18", {"2024-08": 5.33, "2024-09": 5.10, "2024-10": 4.90, "2024-11": 4.60, "2025-03": 4.00}),
        ):
            for ym, r in rates.items():
                zq_rows.append({"trade_date": td, "contract_ym": ym, "implied_rate": r, "price_source": "settlement"})
        fw = compute_fedwatch_for_fomc_events(
            zq_df=pd.DataFrame(zq_rows),
            fomc_events_df=events,
            trading_calendar=cal,
            windows=(2,),
        )
        s = fw.event_summary_df.iloc[0]
        # M+2 change = (4.60 - 4.75)*100 = -15bp; slope = (M+6 diff -25bp) - (M+1 diff -10bp) = -15bp
        self.assertAlmostEqual(s["gurkaynak_level_bps"], -15.0, places=6)
        self.assertAlmostEqual(s["gurkaynak_slope_bps"], -15.0, places=6)
        self.assertIsNotNone(s["info_cutoff_ts"])
        dist = compute_fedwatch_distribution(-0.125)
        self.assertAlmostEqual(dist["uncertainty_var"], 0.5 * 0.5 * 625.0, places=6)

    def test_presser_opening_qa_split_and_masking(self) -> None:
        sample = (
            "CHAIRMAN POWELL. Good afternoon. In October 2023, inflation remained elevated at 3.7 percent "
            "after Silicon Valley Bank stress. I am happy to take your questions.\n"
            "STEVE LIESMAN. Thank you, Chair Powell. Will the FOMC hike 25 basis points in December 2023?\n"
            "CHAIR POWELL. We are proceeding carefully."
        )
        opening, qa = split_presser_opening_and_qa(sample)
        self.assertIn("Good afternoon", opening)
        self.assertNotIn("STEVE LIESMAN", opening)
        self.assertTrue(qa.startswith("STEVE LIESMAN."))

        masked = mask_text(sample)
        self.assertNotIn("2023", masked)
        self.assertNotIn("Powell", masked)
        self.assertNotIn("Silicon Valley Bank", masked)
        self.assertNotIn("October", masked)
        self.assertIn("[YEAR]", masked)
        self.assertIn("[EVENT]", masked)
        self.assertIn("[OFFICIAL]", masked)
        self.assertEqual(to_standard_event_id("2026-03-18", "STMT"), "20260318_STMT")
        self.assertTrue(compute_blackout_flag("2024-09-12", ["2024-09-18"], event_type="SPEECH"))
        self.assertFalse(compute_blackout_flag("2024-09-18", ["2024-09-18"], event_type="STMT"))

    def test_baselines_l4_and_prompt_guardrails(self) -> None:
        hawk_s = "Inflation remains elevated and persistent; the Committee may raise the target range and tighten policy."
        dove_s = "Economic activity is slowing with weak labor conditions; accommodative policy and rate cuts are appropriate."
        self.assertGreater(score_apel_grimaldi(hawk_s)["ag_score"], 0.0)
        self.assertLess(score_apel_grimaldi(dove_s)["ag_score"], 0.0)
        self.assertGreater(score_loughran_mcdonald("Severe crisis and deterioration with adverse risks")["lm_net"], 0.0)
        ch = score_six_channels("Inflation pressures remain elevated while balance sheet runoff reduces reserves.")
        self.assertNotEqual(ch["ch_inflation"], 0.0)
        self.assertNotEqual(ch["ch_liquidity"], 0.0)

        l4 = compute_l4_quantifier_metrics(
            [
                "Most participants judged inflation risks to the upside; however, a few participants preferred an immediate cut.",
                "Some participants noted credit tightening while several participants emphasized strong growth.",
            ]
        )
        self.assertGreater(l4["qshare_l4"], 0.5)
        self.assertGreater(l4["disagree_l4"], 0.5)

        # Prompt registry + temperature=0 guard
        reg = PromptRegistry(PROJECT_ROOT / "prompts")
        txt, digest = reg.load("l1_hawk_dove_v1.txt")
        self.assertEqual(len(digest), 8)
        self.assertIn("Dovish", txt)
        with self.assertRaises(ValueError):
            LLMRunConfig(temperature=0.5)

        # Agent dispersion with deterministic custom mock
        cfg = LLMRunConfig(provider="custom", model_version="mock-v1", temperature=0.0, seed_n=2)
        disp = compute_agent_dispersion(
            hawk_s,
            reg,
            cfg,
            personas=[("a1", "hawk lens"), ("a2", "dove lens"), ("a3", "neutral lens")],
            custom_fn=lambda p, c, s: json.dumps({"stance_score": 0.8 if "a1" in p else (-0.4 if "a2" in p else 0.1)}),
        )
        self.assertGreater(disp["agent_disp"], 0.2)
        self.assertAlmostEqual(cohens_kappa([0, 1, 2, 1, 0], [0, 1, 2, 1, 0]), 1.0, places=6)

    def test_info_cutoff_enforcement_and_sequential_orthogonalization(self) -> None:
        # 1층 방어 위반 시 LookAheadBiasError 발생 검증
        bad_df = pd.DataFrame(
            [
                {
                    "event_id": "20240918_PRESSER",
                    "info_cutoff_ts": "2024-09-18T19:00:00+00:00",
                    "event_release_ts": "2024-09-18T18:30:00+00:00",
                }
            ]
        )
        with self.assertRaises(LookAheadBiasError):
            assert_info_cutoff(bad_df)

        # 순차 직교화 학습구간 전용 추정 검증
        rng = np.random.default_rng(7)
        n = 40
        s_mkt = rng.normal(0, 5, size=n)
        exp_txt = rng.normal(0, 0.3, size=n)
        hawk_real = 0.5 * exp_txt + 0.04 * s_mkt + rng.normal(0, 0.1, size=n)
        red_exp = 0.05 * s_mkt + 0.6 * (hawk_real - 0.5 * exp_txt) + rng.normal(0, 0.2, size=n)
        df = pd.DataFrame(
            {
                "event_id": [f"E{i}" for i in range(n)],
                "kuttner_surp": s_mkt,
                "exp_rate_mkt": rng.normal(0, 10, size=n),
                "exp_hawk_txt": exp_txt,
                "hawk_real": hawk_real,
                "exp_stance_red": red_exp,
                "ch_rate_path": 0.05 * s_mkt + rng.normal(0, 0.1, size=n),
                "ch_growth": rng.normal(0, 0.1, size=n),
                "ch_inflation": rng.normal(0, 0.1, size=n),
                "ch_liquidity": rng.normal(0, 0.1, size=n),
                "ch_dollar": rng.normal(0, 0.1, size=n),
                "ch_fin_stability": rng.normal(0, 0.1, size=n),
            }
        )
        tr_out = fit_apply_sequential_orthogonalization(df.iloc[:25], df.iloc[:25])
        # 학습 구간에서 S_txt와 S_mkt는 직교(상관계수 ~ 0)
        corr_txt_mkt = abs(float(np.corrcoef(tr_out["S_txt"], tr_out["S_mkt"])[0, 1]))
        self.assertLess(corr_txt_mkt, 1e-10)
        te_out = fit_apply_sequential_orthogonalization(df.iloc[:25], df.iloc[25:])
        self.assertTrue(te_out["gap_red_mkt"].notna().all())

    def test_purged_cv_overlap_clusters_and_embargo(self) -> None:
        # 회의(t)와 의사록(t+15) 쌍 6개를 생성 -> n=10이면 거리 15 <= 20이므로 같은 클러스터!
        rows = []
        t = 100
        for m in range(6):
            rows.append({"event_id": f"M{m}_PRESSER", "event_date": f"2020-0{m+1}-01", "trading_day_idx": t})
            rows.append({"event_id": f"M{m}_MINUTES", "event_date": f"2020-0{m+1}-22", "trading_day_idx": t + 15})
            t += 45  # 다음 회의는 45거래일 뒤 -> 별도 클러스터
        ev = pd.DataFrame(rows)
        clustered = assign_overlap_clusters(ev, max_horizon_tdays=10)
        self.assertEqual(clustered["cluster_id"].nunique(), 6)
        # 회의와 의사록은 반드시 동일 cluster_id 및 동일 fold_id
        folded = assign_cluster_folds(clustered, n_folds=3, max_horizon_tdays=10)
        for m in range(6):
            c_p = int(folded.loc[folded["event_id"] == f"M{m}_PRESSER", "fold_id"].iloc[0])
            c_m = int(folded.loc[folded["event_id"] == f"M{m}_MINUTES", "fold_id"].iloc[0])
            self.assertEqual(c_p, c_m)

        splits = generate_purged_walk_forward_splits(folded, n_folds=3, min_train_folds=1, max_horizon_tdays=10)
        self.assertEqual(len(splits), 2)
        idx_map = dict(zip(folded["event_id"], folded["trading_day_idx"]))
        for sp in splits:
            max_tr = max(idx_map[e] for e in sp.train_event_ids)
            min_te = min(idx_map[e] for e in sp.test_event_ids)
            # embargo = 11, purge_margin = 10 + 11 = 21
            self.assertGreater(min_te - max_tr, 21)

        dev, ho = split_holdout_events(folded, llm_cutoff_date="2020-05-01")
        self.assertEqual(len(dev) + len(ho), len(folded))
        self.assertTrue((ho["event_date"] >= "2020-05-01").all())

    def test_vasicek_neutralization_dsr_fm_and_strategies(self) -> None:
        # Vasicek 수축: SE 큰 극단 베타가 평균 쪽으로 더 강하게 수축
        raw_b = np.array([0.5, 1.0, 2.5])
        shrunk = apply_vasicek_shrinkage(raw_b, np.array([0.05, 0.05, 0.80]))
        self.assertLess(shrunk[2], 2.1)
        self.assertGreater(abs(raw_b[2] - shrunk[2]), abs(raw_b[0] - shrunk[0]))

        # 시장·베타 중립화 검증
        rng = np.random.default_rng(123)
        sig = rng.normal(0, 1, size=40)
        beta = rng.normal(1.1, 0.3, size=40)
        size = rng.normal(20.0, 1.0, size=40)
        w = neutralize_long_short_weights(sig, exposures=np.column_stack([beta, size]), quantile=0.2)
        self.assertAlmostEqual(float(np.sum(w)), 0.0, places=10)
        self.assertAlmostEqual(float(np.dot(w, beta)), 0.0, places=10)
        self.assertAlmostEqual(float(np.sum(np.abs(w))), 2.0, places=10)

        # DSR 다중검정 증가 시 임계치 상승 & DSR 하락 검증
        rets = rng.normal(0.01, 0.02, size=50)
        d1 = deflated_sharpe_ratio(rets, n_trials=1)
        d50 = deflated_sharpe_ratio(rets, n_trials=50)
        self.assertGreater(d50["sr_star_threshold"], d1["sr_star_threshold"])
        self.assertLess(d50["dsr_z"], d1["dsr_z"])

        # 전략 B 이벤트 전용 분산 분리 + 꼬리 리스크 의무 보고 검증
        ev_iv = extract_event_only_iv(iv_short=0.35, t_short_days=2.0, iv_long=0.22, t_long_days=10.0)
        self.assertTrue(np.isfinite(ev_iv) and ev_iv > 0.0)
        tail = compute_tail_risk_report(
            pd.DataFrame(
                {
                    "event_id": [f"E{i}" for i in range(12)],
                    "event_date": [f"2024-{i+1:02d}-01" for i in range(12)],
                    "net_ret": [0.02, 0.01, 0.03, 0.015, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01, -0.02, -0.30],
                }
            )
        )
        self.assertAlmostEqual(tail["max_loss"], -0.30, places=6)
        self.assertEqual(tail["top3_loss_events"][0]["event_id"], "E11")
        self.assertGreater(tail["top3_share_of_total_losses"], 0.99)

        # SpecRegistry 기록 검증
        with tempfile.TemporaryDirectory() as tmp:
            reg = SpecRegistry(Path(tmp))
            self.assertEqual(reg.count_trials(), 0)
            reg.log_spec(
                stage="stage_3",
                strategy="C",
                model_version="apel_grimaldi_v1",
                variant="masked",
                section="all",
                include_reddit=False,
                target="ret_fwd_5",
                period_start="2015-01-01",
                period_end="2025-12-31",
                cost_mult=1.5,
                controls=["mom_12_1"],
                params={"q": 0.2},
                n_events=40,
                gross_sharpe=0.8,
                net_sharpe=0.5,
                dsr_z=1.1,
                dsr_prob=0.86,
                net_mean_ret=0.004,
            )
            self.assertEqual(reg.count_trials(), 1)

        # 익명화 델타 & 중단 게이트 검증
        delta = compute_anonymization_delta(raw_score=0.05, masked_score=0.02, baseline_score=0.03)
        self.assertFalse(delta["survives_after_masking"])
        gate = evaluate_stage_gates(stage1_delta_r2=0.001, stage1_p_value=0.65, stage2_masked_beats_baseline=False)
        self.assertFalse(gate["proceed_to_next_stage"])
        self.assertEqual(len(gate["stop_reasons"]), 2)

    def test_synthetic_end_to_end_strategy_c_and_d(self) -> None:
        """합성 패널로 Stage 3(전략 C Purged WF + Fama-MacBeth) 및 Stage 4(전략 A/D) 엔드투엔드 검증."""
        rng = np.random.default_rng(2026)
        n_ev = 24
        n_tickers = 20
        dates = pd.bdate_range("2020-01-15", periods=n_ev * 25, freq="B")

        ev_rows = []
        ew_rows = []
        panel_rows = []
        for i in range(n_ev):
            d_str = dates[i * 25].strftime("%Y-%m-%d")
            etype = "PRESSER" if i % 2 == 0 else "MINUTES"
            m_id = dates[(i // 2) * 50].strftime("%Y-%m-%d")
            eid = f"{d_str.replace('-', '')}_{etype}"
            ev_rows.append(
                {
                    "event_id": eid,
                    "legacy_event_id": eid,
                    "event_date": d_str,
                    "effective_trading_date": d_str,
                    "event_type": etype,
                    "linked_meeting_id": m_id,
                    "trading_day_idx": i * 25,
                }
            )
            ch_rate = float(rng.normal(0, 1))
            ew_rows.append(
                {
                    "event_id": eid,
                    "legacy_event_id": eid,
                    "event_date": d_str,
                    "event_type": etype,
                    "kuttner_surp": float(rng.normal(0, 2)),
                    "exp_rate_mkt": float(rng.normal(0, 5)),
                    "unc_mkt": float(rng.uniform(0.1, 0.6)),
                    "exp_hawk_txt": float(rng.normal(0, 0.2)),
                    "hawk_real": float(rng.normal(0, 0.4)),
                    "exp_stance_red": float(rng.normal(0, 0.3)),
                    "agent_disp": float(rng.uniform(0.05, 0.3)),
                    "disagree_l3": float(rng.uniform(0.1, 0.5)) if etype == "MINUTES" else np.nan,
                    "qshare_l4": float(rng.uniform(0.2, 0.8)) if etype == "MINUTES" else np.nan,
                    "ch_rate_path": ch_rate,
                    "ch_growth": float(rng.normal(0, 1)),
                    "ch_inflation": float(rng.normal(0, 1)),
                    "ch_liquidity": float(rng.normal(0, 1)),
                    "ch_dollar": float(rng.normal(0, 1)),
                    "ch_fin_stability": float(rng.normal(0, 1)),
                }
            )
            for j in range(n_tickers):
                # beta_u/size(j에 단조)와 독립적인 채널 민감도
                sens_r = float((1.0 if j % 2 == 0 else -1.0) * (1.0 + (j % 3) * 0.3))
                beta_u = 0.8 + 0.04 * j
                beta_f = beta_u + float(rng.normal(0, 0.2))
                panel_rows.append(
                    {
                        "event_id": eid,
                        "ticker": f"T{j:02d}",
                        "event_date": d_str,
                        "event_type": etype,
                        "beta_uncond": beta_u,
                        "beta_fomc": beta_f,
                        "beta_spread": beta_f - beta_u,
                        "sens_rate": sens_r,
                        "sens_growth": 0.0,
                        "sens_inflation": 0.0,
                        "sens_liquidity": 0.0,
                        "sens_dollar": 0.0,
                        "sens_fin_stability": 0.0,
                        "ret_0": float(0.005 * (beta_f - beta_u) + rng.normal(0, 0.01)),
                        "ret_fwd_5": float(0.02 * ch_rate * sens_r + rng.normal(0, 0.005)),
                        "mom_12_1": float(rng.normal(0.05, 0.1)),
                        "size_log_dvol": float(20.0 + 0.1 * j),
                        "pre_rv_20": float(rng.uniform(0.01, 0.03)),
                        "fomc_cycle_dummy": int(i % 4 == 0),
                        "median_spread_proxy": 0.0005,
                    }
                )

        ev_df = assign_cluster_folds(pd.DataFrame(ev_rows), n_folds=4, max_horizon_tdays=5)
        splits = generate_purged_walk_forward_splits(ev_df, n_folds=4, min_train_folds=1, max_horizon_tdays=5)
        panel_df = pd.DataFrame(panel_rows).merge(ev_df[["event_id", "cluster_id", "fold_id"]], on="event_id")
        ew_df = pd.DataFrame(ew_rows)

        res_c = run_strategy_c(panel_df=panel_df, event_wide_df=ew_df, splits=splits, target_col="ret_fwd_5")
        self.assertEqual(res_c["status"], "ok")
        self.assertGreater(res_c["gross_mean_ret"], 0.0)
        self.assertIn("1.5x", res_c["cost_sensitivity"])

        res_a = run_strategy_a(panel_df=panel_df, event_wide_df=ew_df, target_col="ret_0")
        self.assertEqual(res_a["status"], "ok")
        self.assertLess(res_a["mean_residual_beta"], 1e-8)

        min_res = compute_minutes_residual_disagreement(
            events_std_df=ev_df,
            event_wide_df=ew_df,
            disagree_col="disagree_l3",
            min_train_obs=4,
        )
        self.assertTrue(min_res["minutes_resid_disagree"].notna().any())

    def test_selected_only_neutralization_spread_expanding_irf_and_index_strategy(self) -> None:
        """개선된 중립화(선택 종목 한정)·유동성 스프레드·확장창 분할·일별 변동성 IRF·전략 B 시점 차단·지수 베타 타이밍 검증."""
        # 1) 선택된 상위/하위 2k 종목만 비영(non-zero) 가중치 유지 + 정확한 중립성 검증
        rng = np.random.default_rng(99)
        sig = rng.normal(0, 1, size=100)
        beta = rng.normal(1.1, 0.25, size=100)
        size = rng.normal(19.5, 1.0, size=100)
        w = neutralize_long_short_weights(
            sig,
            exposures=np.column_stack([beta, size]),
            quantile=0.20,
            project_selected_only=True,
        )
        self.assertEqual(int(np.sum(np.abs(w) > 1e-12)), 40)
        self.assertAlmostEqual(float(np.sum(w)), 0.0, places=10)
        self.assertAlmostEqual(float(np.dot(w, beta)), 0.0, places=10)
        self.assertAlmostEqual(float(np.dot(w, size)), 0.0, places=10)
        self.assertAlmostEqual(float(np.sum(np.abs(w))), 2.0, places=10)

        # 2) 유동성 기반 스프레드 프록시 단조성 및 현실 범위(1.5~20 bps) 검증
        sp_mega = compute_liquidity_spread_proxy(2.5e9, 0.017)
        sp_mid = compute_liquidity_spread_proxy(2.5e8, 0.017)
        sp_small_hi_vol = compute_liquidity_spread_proxy(2.5e7, 0.034)
        self.assertLess(sp_mega, sp_mid)
        self.assertLess(sp_mid, sp_small_hi_vol)
        self.assertAlmostEqual(sp_mid, 0.0004, places=6)

        # 3) 이벤트 단위 Purged Expanding Window 엄격한 embargo 검증
        ev_rows = [
            {
                "event_id": f"E{i:02d}",
                "legacy_event_id": f"E{i:02d}",
                "event_date": f"2020-{(i % 12) + 1:02d}-01",
                "event_type": "PRESSER" if i % 2 == 0 else "MINUTES",
                "trading_day_idx": i * 15,
                "fold_id": i // 6,
            }
            for i in range(30)
        ]
        ev_df = pd.DataFrame(ev_rows)
        exp_splits = generate_purged_expanding_event_splits(ev_df, min_train_events=10, max_horizon_tdays=5)
        self.assertGreater(len(exp_splits), 10)
        idx_map = dict(zip(ev_df["event_id"], ev_df["trading_day_idx"]))
        for sp in exp_splits:
            self.assertEqual(len(sp.test_event_ids), 1)
            t_te = idx_map[sp.test_event_ids[0]]
            max_tr = max(idx_map[e] for e in sp.train_event_ids)
            # purge_margin = 5 + 6 = 11
            self.assertGreater(t_te - max_tr, 11)

        # 4) BH-FDR 단조성 및 일별 변동성 충격반응함수 검증
        q_vals = benjamini_hochberg_fdr([0.001, 0.02, 0.04, 0.50])
        self.assertLess(q_vals[0], q_vals[1])
        self.assertLessEqual(q_vals[1], q_vals[2])
        self.assertAlmostEqual(q_vals[3], 0.50, places=6)

        # 합성 일별 벤치마크 윈도우 & 요약 생성
        bw_rows, bs_rows, ew_rows, panel_rows = [], [], [], []
        dates = pd.bdate_range("2018-01-10", periods=30 * 25, freq="B")
        for i in range(30):
            eid = f"E{i:02d}"
            d_str = dates[i * 25].strftime("%Y-%m-%d")
            etype = "PRESSER" if i % 2 == 0 else "MINUTES"
            pre1 = float(rng.uniform(0.006, 0.015))
            pre5 = float(rng.uniform(0.007, 0.015))
            pre20 = float(rng.uniform(0.008, 0.015))
            disp = float(rng.uniform(0.05, 0.40))
            unc = float(rng.uniform(0.10, 0.50))
            ch_r = float(rng.normal(0, 1))
            idx_ret0 = float(rng.normal(0, 0.01))
            idx_fwd5 = float(0.015 * ch_r + rng.normal(0, 0.008))

            ew_rows.append(
                {
                    "event_id": eid,
                    "legacy_event_id": eid,
                    "event_date": d_str,
                    "event_type": etype,
                    "kuttner_surp": float(rng.normal(0, 2)),
                    "exp_rate_mkt": float(rng.normal(0, 4)),
                    "unc_mkt": unc,
                    "exp_hawk_txt": float(rng.normal(0, 0.2)),
                    "hawk_real": float(rng.normal(0, 0.3)),
                    "exp_stance_red": float(rng.normal(0, 0.2)),
                    "agent_disp": disp,
                    "ch_rate_path": ch_r,
                    "ch_growth": float(rng.normal(0, 1)),
                    "ch_inflation": float(rng.normal(0, 1)),
                    "ch_liquidity": float(rng.normal(0, 1)),
                    "ch_dollar": float(rng.normal(0, 1)),
                    "ch_fin_stability": float(rng.normal(0, 1)),
                }
            )
            p0 = float(pre5 * np.exp(0.8 * disp + rng.normal(0, 0.08)))
            p1 = float(pre5 * np.exp(0.5 * disp + rng.normal(0, 0.08)))
            for sym in ("NDX", "QQQ"):
                bs_rows.append(
                    {
                        "event_id": eid,
                        "symbol": sym,
                        "pre_parkinson_5d": pre5,
                        "pre_parkinson_20d": pre20,
                        "parkinson_0": p0,
                        "post1_parkinson_2d": p1,
                        "parkinson_5": p1,
                        "ret_0": idx_ret0,
                        "ret_fwd_5": idx_fwd5,
                    }
                )
            bw_rows.append({"event_id": eid, "symbol": "NDX", "tau": -1, "parkinson_vol": pre1})
            bw_rows.append({"event_id": eid, "symbol": "NDX", "tau": 0, "parkinson_vol": p0})
            for h in range(1, 6):
                vh = float(p1 if h == 1 else pre5 * np.exp(rng.normal(0, 0.1)))
                bw_rows.append({"event_id": eid, "symbol": "NDX", "tau": h, "parkinson_vol": vh})

            for j in range(15):
                b_u = 0.7 + 0.08 * j
                panel_rows.append(
                    {
                        "event_id": eid,
                        "ticker": f"S{j:02d}",
                        "event_date": d_str,
                        "event_type": etype,
                        "cluster_id": i // 2,
                        "beta_uncond": b_u,
                        "size_log_dvol": 19.0 + 0.05 * (j % 5),
                        "median_spread_proxy": 0.0004,
                        "ret_fwd_5": float(b_u * idx_fwd5 + rng.normal(0, 0.005)),
                    }
                )

        ew_syn = pd.DataFrame(ew_rows)
        bs_syn = pd.DataFrame(bs_rows)
        bw_syn = pd.DataFrame(bw_rows)
        panel_syn = pd.DataFrame(panel_rows)

        irf = daily_volatility_impulse_response(
            event_wide_df=ew_syn,
            benchmark_window_df=bw_syn,
            benchmark_summary_df=bs_syn,
            add_cols=["agent_disp", "unc_mkt"],
            taus=(0, 1, 2, 3),
            cum_horizons=(2, 3),
            use_log_vol=True,
        )
        self.assertEqual(irf["status"], "ok")
        self.assertEqual(irf["daily"][0]["timing"], "contemporaneous_explanatory")
        self.assertEqual(irf["daily"][1]["timing"], "ex_ante_predictive")
        self.assertLess(irf["daily"][1]["p_value"], 0.05)

        # 5) 전략 B ex_ante_pre_event 모드에서 agent_disp 자동 차단 검증
        b_pre = run_strategy_b(
            event_wide_df=ew_syn,
            benchmark_summary_df=bs_syn,
            benchmark_window_df=bw_syn,
            splits=exp_splits,
            mode="ex_ante_pre_event",
            target_vol_col="parkinson_0",
            feature_cols=("pre_parkinson_1d", "pre_parkinson_5d", "agent_disp", "unc_mkt"),
        )
        self.assertIn("agent_disp", b_pre["blocked_post_release_features"])
        self.assertNotIn("agent_disp", b_pre["features_used"])

        b_post = run_strategy_b(
            event_wide_df=ew_syn,
            benchmark_summary_df=bs_syn,
            benchmark_window_df=bw_syn,
            splits=exp_splits,
            mode="post_release_vol",
            target_vol_col="parkinson_p1",
        )
        self.assertEqual(b_post["status"], "awaiting_option_data")
        self.assertIn("agent_disp", b_post["features_used"])

        # 6) 지수 기반 시장·베타 타이밍 전략 엔드투엔드 검증
        c_idx = run_strategy_c_index_comparison(
            panel_df=panel_syn,
            event_wide_df=ew_syn,
            benchmark_summary_df=bs_syn,
            splits=exp_splits,
            target_col="ret_fwd_5",
        )
        self.assertEqual(c_idx["status"], "ok")
        self.assertEqual(c_idx["results"]["index_direct_text"]["status"], "ok")
        self.assertEqual(c_idx["results"]["beta_timing_text"]["status"], "ok")
        self.assertGreater(c_idx["results"]["beta_timing_text"]["avg_abs_net_beta"], 0.1)

    def test_strategy_e_regime_classification_confidence_and_end_to_end(self) -> None:
        """전략 E 국면 분류(증폭/중립/반전)·신뢰도 가중·4대 발전 아이디어 엔드투엔드 검증."""
        self.assertEqual(classify_expectation_regime(0.6, 0.8, eps_diff=0.5), "Neutral")
        self.assertEqual(classify_expectation_regime(0.6, 1.5, eps_diff=0.5), "Amplify")
        self.assertEqual(classify_expectation_regime(0.6, -0.5, eps_diff=0.5), "Reverse")
        self.assertEqual(classify_expectation_regime(1.2, 0.5, eps_diff=0.5), "Moderate")

        # 게시글 수 증가에 따라 여론 가중치 단조 증가 검증
        _, w_low = compute_confidence_weighted_prior(1.0, -1.0, n_posts_fomc=10.0, n_half=40.0)
        _, w_mid = compute_confidence_weighted_prior(1.0, -1.0, n_posts_fomc=40.0, n_half=40.0)
        _, w_high = compute_confidence_weighted_prior(1.0, -1.0, n_posts_fomc=200.0, n_half=40.0)
        self.assertAlmostEqual(w_low, 0.10, places=6)
        self.assertAlmostEqual(w_mid, 0.25, places=6)
        self.assertGreater(w_high, 0.40)

        # 합성 결정일 데이터로 전략 E 전체 변형 실행 검증
        rng = np.random.default_rng(77)
        n_ev = 35
        dates = pd.bdate_range("2018-01-15", periods=n_ev * 30, freq="B")
        ev_rows, ew_rows, bs_rows, panel_rows = [], [], [], []
        for i in range(n_ev):
            eid = f"D{i:02d}"
            d_str = dates[i * 30].strftime("%Y-%m-%d")
            exp_m = float(rng.normal(0, 1))
            exp_r = float(rng.normal(0, 1))
            hawk = float(rng.normal(0, 1))
            diff = hawk - 0.5 * (exp_m + exp_r)
            y_fwd1 = float(-0.008 * np.sign(diff) + rng.normal(0, 0.005))
            ev_rows.append({"event_id": eid, "event_date": d_str, "trading_day_idx": i * 30, "fold_id": i // 7})
            ew_rows.append(
                {
                    "event_id": eid,
                    "legacy_event_id": eid,
                    "event_date": d_str,
                    "event_type": "PRESSER",
                    "exp_rate_mkt": exp_m,
                    "exp_stance_red": exp_r,
                    "hawk_real": hawk,
                    "n_posts_fomc": float(20 + i * 3),
                }
            )
            bs_rows.append({"event_id": eid, "symbol": "QQQ", "ret_0": float(rng.normal(0, 0.01)), "ret_fwd_1": y_fwd1})
            for j in range(15):
                bu = 0.7 + 0.08 * j
                panel_rows.append(
                    {
                        "event_id": eid,
                        "ticker": f"K{j:02d}",
                        "event_date": d_str,
                        "beta_uncond": bu,
                        "size_log_dvol": 19.0 + 0.05 * (j % 4),
                        "median_spread_proxy": 0.0004,
                        "ret_fwd_1": float(bu * y_fwd1 + rng.normal(0, 0.003)),
                    }
                )

        ev_df = pd.DataFrame(ev_rows)
        splits = generate_purged_expanding_event_splits(ev_df, min_train_events=20, max_horizon_tdays=5)
        res_e = run_strategy_e_regime(
            event_wide_df=pd.DataFrame(ew_rows),
            benchmark_summary_df=pd.DataFrame(bs_rows),
            splits=splits,
            panel_df=pd.DataFrame(panel_rows),
            target_col="ret_fwd_1",
        )
        self.assertEqual(res_e["status"], "ok")
        for key in (
            "benchmark_always_long_qqq",
            "E0_base_equal_50_50",
            "E1_conf_weighted_prior",
            "E2_continuous_sizing",
            "E3a_consensus_weighted",
            "E3b_ret0_underreaction",
            "E4_beta_ls_base",
            "E_comb_E1_E2",
            "E_final_E2_E3c_confirm",
        ):
            self.assertEqual(res_e["results"][key]["status"], "ok")
        self.assertGreater(res_e["results"]["E0_base_equal_50_50"]["net_mean_per_trade_bps"], 0.0)

        # True OOS Lockbox 평가기(cutoff 분리 + 과거전용 표준화) 동작 검증
        cutoff = dates[26 * 30].strftime("%Y-%m-%d")
        oos_res = evaluate_strategy_e_true_oos(
            events_std_df=ev_df,
            event_wide_df=pd.DataFrame(ew_rows),
            benchmark_summary_df=pd.DataFrame(bs_rows),
            llm_cutoff_date=cutoff,
            target_col="ret_fwd_1",
        )
        self.assertEqual(oos_res["status"], "ok")
        self.assertEqual(oos_res["n_oos_decision_days"], 9)
        self.assertEqual(oos_res["final_spec_E2_E3c"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
