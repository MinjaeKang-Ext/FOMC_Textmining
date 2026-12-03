#!/usr/bin/env python3
"""FOMC 텍스트마이닝 기반 나스닥 이벤트 전략 — 통합 연구 파이프라인 CLI.

기존 프로젝트 산출물(`data/processed/fomc_event_study/`, `data/processed/fedwatch/`,
`data/reddit/fomc_windows/`, `data/nasdaq100_historical/`, `data/indices/`)을
연구 설계서(Stage 0~4) 표준 스키마(`data/interim/`, `data/features/`, `data/panel/`, `reports/`)와
유기적으로 연결하여 실행합니다.

사용 예시:
  # 전체 0~4단계 일괄 실행 (LLM 컷오프 이후 홀드아웃 분리 유지)
  python3 run_research_pipeline.py --stages 0,1,2,3,4

  # 0단계 데이터 스키마·마스킹·패널만 구축
  python3 run_research_pipeline.py --stages 0

  # LLM 추출 결과(`data/features/llm_text_features.parquet`) 합류 후 1~4단계 재검증
  python3 run_research_pipeline.py --stages 1,2,3,4 --model-version gpt-4.1-mini-2025-04-14
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from src.eval.purged_cv import (
    assign_cluster_folds,
    generate_purged_expanding_event_splits,
    generate_purged_walk_forward_splits,
    split_holdout_events,
)
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import (
    compute_anonymization_delta,
    daily_volatility_impulse_response,
    evaluate_stage_gates,
    incremental_r2_ols,
)
from src.event_study import build_price_summaries_for_external_events
from src.expect.expectations import build_three_layer_expectations
from src.ingest.schema_bridge import append_external_events, build_standard_events_and_sections
from src.label.baselines import build_baseline_text_features
from src.label.preprocess import build_interim_corpus
from src.sens.sensitivity import (
    CHANNEL_TO_SENS_COL,
    TARGET_TO_HORIZON_TDAYS,
    TARGET_TO_RESPONSE_COL,
    build_research_panel,
    estimate_channel_sensitivities,
    estimate_rolling_betas,
)
from src.strat.strategy_a import run_strategy_a
from src.strat.strategy_b import run_strategy_b
from src.strat.strategy_c import run_strategy_c
from src.strat.strategy_c_index import run_strategy_c_index_comparison
from src.strat.strategy_d import run_strategy_d
from src.strat.strategy_e_regime import run_strategy_e_regime

logger = logging.getLogger(__name__)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return f"<DataFrame rows={len(obj)} cols={len(obj.columns)}>"
    return str(obj)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FOMC 텍스트마이닝 연구 설계서 Stage 0~4 통합 파이프라인",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stages",
        default="0,1,2,3,4",
        help="실행할 단계 목록 (쉼표 구분: 0,1,2,3,4)",
    )
    parser.add_argument(
        "--period-tag",
        default="20110101_to_20261130",
        help="수집된 일봉 데이터 기간 태그",
    )
    parser.add_argument(
        "--model-version",
        default="apel_grimaldi_v1",
        help="주 분석 텍스트 모델 버전 (기본 룩어헤드 0 정책사전; LLM 합류 시 해당 model_version 지정)",
    )
    parser.add_argument(
        "--section",
        default="all",
        choices=["all", "opening", "qa"],
        help="분석 섹션 (기자회견 Q&A 집중 분석 시 qa 지정)",
    )
    parser.add_argument(
        "--target-ret",
        default="ret_fwd_5",
        choices=["ret_fwd_1", "ret_fwd_5", "ret_fwd_10"],
        help="전략 C 횡단면 롱숏 타깃 수익률",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Purged Walk-Forward 클러스터 fold 수",
    )
    parser.add_argument(
        "--cv-mode",
        default="expanding",
        choices=["expanding", "block_wf"],
        help="Dev 검증 분할 방식: expanding(이벤트별 Purged Expanding Window) 또는 block_wf(블록형 k-fold WF)",
    )
    parser.add_argument(
        "--min-train-events",
        type=int,
        default=24,
        help="expanding 모드에서 최소 학습 이벤트 수",
    )
    parser.add_argument(
        "--max-horizon",
        type=int,
        default=10,
        help="겹침 클러스터 판정 및 embargo(=max_horizon+1) 기준 거래일 수",
    )
    parser.add_argument(
        "--llm-cutoff-date",
        default="2026-01-01",
        help="4층 방어 홀드아웃 분리 기준일 (이 날짜 이후는 최종 검증 전용으로 개발/CV에서 제외)",
    )
    parser.add_argument(
        "--no-speeches",
        action="store_true",
        help="data/fed_comms/fed_speeches_and_testimony.parquet가 있더라도 연설/증언 이벤트 합류 생략",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="데이터 루트 디렉토리",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="단계별 검증 리포트 저장 디렉토리",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def run_stage_0(args: argparse.Namespace) -> dict[str, Any]:
    """0단계: 표준 스키마 브릿지, 기자회견 Opening/Q&A 분리, 마스킹, 베이스라인 피처, 3층 기대, 베타/민감도 패널."""
    data_dir: Path = args.data_dir
    es_dir = data_dir / "processed" / "fomc_event_study"
    interim_dir = data_dir / "interim"
    feat_dir = data_dir / "features"
    panel_dir = data_dir / "panel"
    for d in (interim_dir, feat_dir, panel_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("[Stage 0] 기존 fomc_event_study 산출물 로드: %s", es_dir)
    fomc_events = pd.read_parquet(es_dir / "fomc_events.parquet")
    fomc_docs = pd.read_parquet(es_dir / "fomc_documents.parquet")
    bench_sum = pd.read_parquet(es_dir / "event_summary_benchmarks.parquet")
    const_sum = pd.read_parquet(es_dir / "event_summary_constituents.parquet")

    tag = args.period_tag
    const_daily = pd.read_parquet(
        data_dir / "nasdaq100_historical" / f"daily_adj_{tag}" / "_merged_nasdaq100_historical.parquet"
    )
    idx_daily = pd.read_parquet(data_dir / "indices" / f"daily_{tag}" / "_merged_indices.parquet")
    membership_df = pd.read_csv(data_dir / "master" / f"nasdaq100_membership_{tag}.csv")

    # 1) 표준 events & 섹션 분리 (all / opening / qa)
    events_std, sections_df = build_standard_events_and_sections(fomc_events, fomc_docs)

    # 1b) 연준 위원 연설(SPEECH) · 의회 증언(TESTIMONY) 수집본 자동 감지 및 가격 요약 결합
    speeches_path = data_dir / "fed_comms" / "fed_speeches_and_testimony.parquet"
    n_external_added = 0
    if not args.no_speeches and speeches_path.exists():
        ext_raw = pd.read_parquet(speeches_path)
        cal_dates = sorted(idx_daily[idx_daily["symbol"] == "NDX"]["date"].astype(str).unique().tolist())
        # 거래일 캘린더 범위 내 연설/증언만 합류
        ext_raw = ext_raw[
            (ext_raw["event_date"].astype(str) >= cal_dates[0])
            & (ext_raw["event_date"].astype(str) <= cal_dates[-1])
        ].copy()
        prev_ids = set(events_std["event_id"].astype(str))
        events_std, sections_df = append_external_events(events_std, sections_df, ext_raw, cal_dates)
        new_ext_ev = events_std[~events_std["event_id"].astype(str).isin(prev_ids)].copy()
        n_external_added = len(new_ext_ev)
        if n_external_added > 0:
            ext_bench, ext_const = build_price_summaries_for_external_events(
                external_events_df=new_ext_ev,
                benchmark_daily_df=idx_daily,
                constituents_daily_df=const_daily,
                membership_df=membership_df,
            )
            if not ext_bench.empty:
                bench_sum = pd.concat([bench_sum, ext_bench], ignore_index=True)
            if not ext_const.empty:
                const_sum = pd.concat([const_sum, ext_const], ignore_index=True)
            logger.info(
                "[Stage 0] 연준 연설/증언 자동 합류 완료: +%d건 (벤치마크 +%d행, PIT 구성종목 +%d행)",
                n_external_added,
                len(ext_bench),
                len(ext_const),
            )

    bench_sum.to_parquet(feat_dir / "benchmark_summary_all.parquet", index=False)

    # 2) 홀드아웃(LLM 컷오프 이후) 표기 및 개발 구간 겹침 클러스터 + fold_id 배정
    dev_ev, holdout_ev = split_holdout_events(events_std, llm_cutoff_date=args.llm_cutoff_date)
    dev_ev = assign_cluster_folds(dev_ev, n_folds=args.n_folds, max_horizon_tdays=args.max_horizon)
    dev_ev["is_holdout"] = False
    holdout_ev["cluster_id"] = -1
    holdout_ev["fold_id"] = -1
    holdout_ev["is_holdout"] = True
    events_std = pd.concat([dev_ev, holdout_ev], ignore_index=True).sort_values(["event_date", "event_id"]).reset_index(drop=True)

    events_std.to_parquet(feat_dir / "events.parquet", index=False)
    sections_df.to_parquet(interim_dir / "sections.parquet", index=False)
    logger.info(
        "[Stage 0] 표준 events=%d건 (dev=%d, holdout=%d, clusters=%d), sections=%d행 저장 완료",
        len(events_std),
        len(dev_ev),
        len(holdout_ev),
        int(dev_ev["cluster_id"].nunique()),
        len(sections_df),
    )

    # 3) 문장/문단 분할 + 익명화 마스킹 (_raw / _masked)
    sentences_df, paragraphs_df = build_interim_corpus(sections_df)
    sentences_df.to_parquet(interim_dir / "sentences.parquet", index=False)
    paragraphs_df.to_parquet(interim_dir / "paragraphs.parquet", index=False)
    logger.info("[Stage 0] 코퍼스 분할·마스킹 완료: sentences=%d, paragraphs=%d", len(sentences_df), len(paragraphs_df))

    # 4) 룩어헤드 0 베이스라인 text_features 생성 (+ 외부 LLM 산출물 존재 시 자동 병합)
    text_features = build_baseline_text_features(sentences_df, paragraphs_df)
    llm_feat_path = feat_dir / "llm_text_features.parquet"
    if llm_feat_path.exists():
        llm_tf = pd.read_parquet(llm_feat_path)
        text_features = pd.concat([text_features, llm_tf], ignore_index=True)
        logger.info("[Stage 0] 외부 LLM text_features 병합 완료: +%d rows", len(llm_tf))
    text_features.to_parquet(feat_dir / "text_features.parquet", index=False)

    # 5) 3층 사전기대(FedWatch / Reddit / 직전 문서) + 1층 방어(info_cutoff_ts) 검증
    fw_path = data_dir / "processed" / "fedwatch" / "fedwatch_event_summary.parquet"
    red_path = data_dir / "reddit" / "fomc_windows" / "_merged_reddit_posts.parquet"
    fw_df = pd.read_parquet(fw_path) if fw_path.exists() else None
    red_df = pd.read_parquet(red_path) if red_path.exists() else None

    exp_long, event_wide = build_three_layer_expectations(
        events_std,
        text_features,
        fedwatch_summary_df=fw_df,
        reddit_posts_df=red_df,
        text_model_version=args.model_version,
        text_variant="masked",
        text_section=args.section,
        verify_cutoff=True,
    )
    exp_long.to_parquet(feat_dir / "expectations.parquet", index=False)
    event_wide.to_parquet(feat_dir / "event_wide.parquet", index=False)
    logger.info(
        "[Stage 0] 3층 expectations 저장 완료 (FedWatch=%s, Reddit=%s, info_cutoff 검증 통과)",
        fw_df is not None,
        red_df is not None,
    )

    # 6) 롤링 36M 베타(Vasicek 수축) + 과거 데이터 전용 6채널 민감도 + panel.parquet 구축
    betas_df = estimate_rolling_betas(
        events_std_df=events_std,
        constituents_daily_df=const_daily,
        benchmark_daily_df=idx_daily,
        constituent_summary_df=const_sum,
    )
    resp_col = TARGET_TO_RESPONSE_COL.get(args.target_ret, "post1_car_mkt_5d")
    resp_h = TARGET_TO_HORIZON_TDAYS.get(args.target_ret, 5)
    sens_df = estimate_channel_sensitivities(
        events_std_df=events_std,
        event_channel_surprises_df=event_wide,
        constituent_summary_df=const_sum,
        response_col=resp_col,
        response_horizon_tdays=resp_h,
        orthogonalize_past_to_mkt=True,
    )
    panel_df = build_research_panel(
        events_std_df=events_std,
        constituent_summary_df=const_sum,
        betas_df=betas_df,
        sens_df=sens_df,
        folds_df=events_std[["event_id", "cluster_id", "fold_id"]],
    )
    panel_df.to_parquet(panel_dir / "panel.parquet", index=False)
    logger.info(
        "[Stage 0] 최종 panel.parquet 저장 완료: %d rows, %d cols (beta_fomc 유효=%d, sens_rate 유효=%d)",
        len(panel_df),
        len(panel_df.columns),
        int(panel_df["beta_fomc"].notna().sum()),
        int(panel_df["sens_rate"].notna().sum()),
    )

    return {
        "n_events_total": int(len(events_std)),
        "n_events_dev": int(len(dev_ev)),
        "n_events_holdout": int(len(holdout_ev)),
        "n_clusters_dev": int(dev_ev["cluster_id"].nunique()),
        "n_sentences": int(len(sentences_df)),
        "n_paragraphs": int(len(paragraphs_df)),
        "n_panel_rows": int(len(panel_df)),
        "has_fedwatch": fw_df is not None,
        "has_reddit": red_df is not None,
        "has_llm_features": llm_feat_path.exists(),
        "external_speeches_added": n_external_added,
        "speech_universe_note": (
            f"총 이벤트 {len(events_std)}건 (연설/증언 합류={n_external_added}건)"
            if len(events_std) >= 1000
            else f"현재 이벤트 {len(events_std)}건; python3 collect_fed_speeches.py 실행 시 1,000건 이상 유니버스 자동 확장"
        ),
    }


def _load_benchmark_summary(data_dir: Path) -> pd.DataFrame:
    merged = data_dir / "features" / "benchmark_summary_all.parquet"
    if merged.exists():
        return pd.read_parquet(merged)
    return pd.read_parquet(data_dir / "processed" / "fomc_event_study" / "event_summary_benchmarks.parquet")


def _load_benchmark_window(data_dir: Path) -> pd.DataFrame | None:
    p = data_dir / "processed" / "fomc_event_study" / "event_window_benchmarks.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _build_dev_splits(dev_ev: pd.DataFrame, args: argparse.Namespace) -> list[Any]:
    if args.cv_mode == "expanding":
        return generate_purged_expanding_event_splits(
            dev_ev,
            min_train_events=args.min_train_events,
            max_horizon_tdays=args.max_horizon,
        )
    return generate_purged_walk_forward_splits(
        dev_ev,
        n_folds=args.n_folds,
        min_train_folds=1,
        max_horizon_tdays=args.max_horizon,
    )


def run_stage_1(args: argparse.Namespace) -> dict[str, Any]:
    """1단계(H1 측정): 사전 변동성 통제 후 텍스트 분산/불확실성이 사후 Parkinson 변동성을 예측하는가."""
    feat_dir = args.data_dir / "features"

    events_std = pd.read_parquet(feat_dir / "events.parquet")
    event_wide = pd.read_parquet(feat_dir / "event_wide.parquet")
    bench_sum = _load_benchmark_summary(args.data_dir)

    # 개발 구간만 사용 (홀드아웃 보호)
    dev_ids = set(events_std[~events_std["is_holdout"].astype(bool)]["event_id"].astype(str))
    ew = event_wide[event_wide["event_id"].isin(dev_ids)].copy()

    ndx = bench_sum[bench_sum["symbol"] == "NDX"].rename(columns={"event_id": "legacy_event_id"})
    df = ew.merge(
        ndx[["legacy_event_id", "pre_parkinson_5d", "pre_parkinson_20d", "parkinson_0", "parkinson_5", "gk_5"]],
        on="legacy_event_id",
        how="inner",
    )

    add_cols = ["agent_disp"]
    if df["unc_mkt"].notna().sum() >= 20:
        add_cols.append("unc_mkt")

    res_p5 = incremental_r2_ols(
        df,
        target_col="parkinson_5",
        base_cols=["pre_parkinson_5d", "pre_parkinson_20d"],
        add_cols=add_cols,
    )
    res_p0 = incremental_r2_ols(
        df,
        target_col="parkinson_0",
        base_cols=["pre_parkinson_5d", "pre_parkinson_20d"],
        add_cols=add_cols,
    )

    # PDF p.2~4: 결정일 기준 3중 사전기대(시장 unc_mkt + 소셜 attn_red/disp_red/Gap + 텍스트 agent_disp) 병렬 비교
    # (실거래 기준 Reddit 제외 vs 연구 상한선 Reddit 포함)
    dec_df = df[df["event_type"].isin(["STMT", "PRESSER"])].copy()
    three_layer_comparison: dict[str, Any] = {}
    if len(dec_df) >= 30 and dec_df["unc_mkt"].notna().sum() >= 30:
        # 1) 실거래 기준 (Reddit 제외: agent_disp + unc_mkt)
        three_layer_comparison["decision_days_no_reddit"] = incremental_r2_ols(
            dec_df,
            target_col="parkinson_5",
            base_cols=["pre_parkinson_5d", "pre_parkinson_20d"],
            add_cols=["agent_disp", "unc_mkt"],
        )
        # 2) 연구 상한선 (Reddit 포함: agent_disp + unc_mkt + attn_red + disp_red + Gap)
        if dec_df["exp_stance_red"].notna().sum() >= 30 and dec_df["exp_rate_mkt"].notna().sum() >= 30:
            z_red = (dec_df["exp_stance_red"] - dec_df["exp_stance_red"].mean()) / max(dec_df["exp_stance_red"].std(ddof=1), 1e-12)
            z_mkt = (dec_df["exp_rate_mkt"] - dec_df["exp_rate_mkt"].mean()) / max(dec_df["exp_rate_mkt"].std(ddof=1), 1e-12)
            dec_df["gap_red_mkt_in_dev"] = (z_red - z_mkt).abs()
            three_layer_comparison["decision_days_with_reddit_upper_bound"] = incremental_r2_ols(
                dec_df,
                target_col="parkinson_5",
                base_cols=["pre_parkinson_5d", "pre_parkinson_20d"],
                add_cols=["agent_disp", "unc_mkt", "attn_red", "disp_red", "gap_red_mkt_in_dev"],
            )

    # 일별 변동성 충격반응함수 (tau = 0..+10 + 단기 누적 [+1,+2]/[+1,+3]/[+1,+5], HAR-RV 로그 변동성 + BH-FDR)
    bench_win = _load_benchmark_window(args.data_dir)
    daily_irf: dict[str, Any] = {}
    if bench_win is not None and not bench_win.empty:
        dec_ew = ew[ew["event_type"].isin(["STMT", "PRESSER"])].copy()
        daily_irf["decision_days_log_har"] = daily_volatility_impulse_response(
            event_wide_df=dec_ew,
            benchmark_window_df=bench_win,
            benchmark_summary_df=bench_sum,
            add_cols=add_cols,
            use_log_vol=True,
        )
        daily_irf["decision_days_linear_har"] = daily_volatility_impulse_response(
            event_wide_df=dec_ew,
            benchmark_window_df=bench_win,
            benchmark_summary_df=bench_sum,
            add_cols=add_cols,
            use_log_vol=False,
        )
        daily_irf["all_core_events_log_har"] = daily_volatility_impulse_response(
            event_wide_df=ew,
            benchmark_window_df=bench_win,
            benchmark_summary_df=bench_sum,
            add_cols=["agent_disp"],
            use_log_vol=True,
        )

    out = {
        "stage": 1,
        "model_version": args.model_version,
        "variant": "masked",
        "predictors_tested": add_cols,
        "target_parkinson_5": res_p5,
        "target_parkinson_0": res_p0,
        "three_layer_decision_days": three_layer_comparison,
        "daily_volatility_impulse_response": daily_irf,
    }
    _write_json(args.reports_dir / "stage1_measurement.json", out)
    logger.info(
        "[Stage 1] H1 측정(NDX parkinson_5): base_R2=%.4f -> full_R2=%.4f (delta=%.4f, p=%.4f)",
        res_p5.get("r2_base") or 0.0,
        res_p5.get("r2_full") or 0.0,
        res_p5.get("delta_r2") or 0.0,
        res_p5.get("p_value_approx") or 1.0,
    )
    return out


def run_stage_2(args: argparse.Namespace) -> dict[str, Any]:
    """2단계(룩어헤드 검증): 베이스라인 호스레이스(LM vs Apel-Grimaldi vs LLM) + 익명화 델타(_raw vs _masked)."""
    feat_dir = args.data_dir / "features"

    events_std = pd.read_parquet(feat_dir / "events.parquet")
    tf = pd.read_parquet(feat_dir / "text_features.parquet")
    bench_sum = _load_benchmark_summary(args.data_dir)

    dev_ids = set(events_std[~events_std["is_holdout"].astype(bool)]["event_id"].astype(str))
    ndx = bench_sum[bench_sum["symbol"] == "NDX"].rename(columns={"event_id": "legacy_event_id"})

    horserace: list[dict[str, Any]] = []
    for model_ver in sorted(tf["model_version"].unique().tolist()):
        for variant in ("raw", "masked"):
            sub_tf = tf[
                (tf["model_version"] == model_ver)
                & (tf["variant"] == variant)
                & (tf["section"] == args.section)
                & (tf["event_id"].isin(dev_ids))
            ]
            if sub_tf.empty:
                continue
            df = sub_tf.merge(
                ndx[["legacy_event_id", "pre_parkinson_5d", "pre_parkinson_20d", "parkinson_5"]],
                on="legacy_event_id",
                how="inner",
            )
            reg = incremental_r2_ols(
                df,
                target_col="parkinson_5",
                base_cols=["pre_parkinson_5d", "pre_parkinson_20d"],
                add_cols=["agent_disp"],
            )
            horserace.append(
                {
                    "model_version": model_ver,
                    "variant": variant,
                    "section": args.section,
                    "n_obs": reg["n_obs"],
                    "delta_r2_parkinson_5": reg["delta_r2"],
                    "f_stat": reg["f_stat"],
                    "p_value": reg["p_value_approx"],
                }
            )

    # 모델별 익명화 델타 (_raw - _masked)
    hr_df = pd.DataFrame(horserace)
    deltas: dict[str, Any] = {}
    baseline_best = float(
        hr_df[hr_df["model_version"].isin(["lm_dict_v1", "apel_grimaldi_v1"])]["delta_r2_parkinson_5"].max()
    ) if not hr_df.empty else None

    for model_ver in sorted(hr_df["model_version"].unique().tolist()) if not hr_df.empty else []:
        raw_val = hr_df[(hr_df["model_version"] == model_ver) & (hr_df["variant"] == "raw")]["delta_r2_parkinson_5"]
        msk_val = hr_df[(hr_df["model_version"] == model_ver) & (hr_df["variant"] == "masked")]["delta_r2_parkinson_5"]
        if not raw_val.empty and not msk_val.empty:
            deltas[model_ver] = compute_anonymization_delta(
                float(raw_val.iloc[0]),
                float(msk_val.iloc[0]),
                baseline_score=baseline_best if model_ver not in ("lm_dict_v1", "apel_grimaldi_v1") else None,
            )

    out = {
        "stage": 2,
        "horserace": horserace,
        "anonymization_deltas": deltas,
    }
    _write_json(args.reports_dir / "stage2_lookahead_horserace.json", out)
    logger.info("[Stage 2] 베이스라인 호스레이스 & 익명화 델타 완료 (%d specs)", len(horserace))
    return out


def run_stage_3(args: argparse.Namespace) -> dict[str, Any]:
    """3단계(전략 C 주 엔진 + 지수 베타 타이밍 비교): Purged Expanding/WF (_masked vs _raw 대칭 비교)."""
    feat_dir = args.data_dir / "features"
    panel_dir = args.data_dir / "panel"

    events_std = pd.read_parquet(feat_dir / "events.parquet")
    tf = pd.read_parquet(feat_dir / "text_features.parquet")
    panel_df = pd.read_parquet(panel_dir / "panel.parquet")
    bench_sum = _load_benchmark_summary(args.data_dir)
    fw_path = args.data_dir / "processed" / "fedwatch" / "fedwatch_event_summary.parquet"
    fw_df = pd.read_parquet(fw_path) if fw_path.exists() else None

    dev_ev = events_std[~events_std["is_holdout"].astype(bool)].copy()
    splits = _build_dev_splits(dev_ev, args)
    registry = SpecRegistry(args.reports_dir / "spec_registry")

    resp_col = TARGET_TO_RESPONSE_COL.get(args.target_ret, "post1_car_mkt_5d")
    resp_h = TARGET_TO_HORIZON_TDAYS.get(args.target_ret, 5)
    # 대칭 민감도 재추정용 구성종목 응답 테이블 (panel_df에서 직접 추출)
    actual_resp_col = resp_col if resp_col in panel_df.columns else "ar_mkt_0"
    const_resp_df = (
        panel_df[["legacy_event_id", "ticker", actual_resp_col]]
        .rename(columns={"legacy_event_id": "event_id", "ticker": "symbol"})
        .drop_duplicates(["event_id", "symbol"])
    )
    sens_cols = list(CHANNEL_TO_SENS_COL.values())
    panel_base = panel_df.drop(columns=[c for c in sens_cols if c in panel_df.columns])

    results_by_variant: dict[str, Any] = {}
    masked_panel_sym: pd.DataFrame | None = None
    masked_ew: pd.DataFrame | None = None

    for variant in ("masked", "raw"):
        _, ew_var = build_three_layer_expectations(
            events_std,
            tf,
            fedwatch_summary_df=fw_df,
            reddit_posts_df=None,
            text_model_version=args.model_version,
            text_variant=variant,
            text_section=args.section,
            verify_cutoff=True,
        )
        # 각 variant(masked / raw)마다 동일한 직교화·타깃 시차로 대칭 민감도 추정
        sens_var = estimate_channel_sensitivities(
            events_std_df=events_std,
            event_channel_surprises_df=ew_var,
            constituent_summary_df=const_resp_df,
            response_col=actual_resp_col,
            response_horizon_tdays=resp_h,
            orthogonalize_past_to_mkt=True,
        )
        panel_var = panel_base.merge(sens_var, on=["event_id", "ticker"], how="left")
        if variant == "masked":
            masked_panel_sym = panel_var
            masked_ew = ew_var

        res = run_strategy_c(
            panel_df=panel_var,
            event_wide_df=ew_var,
            splits=splits,
            target_col=args.target_ret,
            include_reddit=False,
            model_version=args.model_version,
            variant=variant,
            section=args.section,
            registry=registry,
        )
        results_by_variant[variant] = {k: v for k, v in res.items() if k != "event_returns_df"}

    # 추가 진단 (masked 기준): 이벤트 유형 분리(결정일 vs 의사록) + 서프라이즈 상위 50% 필터링
    diagnostics: dict[str, Any] = {}
    if masked_panel_sym is not None and masked_ew is not None:
        for diag_name, etypes, min_q, ppy in (
            ("decision_days_only", ("STMT", "PRESSER"), 0.0, 8.0),
            ("minutes_only", ("MINUTES",), 0.0, 8.0),
            ("surprise_top50pct", None, 0.50, 8.0),
            ("decision_days_top50pct", ("STMT", "PRESSER"), 0.50, 4.0),
        ):
            d_res = run_strategy_c(
                panel_df=masked_panel_sym,
                event_wide_df=masked_ew,
                splits=splits,
                target_col=args.target_ret,
                event_types=etypes,
                min_surprise_quantile=min_q,
                include_reddit=False,
                model_version=args.model_version,
                variant="masked",
                section=args.section,
                registry=registry,
                periods_per_year=ppy,
            )
            diagnostics[diag_name] = {k: v for k, v in d_res.items() if k != "event_returns_df"}

        # 사용자 제안 비교 전략: 나스닥 지수 예측 + 종목 지수 베타 후행/타이밍 호스레이스
        diagnostics["index_and_beta_timing_all"] = run_strategy_c_index_comparison(
            panel_df=masked_panel_sym,
            event_wide_df=masked_ew,
            benchmark_summary_df=bench_sum,
            splits=splits,
            target_col=args.target_ret,
            event_types=None,
            model_version=args.model_version,
            variant="masked",
            registry=registry,
            periods_per_year=16.0,
        )
        diagnostics["index_and_beta_timing_decision_days"] = run_strategy_c_index_comparison(
            panel_df=masked_panel_sym,
            event_wide_df=masked_ew,
            benchmark_summary_df=bench_sum,
            splits=splits,
            target_col=args.target_ret,
            event_types=("STMT", "PRESSER"),
            model_version=args.model_version,
            variant="masked",
            registry=registry,
            periods_per_year=8.0,
        )

    # _raw vs _masked 전략 C 샤프 익명화 델타
    c_delta = None
    if (
        results_by_variant.get("raw", {}).get("status") == "ok"
        and results_by_variant.get("masked", {}).get("status") == "ok"
    ):
        c_delta = compute_anonymization_delta(
            float(results_by_variant["raw"]["net_sharpe_ann"]),
            float(results_by_variant["masked"]["net_sharpe_ann"]),
        )

    out = {
        "stage": 3,
        "strategy": "C_channel_cross_section",
        "cv_mode": args.cv_mode,
        "n_wf_splits": len(splits),
        "target_ret": args.target_ret,
        "sensitivity_response_col": actual_resp_col,
        "results": results_by_variant,
        "diagnostics_and_index_comparison": diagnostics,
        "strategy_c_anonymization_delta": c_delta,
        "total_specs_logged": registry.count_trials(),
    }
    _write_json(args.reports_dir / "stage3_strategy_c.json", out)
    logger.info(
        "[Stage 3] 전략 C(masked, %s) 완료: n_events=%s, avg_stocks=%.1f, gross_sh=%s, net_sh=%s, verdict=%s",
        args.cv_mode,
        results_by_variant.get("masked", {}).get("n_events"),
        results_by_variant.get("masked", {}).get("avg_active_stocks") or 0.0,
        results_by_variant.get("masked", {}).get("gross_sharpe_ann"),
        results_by_variant.get("masked", {}).get("net_sharpe_ann"),
        results_by_variant.get("masked", {}).get("cost_verdict"),
    )
    return out


def run_stage_4(args: argparse.Namespace) -> dict[str, Any]:
    """4단계: 전략 A(발표일 베타 프리미엄), 전략 D(의사록 잔차 이견도), 전략 B(시점 분리 룩어헤드 0 변동성)."""
    feat_dir = args.data_dir / "features"
    panel_dir = args.data_dir / "panel"

    events_std = pd.read_parquet(feat_dir / "events.parquet")
    event_wide = pd.read_parquet(feat_dir / "event_wide.parquet")
    panel_df = pd.read_parquet(panel_dir / "panel.parquet")
    bench_sum = _load_benchmark_summary(args.data_dir)
    bench_win = _load_benchmark_window(args.data_dir)

    dev_ev = events_std[~events_std["is_holdout"].astype(bool)].copy()
    dev_ids = set(dev_ev["event_id"].astype(str))
    splits = _build_dev_splits(dev_ev, args)
    registry = SpecRegistry(args.reports_dir / "spec_registry")

    res_a = run_strategy_a(
        panel_df=panel_df[panel_df["event_id"].isin(dev_ids)],
        event_wide_df=event_wide[event_wide["event_id"].isin(dev_ids)],
        target_col="ret_0",
        registry=registry,
    )
    res_d = run_strategy_d(
        events_std_df=dev_ev,
        event_wide_df=event_wide[event_wide["event_id"].isin(dev_ids)],
        benchmark_summary_df=bench_sum,
    )
    opt_path = args.data_dir / "options" / "fomc_straddles.parquet"
    opt_df = pd.read_parquet(opt_path) if opt_path.exists() else None
    dev_ew = event_wide[event_wide["event_id"].isin(dev_ids)]
    red_path = args.data_dir / "reddit" / "fomc_windows" / "_merged_reddit_posts.parquet"
    red_df = pd.read_parquet(red_path) if red_path.exists() else None
    fw_path = args.data_dir / "processed" / "fedwatch" / "fedwatch_event_summary.parquet"
    fw_df = pd.read_parquet(fw_path) if fw_path.exists() else None
    tf_all = pd.read_parquet(feat_dir / "text_features.parquet")

    # 전략 E (사전 기대 x 증폭/중립/반전 방향성 전략): masked + raw 대칭 비교 (Dev 결정일 전용)
    dec_dev_ev = dev_ev[dev_ev["event_type"].isin(["STMT", "PRESSER"])].copy()
    dec_splits = generate_purged_expanding_event_splits(
        dec_dev_ev,
        min_train_events=min(args.min_train_events, 24),
        max_horizon_tdays=5,
    )
    res_e_masked = run_strategy_e_regime(
        event_wide_df=dev_ew,
        benchmark_summary_df=bench_sum,
        splits=dec_splits,
        panel_df=panel_df[panel_df["event_id"].isin(dev_ids)],
        reddit_posts_df=red_df,
        target_col="ret_fwd_1",
        model_version=args.model_version,
        variant="masked",
        registry=registry,
    )
    _, ew_raw_all = build_three_layer_expectations(
        events_std,
        tf_all,
        fedwatch_summary_df=fw_df,
        reddit_posts_df=red_df,
        text_model_version=args.model_version,
        text_variant="raw",
        text_section=args.section,
        verify_cutoff=True,
    )
    res_e_raw = run_strategy_e_regime(
        event_wide_df=ew_raw_all[ew_raw_all["event_id"].isin(dev_ids)],
        benchmark_summary_df=bench_sum,
        splits=dec_splits,
        panel_df=panel_df[panel_df["event_id"].isin(dev_ids)],
        reddit_posts_df=red_df,
        target_col="ret_fwd_1",
        model_version=args.model_version,
        variant="raw",
        registry=None,
    )
    e_delta = None
    if (
        res_e_masked.get("status") == "ok"
        and res_e_raw.get("status") == "ok"
        and res_e_masked["results"]["E0_base_equal_50_50"].get("status") == "ok"
        and res_e_raw["results"]["E0_base_equal_50_50"].get("status") == "ok"
    ):
        e_delta = compute_anonymization_delta(
            float(res_e_raw["results"]["E0_base_equal_50_50"]["net_sharpe_ann"]),
            float(res_e_masked["results"]["E0_base_equal_50_50"]["net_sharpe_ann"]),
        )

    # 전략 B: 두 가지 엄격한 룩어헤드 0 모드로 분리 평가
    res_b_ex_ante_d0 = run_strategy_b(
        event_wide_df=dev_ew,
        benchmark_summary_df=bench_sum,
        benchmark_window_df=bench_win,
        splits=splits,
        options_straddle_df=opt_df,
        mode="ex_ante_pre_event",
        target_vol_col="parkinson_0",
        log_target=True,
        registry=registry,
    )
    res_b_post_d1 = run_strategy_b(
        event_wide_df=dev_ew,
        benchmark_summary_df=bench_sum,
        benchmark_window_df=bench_win,
        splits=splits,
        options_straddle_df=opt_df,
        mode="post_release_vol",
        target_vol_col="parkinson_p1",
        log_target=True,
        registry=registry,
    )
    res_b_post_2d = run_strategy_b(
        event_wide_df=dev_ew,
        benchmark_summary_df=bench_sum,
        benchmark_window_df=bench_win,
        splits=splits,
        options_straddle_df=opt_df,
        mode="post_release_vol",
        target_vol_col="post1_parkinson_2d",
        log_target=True,
        registry=registry,
    )

    def _clean_b(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k not in ("predictions_df", "trades_df")}

    out = {
        "stage": 4,
        "cv_mode": args.cv_mode,
        "strategy_a": {k: v for k, v in res_a.items() if k != "event_returns_df"},
        "strategy_d": {k: v for k, v in res_d.items() if k != "features_df"},
        "strategy_b": _clean_b(res_b_post_d1),
        "strategy_b_modes": {
            "ex_ante_pre_event_day0": _clean_b(res_b_ex_ante_d0),
            "post_release_vol_day1": _clean_b(res_b_post_d1),
            "post_release_vol_2d": _clean_b(res_b_post_2d),
        },
        "strategy_e_regime": {
            "masked": res_e_masked,
            "raw_base_only": (
                res_e_raw.get("results", {}).get("E0_base_equal_50_50")
                if isinstance(res_e_raw, dict)
                else None
            ),
            "anonymization_delta": e_delta,
        },
        "total_specs_logged": registry.count_trials(),
    }
    _write_json(args.reports_dir / "stage4_strategies_abd.json", out)
    logger.info(
        "[Stage 4] 완료: A(net_sharpe=%s), D(delta_r2=%s), B_pre_d0(log_r2=%s), B_post_d1(log_r2=%s)",
        res_a.get("net_sharpe_ann"),
        res_d.get("regression", {}).get("delta_r2") if isinstance(res_d.get("regression"), dict) else None,
        res_b_ex_ante_d0.get("oos_log_vol_r2"),
        res_b_post_d1.get("oos_log_vol_r2"),
    )
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    stages = sorted({int(x.strip()) for x in args.stages.split(",") if x.strip()})
    summary: dict[str, Any] = {"stages_executed": stages}

    if 0 in stages:
        summary["stage_0"] = run_stage_0(args)
    if 1 in stages:
        summary["stage_1"] = run_stage_1(args)
    if 2 in stages:
        summary["stage_2"] = run_stage_2(args)
    if 3 in stages:
        summary["stage_3"] = run_stage_3(args)
    if 4 in stages:
        summary["stage_4"] = run_stage_4(args)

    # 자동 중단 게이트 요약
    s1 = summary.get("stage_1", {}).get("target_parkinson_5", {})
    s3_m = summary.get("stage_3", {}).get("results", {}).get("masked", {})
    summary["gate_evaluation"] = evaluate_stage_gates(
        stage1_delta_r2=s1.get("delta_r2"),
        stage1_p_value=s1.get("p_value_approx"),
        stage3_dsr_z=s3_m.get("dsr_z"),
        stage3_net_mean_ret=s3_m.get("net_mean_ret"),
        stage3_fm_p_value=(s3_m.get("fama_macbeth") or {}).get("p_value"),
    )
    _write_json(args.reports_dir / "pipeline_summary.json", summary)
    logger.info("전체 파이프라인 요약 저장 -> %s", args.reports_dir / "pipeline_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
