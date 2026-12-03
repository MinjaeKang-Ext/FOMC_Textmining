"""Purged Walk-Forward CV, 통계 검정(Fama-MacBeth/DSR/부트스트랩/증분 R2) 및 스펙 레지스트리 패키지."""

from src.eval.purged_cv import (
    WalkForwardSplit,
    assign_overlap_clusters,
    assign_cluster_folds,
    generate_purged_walk_forward_splits,
    split_holdout_events,
)
from src.eval.spec_registry import SpecRegistry
from src.eval.statistics import (
    block_bootstrap_mean_sharpe,
    compute_anonymization_delta,
    deflated_sharpe_ratio,
    evaluate_stage_gates,
    fama_macbeth_two_pass,
    incremental_r2_ols,
)

__all__ = [
    "SpecRegistry",
    "WalkForwardSplit",
    "assign_cluster_folds",
    "assign_overlap_clusters",
    "block_bootstrap_mean_sharpe",
    "compute_anonymization_delta",
    "deflated_sharpe_ratio",
    "evaluate_stage_gates",
    "fama_macbeth_two_pass",
    "generate_purged_walk_forward_splits",
    "incremental_r2_ols",
    "split_holdout_events",
]
