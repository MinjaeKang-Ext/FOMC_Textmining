"""겹침 이벤트 클러스터 배정 및 Purged Walk-Forward CV 분할 모듈.

연구 설계서 p.11~12 (3층 방어 — López de Prado):
- FOMC 회의 -> 의사록 공개까지 약 15거래일. n=10이면 회의 +10일 창과 의사록 -10일 창이 겹침.
- 따라서 겹치는 이벤트 쌍은 반드시 같은 클러스터(`cluster_id`)와 같은 `fold_id`에 배정.
- 확장창 walk-forward에서 학습 말단과 테스트 시작 사이에 `embargo = max(n) + 1` 거래일 강제.
- LLM 컷오프 이후 홀드아웃 구간은 별도 분리해 마지막 최종 검증에만 사용.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardSplit:
    """단일 Purged Walk-Forward 분할의 학습/테스트 이벤트 ID 목록."""

    fold_id: int
    train_event_ids: tuple[str, ...]
    test_event_ids: tuple[str, ...]
    purged_event_ids: tuple[str, ...]
    embargo_tdays: int
    test_start_date: str
    test_end_date: str


def assign_overlap_clusters(
    events_df: pd.DataFrame,
    *,
    max_horizon_tdays: int = 10,
    tdays_col: str = "trading_day_idx",
) -> pd.DataFrame:
    """겹치는 이벤트 쌍(예: FOMC 회의 ↔ 3주 뒤 의사록)을 같은 `cluster_id`로 묶습니다.

    규칙 (연쇄 체이닝 방지 + 회의↔의사록 쌍 보존):
    - `linked_meeting_id`가 있는 경우: 동일 회의(`linked_meeting_id`)의 발표·의사록은 반드시 같은 클러스터로 묶고,
      서로 다른 회의 간에는 사후 타깃 창(`max_horizon_tdays`)이 직접 겹칠 때(`diff <= max_horizon_tdays`)만 병합.
    - `linked_meeting_id`가 없는 경우: 인접 이벤트 간 거래일 거리가 `<= 2 * max_horizon_tdays`이면 동일 클러스터.
    - fold 경계에서의 추가 사전-사후 겹침은 `generate_purged_walk_forward_splits`의 purging + embargo가 이중 차단.
    """
    ev = events_df.sort_values(["event_date", "event_id"]).reset_index(drop=True).copy()
    if ev.empty:
        ev["cluster_id"] = pd.Series(dtype=int)
        return ev

    has_linked = (
        "linked_meeting_id" in ev.columns
        and ev["linked_meeting_id"].fillna("").astype(str).str.strip().ne("").any()
    )
    use_tdays = tdays_col in ev.columns and ev[tdays_col].notna().all()

    cluster_ids = np.zeros(len(ev), dtype=int)
    cur_cluster = 0

    if has_linked:
        linked_vals = ev["linked_meeting_id"].fillna("").astype(str).tolist()
        if use_tdays:
            idxs = ev[tdays_col].astype(int).to_numpy()
            for i in range(1, len(ev)):
                same_meeting = bool(linked_vals[i]) and (linked_vals[i] == linked_vals[i - 1])
                direct_overlap = (idxs[i] - idxs[i - 1]) <= int(max_horizon_tdays)
                if not (same_meeting or direct_overlap):
                    cur_cluster += 1
                cluster_ids[i] = cur_cluster
        else:
            dates = pd.to_datetime(ev["event_date"]).to_numpy()
            cal_gap = int(np.ceil(max_horizon_tdays * 1.45))
            for i in range(1, len(ev)):
                same_meeting = bool(linked_vals[i]) and (linked_vals[i] == linked_vals[i - 1])
                delta_days = int((dates[i] - dates[i - 1]) / np.timedelta64(1, "D"))
                if not (same_meeting or delta_days <= cal_gap):
                    cur_cluster += 1
                cluster_ids[i] = cur_cluster
    else:
        overlap_gap = 2 * int(max_horizon_tdays)
        if use_tdays:
            idxs = ev[tdays_col].astype(int).to_numpy()
            for i in range(1, len(ev)):
                if (idxs[i] - idxs[i - 1]) > overlap_gap:
                    cur_cluster += 1
                cluster_ids[i] = cur_cluster
        else:
            dates = pd.to_datetime(ev["event_date"]).to_numpy()
            cal_gap = int(np.ceil(overlap_gap * 1.45))
            for i in range(1, len(ev)):
                delta_days = int((dates[i] - dates[i - 1]) / np.timedelta64(1, "D"))
                if delta_days > cal_gap:
                    cur_cluster += 1
                cluster_ids[i] = cur_cluster

    ev["cluster_id"] = cluster_ids
    return ev


def assign_cluster_folds(
    events_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    max_horizon_tdays: int = 10,
) -> pd.DataFrame:
    """겹침 클러스터 단위로 시간순 `fold_id` (0 .. n_folds-1)를 배정합니다.

    동일 클러스터에 속한 이벤트 쌍(예: 회의 + 의사록)은 절대로 서로 다른 fold로 갈라지지 않습니다.
    """
    ev = (
        events_df.copy()
        if "cluster_id" in events_df.columns
        else assign_overlap_clusters(events_df, max_horizon_tdays=max_horizon_tdays)
    )
    if ev.empty:
        ev["fold_id"] = pd.Series(dtype=int)
        return ev

    unique_clusters = sorted(ev["cluster_id"].unique().tolist())
    n_c = len(unique_clusters)
    k = max(1, min(int(n_folds), n_c))

    # 클러스터를 시간순으로 균등 분할
    cluster_to_fold: dict[int, int] = {}
    for pos, cid in enumerate(unique_clusters):
        fold = min(k - 1, int(pos * k // n_c))
        cluster_to_fold[int(cid)] = fold

    ev["fold_id"] = ev["cluster_id"].map(cluster_to_fold).astype(int)
    return ev


def generate_purged_walk_forward_splits(
    events_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    min_train_folds: int = 1,
    max_horizon_tdays: int = 10,
    embargo_tdays: int | None = None,
    tdays_col: str = "trading_day_idx",
) -> list[WalkForwardSplit]:
    """확장창 Purged Walk-Forward 분할(클러스터 단위 fold + purging + embargo = max(n) + 1)을 생성합니다."""
    embargo = int(max_horizon_tdays) + 1 if embargo_tdays is None else int(embargo_tdays)
    ev = (
        events_df.copy()
        if ("cluster_id" in events_df.columns and "fold_id" in events_df.columns)
        else assign_cluster_folds(events_df, n_folds=n_folds, max_horizon_tdays=max_horizon_tdays)
    )
    if ev.empty:
        return []

    use_tdays = tdays_col in ev.columns and ev[tdays_col].notna().all()
    folds = sorted(ev["fold_id"].unique().tolist())
    splits: list[WalkForwardSplit] = []

    for test_fold in folds:
        if test_fold < min_train_folds:
            continue
        test_df = ev[ev["fold_id"] == test_fold]
        cand_train = ev[ev["fold_id"] < test_fold]
        if test_df.empty or cand_train.empty:
            continue

        # Purging + Embargo:
        # 테스트 첫 이벤트 t_test_min의 사전 윈도우 시작은 (t_test_min - max_horizon_tdays)
        # 학습 이벤트 t_tr의 사후 윈도우 종료는 (t_tr + max_horizon_tdays)
        # 겹침 방지 + embargo 확보: t_tr + max_horizon_tdays + embargo < t_test_min
        # 즉 t_tr < t_test_min - (max_horizon_tdays + embargo)
        purge_margin = int(max_horizon_tdays) + embargo

        if use_tdays:
            t_test_min = int(test_df[tdays_col].min())
            keep_mask = cand_train[tdays_col].astype(int) < (t_test_min - purge_margin)
        else:
            d_test_min = pd.to_datetime(test_df["event_date"]).min()
            cal_margin = int(np.ceil(purge_margin * 1.45))
            keep_mask = pd.to_datetime(cand_train["event_date"]) < (
                d_test_min - pd.Timedelta(days=cal_margin)
            )

        train_kept = cand_train[keep_mask]
        train_purged = cand_train[~keep_mask]
        if train_kept.empty:
            continue

        splits.append(
            WalkForwardSplit(
                fold_id=int(test_fold),
                train_event_ids=tuple(train_kept["event_id"].astype(str).tolist()),
                test_event_ids=tuple(test_df["event_id"].astype(str).tolist()),
                purged_event_ids=tuple(train_purged["event_id"].astype(str).tolist()),
                embargo_tdays=embargo,
                test_start_date=str(test_df["event_date"].min()),
                test_end_date=str(test_df["event_date"].max()),
            )
        )
    return splits


def generate_purged_expanding_event_splits(
    events_df: pd.DataFrame,
    *,
    min_train_events: int = 24,
    max_horizon_tdays: int = 10,
    embargo_tdays: int | None = None,
    tdays_col: str = "trading_day_idx",
) -> list[WalkForwardSplit]:
    """이벤트 단위 확장창 Purged Expanding Window 분할을 생성합니다.

    블록형 k-fold 경계의 자의성을 제거하고, 매 테스트 이벤트 t에 대해
    `trading_day_idx(train) < trading_day_idx(t) - (max_horizon_tdays + embargo)`를
    만족하는 과거 이벤트 전체로 학습합니다.
    """
    embargo = int(max_horizon_tdays) + 1 if embargo_tdays is None else int(embargo_tdays)
    purge_margin = int(max_horizon_tdays) + embargo

    ev = events_df.sort_values(["event_date", "event_id"]).reset_index(drop=True).copy()
    if ev.empty:
        return []

    use_tdays = tdays_col in ev.columns and ev[tdays_col].notna().all()
    if use_tdays:
        t_vals = ev[tdays_col].astype(int).to_numpy()
    else:
        d_vals = pd.to_datetime(ev["event_date"]).to_numpy()
        cal_margin = int(np.ceil(purge_margin * 1.45))

    eids = ev["event_id"].astype(str).tolist()
    dates = ev["event_date"].astype(str).tolist()
    fold_ids = (
        ev["fold_id"].astype(int).tolist()
        if "fold_id" in ev.columns and ev["fold_id"].notna().all()
        else list(range(len(ev)))
    )

    splits: list[WalkForwardSplit] = []
    for i in range(len(ev)):
        if i < min_train_events:
            continue
        if use_tdays:
            keep_mask = t_vals[:i] < (t_vals[i] - purge_margin)
        else:
            delta_days = ((d_vals[i] - d_vals[:i]) / np.timedelta64(1, "D")).astype(float)
            keep_mask = delta_days > float(cal_margin)

        if int(keep_mask.sum()) < min_train_events:
            continue

        tr_ids = tuple(eids[j] for j in range(i) if keep_mask[j])
        purged_ids = tuple(eids[j] for j in range(i) if not keep_mask[j])
        splits.append(
            WalkForwardSplit(
                fold_id=int(fold_ids[i]),
                train_event_ids=tr_ids,
                test_event_ids=(eids[i],),
                purged_event_ids=purged_ids,
                embargo_tdays=embargo,
                test_start_date=dates[i],
                test_end_date=dates[i],
            )
        )
    return splits


def split_holdout_events(
    events_df: pd.DataFrame,
    *,
    llm_cutoff_date: str = "2026-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """4층 방어: LLM 지식 컷오프 이후 홀드아웃 구간을 연구 개발 구간에서 엄격히 분리합니다."""
    ev = events_df.copy()
    is_holdout = ev["event_date"].astype(str) >= str(llm_cutoff_date)
    dev_df = ev[~is_holdout].reset_index(drop=True)
    holdout_df = ev[is_holdout].reset_index(drop=True)
    return dev_df, holdout_df
