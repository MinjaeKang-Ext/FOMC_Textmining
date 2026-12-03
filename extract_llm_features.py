#!/usr/bin/env python3
"""로컬 Ollama 오픈웨이트 LLM 기반 FOMC 텍스트 피처 배치 추출기.

연구 설계서 룩어헤드 4층 방어 및 재현성 고정 조건 준수:
- `temperature = 0.0` + 고정 `seed` + 로컬 모델 가중치 해시(`model_version`) 고정
- 서술적 전용 프롬프트(`prompts/ollama_chunk_extract_v1.txt`, `prompts/agent_dispersion_v1.txt`)만 사용
- `_raw` / `_masked` 2변종 동시 추출 및 보존 (Glasserman & Lin 2023 익명화 델타)
- 이벤트×변종×섹션 단위 JSONL 체크포인트 저장으로 중단 후 자동 이어받기 지원
- 산출물: `data/features/llm_text_features.parquet` (`run_research_pipeline.py` 자동 합류 스키마)

사용 예시:
  # 0) 작업량/예상 소요시간만 사전 확인 (API 호출 없음)
  python3 extract_llm_features.py --scope core --dry-run

  # 1) 파일럿 추출 (2011~2026 전 구간 층화 24건, 결정론 검증 포함)
  python3 extract_llm_features.py --scope pilot --verify-determinism

  # 2) 핵심 FOMC 251건 전량 추출 (STMT + PRESSER + MINUTES)
  python3 extract_llm_features.py --scope core

  # 3) 연설·증언 포함 전체 1,431건 확장 (체크포인트 자동 이어받기)
  python3 extract_llm_features.py --scope all --agent-personas 0
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import PROJECT_ROOT
from src.label.baselines import CHANNELS, compute_l4_quantifier_metrics
from src.label.llm_runner import (
    DEFAULT_AGENT_PERSONAS,
    LLMRunConfig,
    PromptRegistry,
    call_llm_json,
    compute_agent_dispersion,
    get_ollama_model_digest,
    make_pinned_ollama_version,
)
from src.label.preprocess import mask_text

logger = logging.getLogger(__name__)

CORE_EVENT_TYPES: tuple[str, ...] = ("STMT", "PRESSER", "MINUTES")

TEXT_FEATURES_COLUMNS: tuple[str, ...] = (
    "event_id",
    "legacy_event_id",
    "event_type",
    "event_date",
    "variant",
    "section",
    "hawk_l1",
    "hawk_l2",
    "ch_rate_path",
    "ch_growth",
    "ch_inflation",
    "ch_liquidity",
    "ch_dollar",
    "ch_fin_stability",
    "disagree_l3",
    "qshare_l4",
    "agent_disp",
    "n_sent",
    "model_version",
    "seed_n",
)


def pack_paragraphs_into_chunks(
    paragraphs: Sequence[str],
    *,
    max_chars: int = 4500,
    max_chunks: int = 8,
) -> list[str]:
    """문단 리스트를 문장 경계를 보존하면서 max_chars 이하 청크로 묶고, 긴 문서는 균등 샘플링합니다."""
    cleaned = [str(p).strip() for p in paragraphs if str(p or "").strip()]
    if not cleaned:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0

    for para in cleaned:
        if len(para) > max_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf = []
                cur_len = 0
            # 단일 문단이 max_chars를 넘으면 고정 폭으로 안전 분할
            for i in range(0, len(para), max_chars):
                part = para[i : i + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        add_len = len(para) + (2 if buf else 0)
        if buf and cur_len + add_len > max_chars:
            chunks.append("\n\n".join(buf))
            buf = [para]
            cur_len = len(para)
        else:
            buf.append(para)
            cur_len += add_len

    if buf:
        chunks.append("\n\n".join(buf))

    if max_chunks > 0 and len(chunks) > max_chunks:
        indices = sorted({int(round(x)) for x in np.linspace(0, len(chunks) - 1, max_chunks)})
        chunks = [chunks[i] for i in indices]

    return chunks


def build_condensed_excerpt(chunks: Sequence[str], *, max_chars: int = 3600) -> str:
    """다중 페르소나 `agent_disp` 평가용으로 문서 초·중·후반을 균형 있게 대표하는 발췌본을 만듭니다."""
    if not chunks:
        return ""
    if len(chunks) == 1:
        return chunks[0][:max_chars]
    if len(chunks) == 2:
        half = max_chars // 2
        return f"{chunks[0][:half]}\n\n[...]\n\n{chunks[1][:half]}"
    third = max_chars // 3
    mid = len(chunks) // 2
    return f"{chunks[0][:third]}\n\n[...]\n\n{chunks[mid][:third]}\n\n[...]\n\n{chunks[-1][:third]}"


def _clamp(val: Any, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return float(max(lo, min(hi, f)))
    except (TypeError, ValueError):
        return default


def parse_chunk_response(raw_obj: dict[str, Any]) -> dict[str, Any]:
    """LLM JSON 응답을 안전하게 정규화·클램핑합니다."""
    l2 = _clamp(raw_obj.get("l2_score", 0.0), -1.0, 1.0, default=0.0)

    raw_l1 = raw_obj.get("l1_label", None)
    try:
        l1 = int(raw_l1)
        if l1 not in (0, 1, 2):
            raise ValueError
    except (TypeError, ValueError):
        if l2 >= 0.15:
            l1 = 1
        elif l2 <= -0.15:
            l1 = 0
        else:
            l1 = 2

    raw_ch = raw_obj.get("channels", {})
    if not isinstance(raw_ch, dict):
        raw_ch = {}
    channels = {
        c: _clamp(raw_ch.get(c, raw_obj.get(f"ch_{c}", 0.0)), -1.0, 1.0, default=0.0)
        for c in CHANNELS
    }

    disagree = _clamp(raw_obj.get("disagree_l3", 0.0), 0.0, 1.0, default=0.0)
    raw_q = raw_obj.get("qshare_l4", None)
    qshare: float | None = None
    if raw_q is not None and str(raw_q).strip().lower() not in ("", "null", "none", "nan"):
        qshare = _clamp(raw_q, 0.0, 1.0, default=0.0)

    return {
        "l1_label": l1,
        "l2_score": l2,
        "channels": channels,
        "disagree_l3": disagree,
        "qshare_l4": qshare,
    }


def compute_panel_agent_dispersion(
    text: str,
    registry: PromptRegistry,
    config: LLMRunConfig,
    *,
    personas: Sequence[tuple[str, str]],
    custom_fn: Callable[[str, LLMRunConfig, int], str] | None = None,
) -> dict[str, Any]:
    """단일 LLM 호출로 다중 해석 성향 페르소나 점수를 동시 산출해 M1 prefill 비용을 절감합니다."""
    persona_list = "\n".join(f"- {aid}: {desc}" for aid, desc in personas)
    prompt, _ = registry.render(
        "agent_dispersion_panel_v1.txt",
        n_agents=len(personas),
        persona_list=persona_list,
        text=text,
    )
    per_agent: dict[str, list[float]] = {aid: [] for aid, _ in personas}
    for s_off in range(config.seed_n):
        raw = call_llm_json(
            prompt,
            config,
            seed=config.base_seed + 900 + s_off,
            custom_fn=custom_fn,
        )
        scores_obj = raw.get("scores", raw) if isinstance(raw, dict) else {}
        if not isinstance(scores_obj, dict):
            continue
        for aid, _ in personas:
            if aid in scores_obj:
                per_agent[aid].append(_clamp(scores_obj[aid], -1.0, 1.0, default=0.0))

    vals = [float(np.mean(vs)) for vs in per_agent.values() if vs]
    arr = np.array(vals, dtype=np.float64)
    disp = float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0
    if disp < 1e-12:
        disp = 0.0
    return {
        "agent_mean": float(np.mean(arr)) if len(arr) else np.nan,
        "agent_disp": disp,
        "n_agents": len(arr),
    }


def extract_single_document(
    *,
    event_id: str,
    legacy_event_id: str,
    event_type: str,
    event_date: str,
    variant: str,
    section: str,
    paragraphs: Sequence[str],
    n_sent: int,
    registry: PromptRegistry,
    config: LLMRunConfig,
    model_version_tag: str,
    chunk_chars: int = 3200,
    max_chunks: int = 3,
    agent_personas: int = 5,
    agent_mode: str = "panel",
    custom_fn: Callable[[str, LLMRunConfig, int], str] | None = None,
) -> dict[str, Any]:
    """단일 (event_id, variant, section) 문서에서 표준 `text_features` 1행을 추출합니다."""
    chunks = pack_paragraphs_into_chunks(paragraphs, max_chars=chunk_chars, max_chunks=max_chunks)
    if not chunks:
        return {
            "event_id": event_id,
            "legacy_event_id": legacy_event_id,
            "event_type": event_type,
            "event_date": event_date,
            "variant": variant,
            "section": section,
            "hawk_l1": np.nan,
            "hawk_l2": np.nan,
            **{f"ch_{c}": np.nan for c in CHANNELS},
            "disagree_l3": np.nan,
            "qshare_l4": np.nan,
            "agent_disp": np.nan,
            "n_sent": int(n_sent),
            "model_version": model_version_tag,
            "seed_n": int(config.seed_n),
        }

    l1_labels: list[int] = []
    l2_scores: list[float] = []
    ch_accum: dict[str, list[float]] = {c: [] for c in CHANNELS}
    disagree_vals: list[float] = []
    qshare_vals: list[float] = []

    for c_idx, chunk_text in enumerate(chunks):
        prompt, _ = registry.render(
            "ollama_chunk_extract_v1.txt",
            event_type=event_type,
            text=chunk_text,
        )
        seed_l1: list[int] = []
        seed_l2: list[float] = []
        seed_ch: dict[str, list[float]] = {c: [] for c in CHANNELS}
        seed_dis: list[float] = []
        seed_q: list[float] = []

        for s_off in range(config.seed_n):
            seed = config.base_seed + c_idx * 10 + s_off
            parsed = _call_with_retry(prompt, config, seed=seed, custom_fn=custom_fn)
            if parsed is None:
                continue
            seed_l1.append(parsed["l1_label"])
            seed_l2.append(parsed["l2_score"])
            for c in CHANNELS:
                seed_ch[c].append(parsed["channels"][c])
            seed_dis.append(parsed["disagree_l3"])
            if parsed["qshare_l4"] is not None:
                seed_q.append(parsed["qshare_l4"])

        if not seed_l2:
            continue

        mean_l2 = float(np.mean(seed_l2))
        # 다수결 L1 (동률 시 mean_l2 부호 기준)
        n_h = sum(1 for x in seed_l1 if x == 1)
        n_d = sum(1 for x in seed_l1 if x == 0)
        n_n = sum(1 for x in seed_l1 if x == 2)
        if n_h > n_d and n_h >= n_n:
            agg_l1 = 1
        elif n_d > n_h and n_d >= n_n:
            agg_l1 = 0
        else:
            agg_l1 = 1 if mean_l2 >= 0.15 else (0 if mean_l2 <= -0.15 else 2)

        l1_labels.append(agg_l1)
        l2_scores.append(mean_l2)
        for c in CHANNELS:
            val = float(np.mean(seed_ch[c]))
            if abs(val) > 1e-9:
                ch_accum[c].append(val)
        disagree_vals.append(float(np.mean(seed_dis)))
        if seed_q:
            qshare_vals.append(float(np.mean(seed_q)))

    n_ok = len(l2_scores)
    if n_ok == 0:
        hawk_l1 = np.nan
        hawk_l2 = np.nan
    else:
        n_hawk = sum(1 for x in l1_labels if x == 1)
        n_dove = sum(1 for x in l1_labels if x == 0)
        hawk_l1 = float((n_hawk - n_dove) / n_ok)
        hawk_l2 = float(np.mean(l2_scores))

    ch_out = {
        f"ch_{c}": (float(np.mean(ch_accum[c])) if ch_accum[c] else 0.0)
        for c in CHANNELS
    }

    if event_type == "MINUTES":
        disagree_l3 = float(np.mean(disagree_vals)) if disagree_vals else np.nan
        if qshare_vals:
            qshare_l4 = float(np.mean(qshare_vals))
        else:
            qshare_l4 = float(compute_l4_quantifier_metrics(list(paragraphs))["qshare_l4"])
    else:
        disagree_l3 = np.nan
        qshare_l4 = np.nan

    # ECB (2025) 다중 해석 성향 에이전트 분산 (panel=단일 호출 5배 고속 / separate=개별 호출 / none=청크 분산)
    if agent_mode != "none" and agent_personas >= 2:
        personas = DEFAULT_AGENT_PERSONAS[: min(agent_personas, len(DEFAULT_AGENT_PERSONAS))]
        excerpt = build_condensed_excerpt(chunks, max_chars=3200)
        try:
            if agent_mode == "panel":
                disp_res = compute_panel_agent_dispersion(
                    excerpt,
                    registry,
                    config,
                    personas=personas,
                    custom_fn=custom_fn,
                )
            else:
                disp_res = compute_agent_dispersion(
                    excerpt,
                    registry,
                    config,
                    personas=personas,
                    custom_fn=custom_fn,
                )
            agent_disp = float(disp_res["agent_disp"])
        except Exception as exc:
            logger.warning("agent_disp 계산 실패(%s/%s/%s), 청크 분산 대체: %s", event_id, variant, section, exc)
            agent_disp = float(np.var(l2_scores, ddof=1)) if n_ok > 1 else 0.0
    else:
        agent_disp = float(np.var(l2_scores, ddof=1)) if n_ok > 1 else 0.0
    if np.isfinite(agent_disp) and agent_disp < 1e-12:
        agent_disp = 0.0

    return {
        "event_id": event_id,
        "legacy_event_id": legacy_event_id,
        "event_type": event_type,
        "event_date": event_date,
        "variant": variant,
        "section": section,
        "hawk_l1": hawk_l1,
        "hawk_l2": hawk_l2,
        **ch_out,
        "disagree_l3": disagree_l3,
        "qshare_l4": qshare_l4,
        "agent_disp": agent_disp,
        "n_sent": int(n_sent),
        "model_version": model_version_tag,
        "seed_n": int(config.seed_n),
    }


def _call_with_retry(
    prompt: str,
    config: LLMRunConfig,
    *,
    seed: int,
    custom_fn: Callable[[str, LLMRunConfig, int], str] | None = None,
    max_retries: int = 2,
) -> dict[str, Any] | None:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            raw = call_llm_json(prompt, config, seed=seed, custom_fn=custom_fn)
            return parse_chunk_response(raw)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(0.5)
    logger.warning("청크 추출 실패(seed=%d): %s", seed, last_err)
    return None


def select_target_sections(
    sections_df: pd.DataFrame,
    *,
    scope: str = "core",
    event_types: Sequence[str] | None = None,
    sections: Sequence[str] = ("all",),
    max_events: int | None = None,
    pilot_size: int = 24,
) -> pd.DataFrame:
    """scope 및 필터 옵션에 따라 추출 대상 (event_id, section) 목록을 선별합니다."""
    df = sections_df.copy()
    df["section"] = df["section"].astype(str)
    df["event_type"] = df["event_type"].astype(str)
    df["event_date"] = df["event_date"].astype(str)

    if event_types:
        allowed = {t.strip().upper() for t in event_types if t.strip()}
        df = df[df["event_type"].isin(allowed)]
    elif scope in ("pilot", "core"):
        df = df[df["event_type"].isin(CORE_EVENT_TYPES)]

    if sections:
        sec_set = {s.strip().lower() for s in sections if s.strip()}
        df = df[df["section"].str.lower().isin(sec_set)]

    df = df.sort_values(["event_date", "event_id", "section"]).reset_index(drop=True)

    if scope == "pilot" and not max_events:
        # 2011~2026 전 구간(dev + holdout 모두 포함)에서 이벤트 유형별 균등 층화 추출
        unique_ev = df[["event_id", "event_date", "event_type"]].drop_duplicates().sort_values(["event_date", "event_id"])
        if len(unique_ev) > pilot_size:
            idxs = sorted({int(round(x)) for x in np.linspace(0, len(unique_ev) - 1, pilot_size)})
            chosen_ids = set(unique_ev.iloc[idxs]["event_id"].astype(str))
            df = df[df["event_id"].astype(str).isin(chosen_ids)].reset_index(drop=True)

    if max_events is not None and max_events > 0:
        unique_ids = df["event_id"].astype(str).drop_duplicates().tolist()[:max_events]
        df = df[df["event_id"].astype(str).isin(set(unique_ids))].reset_index(drop=True)

    return df


def load_checkpoint(checkpoint_path: Path, model_version_tag: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    """JSONL 체크포인트에서 해당 `model_version`의 완료된 행을 로드합니다."""
    done: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return done
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(row.get("model_version", "")) != model_version_tag:
                continue
            key = (str(row["event_id"]), str(row["variant"]), str(row["section"]))
            done[key] = row
    return done


def append_checkpoint_row(checkpoint_path: Path, row: dict[str, Any]) -> None:
    """완료된 1행을 JSONL 체크포인트에 즉시 기록합니다 (NaN -> null 안전 직렬화)."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    clean_row = {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in row.items()
    }
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(clean_row, ensure_ascii=False) + "\n")
        fh.flush()


def write_llm_features_parquet(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    model_version_tag: str,
    merge_existing: bool = True,
) -> pd.DataFrame:
    """추출 결과를 표준 `text_features` 스키마 Parquet로 저장합니다."""
    new_df = pd.DataFrame(rows)
    for col in TEXT_FEATURES_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_df = new_df[list(TEXT_FEATURES_COLUMNS)].copy()

    # 표준 dtype 강제
    str_cols = ("event_id", "legacy_event_id", "event_type", "event_date", "variant", "section", "model_version")
    int_cols = ("n_sent", "seed_n")
    float_cols = tuple(c for c in TEXT_FEATURES_COLUMNS if c not in str_cols and c not in int_cols)

    for c in str_cols:
        new_df[c] = new_df[c].astype(str)
    for c in int_cols:
        new_df[c] = pd.to_numeric(new_df[c], errors="coerce").fillna(0).astype("int64")
    for c in float_cols:
        new_df[c] = pd.to_numeric(new_df[c], errors="coerce").astype("float64")

    if merge_existing and output_path.exists():
        old_df = pd.read_parquet(output_path)
        old_other = old_df[old_df["model_version"].astype(str) != model_version_tag]
        if not old_other.empty:
            new_df = pd.concat([old_other, new_df], ignore_index=True)

    new_df = (
        new_df.drop_duplicates(subset=["event_id", "variant", "section", "model_version"], keep="last")
        .sort_values(["event_date", "event_id", "model_version", "variant", "section"])
        .reset_index(drop=True)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_parquet(output_path, index=False)
    return new_df


def verify_ollama_determinism(config: LLMRunConfig, registry: PromptRegistry) -> bool:
    """실행 전 동일 입력 2회 호출로 100% 결정론적 출력을 검증합니다."""
    sample_text = (
        "Inflation remains somewhat elevated relative to the Committee's 2 percent longer-run objective. "
        "Most participants judged that maintaining a restrictive policy stance is appropriate, "
        "although a few participants noted downside risks to employment."
    )
    prompt, _ = registry.render(
        "ollama_chunk_extract_v1.txt",
        event_type="MINUTES",
        text=sample_text,
    )
    r1 = call_llm_json(prompt, config, seed=config.base_seed)
    r2 = call_llm_json(prompt, config, seed=config.base_seed)
    same = json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    logger.info("결정론 검증 결과: %s | 응답=%s", "PASS (100% 동일)" if same else "DIFF", json.dumps(r1))
    return same


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="로컬 Ollama 오픈웨이트 LLM 기반 FOMC 텍스트 피처 추출기",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="qwen2.5:7b-instruct", help="Ollama 모델명")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama 로컬 서버 URL")
    parser.add_argument(
        "--scope",
        default="pilot",
        choices=["pilot", "core", "all"],
        help="추출 범위 (pilot=전기간 층화 24건, core=FOMC 핵심 251건, all=연설 포함 전체 1,431건)",
    )
    parser.add_argument("--pilot-size", type=int, default=24, help="--scope pilot 시 선택할 이벤트 수")
    parser.add_argument("--event-types", default="", help="명시적 이벤트 유형 필터 (예: STMT,PRESSER,MINUTES)")
    parser.add_argument("--sections", default="all", help="추출할 섹션 목록 (쉼표 구분: all,opening,qa)")
    parser.add_argument("--variants", default="raw,masked", help="추출할 텍스트 변종 (기본 raw,masked 동시 추출)")
    parser.add_argument("--max-events", type=int, default=None, help="상위 N개 이벤트만 제한 실행 (테스트용)")
    parser.add_argument("--chunk-chars", type=int, default=3200, help="청크당 최대 문자 수")
    parser.add_argument("--max-chunks", type=int, default=3, help="문서당 최대 청크 수 (0=무제한)")
    parser.add_argument(
        "--agent-personas",
        type=int,
        default=5,
        help="ECB 다중 페르소나 에이전트 수 (0=청크 분산으로 대체, 2~10=다중 에이전트 호출)",
    )
    parser.add_argument(
        "--agent-mode",
        default="panel",
        choices=["panel", "separate", "none"],
        help="agent_disp 계산 모드 (panel=단일 호출 5배 고속, separate=페르소나별 개별 호출, none=청크 분산)",
    )
    parser.add_argument("--seed-n", type=int, default=1, help="청크당 반복 시드 수 (로컬 temp=0은 1 권장)")
    parser.add_argument("--base-seed", type=int, default=42, help="고정 시작 시드")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Ollama 컨텍스트 윈도우 토큰 수")
    parser.add_argument("--keep-alive", default="30m", help="모델 RAM 유지 시간")
    parser.add_argument("--timeout", type=float, default=120.0, help="요청 타임아웃(초)")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data", help="데이터 루트 경로")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "interim" / "llm_extraction_checkpoint.jsonl",
        help="중단 이어받기용 JSONL 체크포인트 경로",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "llm_text_features.parquet",
        help="최종 출력 Parquet 경로 (`run_research_pipeline.py` 자동 합류 대상)",
    )
    parser.add_argument("--no-merge-existing", action="store_true", help="기존 타 모델 결과를 유지하지 않고 덮어쓰기")
    parser.add_argument("--verify-determinism", action="store_true", help="실행 전 동일 입력 2회 호출 결정론 검증")
    parser.add_argument("--dry-run", action="store_true", help="Ollama 호출 없이 작업량과 예상 소요시간만 출력")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    interim_dir = args.data_dir / "interim"
    sections_df = pd.read_parquet(interim_dir / "sections.parquet")
    paragraphs_df = pd.read_parquet(interim_dir / "paragraphs.parquet")
    sentences_df = pd.read_parquet(interim_dir / "sentences.parquet")

    event_types = [x.strip() for x in args.event_types.split(",") if x.strip()] if args.event_types else None
    sections_filter = [x.strip() for x in args.sections.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    target_df = select_target_sections(
        sections_df,
        scope=args.scope,
        event_types=event_types,
        sections=sections_filter,
        max_events=args.max_events,
        pilot_size=args.pilot_size,
    )

    # (event_id, section)별 문단 및 문장 수 인덱싱
    para_map: dict[tuple[str, str], pd.DataFrame] = {
        (str(k[0]), str(k[1])): g
        for k, g in paragraphs_df.groupby(["event_id", "section"], sort=False)
    }
    sent_counts: dict[tuple[str, str], int] = {
        (str(k[0]), str(k[1])): int(cnt)
        for k, cnt in sentences_df.groupby(["event_id", "section"], sort=False).size().items()
    }

    digest = None
    if not args.dry_run:
        digest = get_ollama_model_digest(args.model, base_url=args.ollama_url)
    else:
        try:
            digest = get_ollama_model_digest(args.model, base_url=args.ollama_url, timeout_sec=3.0)
        except Exception:
            digest = None
    model_version_tag = make_pinned_ollama_version(args.model, digest)

    done_map = load_checkpoint(args.checkpoint_path, model_version_tag)

    # 전체 작업 단위 및 청크 수 계산
    tasks: list[tuple[Any, str, list[str], int]] = []
    total_chunks = 0
    for row in target_df.itertuples(index=False):
        ev_id = str(row.event_id)
        sec = str(row.section)
        p_grp = para_map.get((ev_id, sec))
        n_sent = sent_counts.get((ev_id, sec), 0)
        for variant in variants:
            if (ev_id, variant, sec) in done_map:
                continue
            if p_grp is not None and not p_grp.empty:
                col = "text_raw" if variant == "raw" else "text_masked"
                p_list = p_grp[col].fillna("").astype(str).tolist()
            else:
                raw_txt = str(row.text or "")
                p_list = [raw_txt if variant == "raw" else mask_text(raw_txt)]
            chunks = pack_paragraphs_into_chunks(p_list, max_chars=args.chunk_chars, max_chunks=args.max_chunks)
            total_chunks += len(chunks)
            tasks.append((row, variant, p_list, n_sent))

    if args.agent_mode == "none" or args.agent_personas < 2:
        persona_calls = 0
    elif args.agent_mode == "panel":
        persona_calls = len(tasks) * args.seed_n
    else:
        persona_calls = len(tasks) * args.agent_personas * args.seed_n
    total_calls = total_chunks * args.seed_n + persona_calls

    logger.info(
        "모델 고정 ID: %s | 대상 섹션=%d, 변종=%s | 기존 완료=%d, 남은 작업=%d (청크=%d, 페르소나=%d[%s], 총 호출≈%d회)",
        model_version_tag,
        len(target_df),
        ",".join(variants),
        len(done_map),
        len(tasks),
        total_chunks,
        persona_calls,
        args.agent_mode,
        total_calls,
    )

    if args.dry_run:
        # Apple M1 16GB 실측 기준: 3200자 청크 JSON 1회 호출 평균 ~10~15초
        est_min_lo = total_calls * 10.0 / 60.0
        est_min_hi = total_calls * 15.0 / 60.0
        logger.info("[DRY-RUN] Apple M1 16GB 실측 기준 예상 소요 시간: 약 %.1f ~ %.1f분", est_min_lo, est_min_hi)
        return 0

    registry = PromptRegistry(PROJECT_ROOT / "prompts")
    # 1층 방어 프롬프트 사전 로드 검증
    _, chunk_prompt_hash = registry.load("ollama_chunk_extract_v1.txt")
    disp_prompt_file = "agent_dispersion_panel_v1.txt" if args.agent_mode == "panel" else "agent_dispersion_v1.txt"
    _, disp_prompt_hash = registry.load(disp_prompt_file)
    logger.info("1층 방어 프롬프트 해시 고정: chunk=%s, agent_disp(%s)=%s", chunk_prompt_hash, args.agent_mode, disp_prompt_hash)

    config = LLMRunConfig(
        provider="ollama",
        model_version=args.model,
        temperature=0.0,
        seed_n=args.seed_n,
        base_seed=args.base_seed,
        timeout_sec=args.timeout,
        ollama_base_url=args.ollama_url,
        num_ctx=args.num_ctx,
        keep_alive=args.keep_alive,
    )

    if args.verify_determinism:
        ok = verify_ollama_determinism(config, registry)
        if not ok:
            logger.warning("결정론 검증에서 미세 차이가 감지되었습니다. 옵션/버전을 확인하세요.")

    t0 = time.time()
    completed_rows: list[dict[str, Any]] = list(done_map.values())

    for idx, (row, variant, p_list, n_sent) in enumerate(
        tqdm(tasks, desc=f"Ollama [{model_version_tag}]", unit="doc"), start=1
    ):
        feat_row = extract_single_document(
            event_id=str(row.event_id),
            legacy_event_id=str(getattr(row, "legacy_event_id", row.event_id)),
            event_type=str(row.event_type),
            event_date=str(row.event_date),
            variant=variant,
            section=str(row.section),
            paragraphs=p_list,
            n_sent=n_sent,
            registry=registry,
            config=config,
            model_version_tag=model_version_tag,
            chunk_chars=args.chunk_chars,
            max_chunks=args.max_chunks,
            agent_personas=args.agent_personas,
            agent_mode=args.agent_mode,
        )
        append_checkpoint_row(args.checkpoint_path, feat_row)
        completed_rows.append(feat_row)

        # 20건마다 중간 Parquet 스냅샷 갱신
        if idx % 20 == 0:
            write_llm_features_parquet(
                completed_rows,
                args.output,
                model_version_tag=model_version_tag,
                merge_existing=not args.no_merge_existing,
            )

    if completed_rows:
        out_df = write_llm_features_parquet(
            completed_rows,
            args.output,
            model_version_tag=model_version_tag,
            merge_existing=not args.no_merge_existing,
        )
        elapsed = time.time() - t0
        logger.info(
            "추출 완료: 신규=%d건, 모델 총합=%d행, 전체 Parquet=%d행 (%.1f초) -> %s",
            len(tasks),
            int((out_df["model_version"] == model_version_tag).sum()),
            len(out_df),
            elapsed,
            args.output,
        )
    else:
        logger.warning("저장할 추출 결과가 없습니다.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
