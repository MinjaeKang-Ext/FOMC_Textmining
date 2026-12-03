"""LLM 기반 라벨링(L1/L2/L3/채널/에이전트 분산) 실행기 및 주석 일치도(Cohen's kappa) 모듈.

연구 설계서 p.6, p.11 운영 고정 조건 강제:
- `temperature = 0.0` 강제 (위반 시 ValueError)
- `model_version` 고정 및 `seed_n` (3~5개) 평균
- `_raw` / `_masked` 2변종 동시 추출 및 보존
- 프롬프트 1층 방어 검사: 수익률/주가/시장반응 예측 금지 원칙 검증
- ECB (2025) 다중 해석 성향 에이전트 분산(`agent_disp`) 계산
- L1 골드라벨 정확도 및 L3/L4 200문장 샘플 Cohen's kappa 계산
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import requests

from src.label.baselines import CHANNELS

# 1층 방어: 프롬프트가 수익률/주가 예측을 요청하는지 자동 탐지하는 금지 패턴 ("Do NOT predict ..." 같은 금지 안내는 제외)
_FORBIDDEN_PREDICTION_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)\b(?:predict|forecast|estimate)\s+(?:the\s+)?(?:stock|equity|nasdaq|qqq|ndx|market)\s+"
    r"(?:return|returns|price|prices|direction|rally|crash)\b",
    re.IGNORECASE,
)

# ECB (2025) "Interpreting the Interpreter" 모티브 다중 해석 성향 에이전트 페르소나 세트 (10종 기본, 최대 30종 확장 가능)
DEFAULT_AGENT_PERSONAS: tuple[tuple[str, str], ...] = (
    ("inflation_hawk", "Prioritize inflation persistence, wage-price pressures, and upside CPI/PCE risks."),
    ("labor_dove", "Prioritize employment slack, downside labor risks, and growth deceleration signals."),
    ("rate_path_strategist", "Focus strictly on forward guidance, terminal rate wording, and policy rate trajectory."),
    ("balance_sheet_analyst", "Focus strictly on QT/QE, SOMA runoff, reserve scarcity, and liquidity facilities."),
    ("financial_stability_monitor", "Focus on banking stress, leverage, credit tightening, and asset valuation vulnerabilities."),
    ("literal_textualist", "Read wording literally with minimal extrapolation; emphasize caveats and conditional phrases."),
    ("risk_management_reader", "Focus on asymmetric tail-risk phrasing and balance-of-risks language."),
    ("global_macro_reader", "Focus on USD, international spillovers, trade/tariffs, and global financial conditions."),
    ("consensus_reader", "Focus on committee-wide agreement signals and core baseline projections."),
    ("dissent_sensitive_reader", "Focus on minority viewpoints, caveats, and phrases indicating internal disagreement."),
)


@dataclass(frozen=True)
class LLMRunConfig:
    """연구 설계서 p.6 고정 조건을 코드 수준에서 강제하는 LLM 실행 설정."""

    provider: str = "openai"  # "openai" | "anthropic" | "gemini" | "ollama" | "custom"
    model_version: str = "gpt-4.1-mini-2025-04-14"
    temperature: float = 0.0
    seed_n: int = 3
    base_seed: int = 42
    timeout_sec: float = 120.0
    ollama_base_url: str = "http://localhost:11434"
    num_ctx: int = 4096
    keep_alive: str = "30m"

    def __post_init__(self) -> None:
        if self.temperature != 0.0:
            raise ValueError(
                f"연구 설계서 고정 조건 위반: temperature는 반드시 0.0이어야 합니다 (입력값={self.temperature})."
            )
        if self.seed_n < 1:
            raise ValueError(f"seed_n은 1 이상이어야 합니다 (입력값={self.seed_n}).")
        if not self.model_version.strip():
            raise ValueError("model_version 해시/버전 ID는 반드시 명시적으로 고정해야 합니다.")
        if self.num_ctx < 512:
            raise ValueError(f"num_ctx는 512 이상이어야 합니다 (입력값={self.num_ctx}).")


def get_ollama_model_digest(
    model_name: str,
    *,
    base_url: str = "http://localhost:11434",
    timeout_sec: float = 10.0,
) -> str | None:
    """로컬 Ollama 서버에서 모델의 가중치 해시(digest 앞 12자리)를 조회합니다."""
    url = f"{base_url.rstrip('/')}/api/tags"
    resp = requests.get(url, timeout=timeout_sec)
    resp.raise_for_status()
    models = resp.json().get("models", [])
    target = model_name.strip()
    for item in models:
        name = str(item.get("name", "")).strip()
        if name == target or name == f"{target}:latest" or name.split(":")[0] == target and ":" not in target:
            digest = str(item.get("digest", "")).strip()
            if digest:
                return digest[:12]
    return None


def make_pinned_ollama_version(model_name: str, digest: str | None = None) -> str:
    """파이프라인 `model_version` 고정 식별자(예: `ollama_qwen2.5-7b-instruct_845dbda0`)를 생성합니다."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name.strip()).strip("-")
    if digest:
        return f"ollama_{safe_name}_{digest[:8]}"
    return f"ollama_{safe_name}"


class PromptRegistry:
    """`prompts/` 디렉토리에서 버전별 프롬프트를 로드하고 1층 방어 규칙을 검증합니다."""

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = Path(prompts_dir)

    def load(self, filename: str) -> tuple[str, str]:
        """프롬프트 본문과 SHA256 8자리 버전 해시를 반환합니다."""
        path = self.prompts_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"프롬프트 파일을 찾을 수 없습니다: {path}")
        text = path.read_text(encoding="utf-8")
        if _FORBIDDEN_PREDICTION_RE.search(text):
            raise ValueError(
                f"1층 방어 위반: 프롬프트({filename})에 수익률/주가 예측 지시가 포함되어 있습니다."
            )
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return text, digest

    def render(self, filename: str, **kwargs: Any) -> tuple[str, str]:
        template, digest = self.load(filename)
        rendered = template
        for k, v in kwargs.items():
            rendered = rendered.replace("{{" + str(k) + "}}", str(v))
        return rendered, digest


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """LLM 응답 문자열에서 첫 번째 JSON 객체를 안전하게 파싱합니다."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError(f"JSON 객체를 찾을 수 없습니다: {raw_text[:200]}")
        return json.loads(m.group(0))


def call_llm_json(
    prompt: str,
    config: LLMRunConfig,
    *,
    seed: int,
    custom_fn: Callable[[str, LLMRunConfig, int], str] | None = None,
) -> dict[str, Any]:
    """단일 시드로 LLM을 호출하고 JSON 딕셔너리를 반환합니다 (외부 SDK 없이 requests 직접 지원)."""
    if custom_fn is not None:
        return _extract_json_object(custom_fn(prompt, config, seed))

    if config.provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 환경 변수가 설정되지 않았습니다.")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": config.model_version,
                "temperature": 0.0,
                "seed": seed,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_object(content)

    if config.provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY 환경 변수가 설정되지 않았습니다.")
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": config.model_version,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        content = resp.json()["content"][0]["text"]
        return _extract_json_object(content)

    if config.provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.model_version}:generateContent?key={api_key}"
        )
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_object(content)

    if config.provider == "ollama":
        url = f"{config.ollama_base_url.rstrip('/')}/api/chat"
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "model": config.model_version,
                "stream": False,
                "format": "json",
                "keep_alive": config.keep_alive,
                "options": {
                    "temperature": 0.0,
                    "seed": seed,
                    "num_ctx": config.num_ctx,
                },
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=config.timeout_sec,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return _extract_json_object(content)

    raise ValueError(f"지원하지 않는 LLM provider입니다: {config.provider}")


def compute_agent_dispersion(
    text: str,
    registry: PromptRegistry,
    config: LLMRunConfig,
    *,
    personas: Sequence[tuple[str, str]] = DEFAULT_AGENT_PERSONAS,
    custom_fn: Callable[[str, LLMRunConfig, int], str] | None = None,
) -> dict[str, Any]:
    """동일 텍스트를 N개 해석 성향 에이전트에 통과시켜 합성 이견도(`agent_disp`)를 산출합니다.

    참고: ECB 'Interpreting the Interpreter' (2025) — 에이전트 점수 분산이 실현 변동성 예측에 핵심.
    """
    agent_scores: list[float] = []
    for idx, (agent_id, persona_desc) in enumerate(personas):
        prompt, _ = registry.render(
            "agent_dispersion_v1.txt",
            agent_id=agent_id,
            persona_description=persona_desc,
            text=text,
        )
        seed_vals: list[float] = []
        for s_offset in range(config.seed_n):
            res = call_llm_json(
                prompt,
                config,
                seed=config.base_seed + idx * 100 + s_offset,
                custom_fn=custom_fn,
            )
            seed_vals.append(float(res["stance_score"]))
        agent_scores.append(float(np.mean(seed_vals)))

    arr = np.array(agent_scores, dtype=np.float64)
    return {
        "agent_mean": float(np.mean(arr)) if len(arr) else np.nan,
        "agent_disp": float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "agent_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n_agents": len(arr),
    }


def aggregate_document_scores(
    sentence_scores_df: pd.DataFrame,
    paragraph_channels_df: pd.DataFrame | None = None,
    *,
    model_version: str,
    seed_n: int,
) -> pd.DataFrame:
    """문장/문단 단위 LLM 라벨 결과를 PDF p.7 표준 `text_features` 스키마로 집계합니다.

    필수 입력 컬럼(`sentence_scores_df`):
        `event_id`, `variant`, `section`, `l1_label` (0=Dovish, 1=Hawkish, 2=Neutral), `l2_score`
    선택 입력 컬럼(`paragraph_channels_df`):
        `event_id`, `variant`, `section`, `ch_rate_path`..`ch_fin_stability`, `disagree_l3`, `qshare_l4`, `agent_disp`
    """
    rows: list[dict[str, Any]] = []
    for (ev_id, variant, section), grp in sentence_scores_df.groupby(
        ["event_id", "variant", "section"], sort=False
    ):
        n_sent = len(grp)
        n_hawk = int((grp["l1_label"] == 1).sum())
        n_dove = int((grp["l1_label"] == 0).sum())
        hawk_l1 = float((n_hawk - n_dove) / n_sent) if n_sent > 0 else np.nan
        hawk_l2 = float(pd.to_numeric(grp["l2_score"], errors="coerce").mean()) if n_sent > 0 else np.nan

        row: dict[str, Any] = {
            "event_id": str(ev_id),
            "variant": str(variant),
            "section": str(section),
            "hawk_l1": hawk_l1,
            "hawk_l2": hawk_l2,
            **{f"ch_{c}": np.nan for c in CHANNELS},
            "disagree_l3": np.nan,
            "qshare_l4": np.nan,
            "agent_disp": np.nan,
            "n_sent": int(n_sent),
            "model_version": model_version,
            "seed_n": int(seed_n),
        }

        if paragraph_channels_df is not None and not paragraph_channels_df.empty:
            sub = paragraph_channels_df[
                (paragraph_channels_df["event_id"].astype(str) == str(ev_id))
                & (paragraph_channels_df["variant"].astype(str) == str(variant))
                & (paragraph_channels_df["section"].astype(str) == str(section))
            ]
            if not sub.empty:
                for c in CHANNELS:
                    col = f"ch_{c}"
                    if col in sub.columns:
                        row[col] = float(pd.to_numeric(sub[col], errors="coerce").mean())
                for extra in ("disagree_l3", "qshare_l4", "agent_disp"):
                    if extra in sub.columns:
                        row[extra] = float(pd.to_numeric(sub[extra], errors="coerce").mean())
        rows.append(row)

    return pd.DataFrame(rows)


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """주석 일치도 검증용 Cohen's kappa (PDF p.6: L3·L4 200문장 샘플 일치도 보고)."""
    a = np.asarray(list(y_true))
    b = np.asarray(list(y_pred))
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("y_true와 y_pred는 비어있지 않은 동일한 길이여야 합니다.")
    labels = sorted(set(a.tolist()) | set(b.tolist()))
    n = float(len(a))
    p_o = float(np.mean(a == b))
    p_e = 0.0
    for lbl in labels:
        p_e += (float(np.sum(a == lbl)) / n) * (float(np.sum(b == lbl)) / n)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))
