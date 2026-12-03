"""룩어헤드 0 베이스라인(Loughran-McDonald, Apel-Grimaldi), L4 수량 표현, 6채널 스코어링 모듈.

연구 설계서 p.5~7, p.12 연결:
- 4층 방어 베이스라인 호스레이스:
  1. Loughran-McDonald 재무 사전 (룩어헤드 0, 하한선)
  2. Apel-Grimaldi 매파/비둘기 정책 전용 사전 (룩어헤드 0, 정책 텍스트 전용 사전)
- L4 수량 표현 (의사록 문단 단위): some / a few / several / many / most / almost all -> 위원 의견 분포 & 이견도
- 6채널 키워드 베이스라인: rate_path, growth, inflation, liquidity, dollar, fin_stability
- 산출 테이블: PDF p.7 표준 `text_features` 스키마 (`event_id`, `variant`, `section`, `model_version` 등)
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

CHANNELS: tuple[str, ...] = (
    "rate_path",
    "growth",
    "inflation",
    "liquidity",
    "dollar",
    "fin_stability",
)

# 1) Loughran-McDonald (2011) 핵심 재무 감성 사전 (매크로/정책 텍스트 적용 하한선)
_LM_NEGATIVE: frozenset[str] = frozenset(
    {
        "adverse", "adversely", "concern", "concerns", "concerned", "contraction",
        "crisis", "decline", "declined", "declining", "default", "deficit",
        "deteriorate", "deteriorated", "deteriorating", "deterioration", "difficult",
        "disruption", "disruptions", "downturn", "downside", "erosion", "excessive",
        "fail", "failure", "failures", "fragile", "fragility", "headwind", "headwinds",
        "impair", "impaired", "impairment", "instability", "loss", "losses",
        "negative", "persistent", "pressure", "pressures", "recession", "recessionary",
        "risk", "risks", "severe", "shock", "shocks", "slowdown", "slowed",
        "slowing", "sluggish", "strain", "strains", "stress", "stresses",
        "threat", "turmoil", "uncertain", "uncertainty", "unemployment", "unfavorable",
        "vulnerability", "vulnerabilities", "weak", "weaken", "weakened", "weakening",
        "weakness", "worsen", "worsened", "worsening",
    }
)
_LM_POSITIVE: frozenset[str] = frozenset(
    {
        "achieve", "achieved", "advance", "advanced", "advancing", "benefit",
        "bolster", "boost", "buoyant", "confident", "constructive", "efficient",
        "encourage", "encouraging", "expand", "expanded", "expanding", "expansion",
        "favorable", "gain", "gains", "growth", "healthy", "improve", "improved",
        "improvement", "improving", "momentum", "optimistic", "positive", "productive",
        "productivity", "progress", "rebound", "recovery", "resilient", "resilience",
        "robust", "solid", "stability", "stable", "strength", "strengthen",
        "strengthened", "strengthening", "strong", "stronger", "success", "supportive",
    }
)
_LM_UNCERTAINTY: frozenset[str] = frozenset(
    {
        "ambiguous", "approximate", "approximately", "assume", "cautious", "contingent",
        "could", "depend", "depending", "depends", "doubt", "fluctuate", "fluctuation",
        "indefinite", "may", "might", "pending", "perhaps", "possible", "possibly",
        "predict", "preliminary", "probable", "probably", "reassess", "risk", "risks",
        "roughly", "tentative", "uncertain", "uncertainty", "unclear", "unpredictable",
        "variable", "volatile", "volatility",
    }
)

# 2) Apel & Grimaldi (2012/2014) 매파/비둘기 중앙은행 전용 사전 (부정어 반전 지원)
_AG_HAWKISH: frozenset[str] = frozenset(
    {
        "hawkish", "tighten", "tightened", "tightening", "tight", "tighter",
        "restrictive", "hike", "hikes", "hiking", "raise", "raised", "raising",
        "increase", "increased", "increasing", "elevated", "persistent", "upside",
        "overheat", "overheating", "vigilant", "vigilance", "inflationary",
        "pressures", "firm", "firming", "accelerate", "accelerating", "acceleration",
        "runoff", "reduce", "reducing", "reduction", "taper", "tapering",
        "normalize", "normalization", "above", "exceed", "exceeding", "sticky",
        "higher", "strong", "stronger", "robust", "resilient", "restraint",
    }
)
_AG_DOVISH: frozenset[str] = frozenset(
    {
        "dovish", "accommodative", "accommodation", "ease", "eased", "easing",
        "cut", "cuts", "cutting", "lower", "lowered", "lowering", "reduce",
        "supportive", "stimulative", "stimulus", "patient", "patience", "gradual",
        "subdued", "muted", "soft", "softer", "softening", "weak", "weaker",
        "weakening", "weakness", "slack", "downside", "disinflation", "disinflationary",
        "cooling", "cooled", "slowdown", "slowing", "sluggish", "moderate", "moderating",
        "moderation", "recession", "recessionary", "below", "fall", "falling",
        "declining", "decline", "expand", "expanding", "purchases", "liquidity",
    }
)
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "never", "neither", "nor", "without", "hardly", "barely", "less", "unlikely"}
)
_WORD_RE = re.compile(r"[a-zA-Z]+")

# 3) 6채널(전달 경로) 키워드 사전
_CHANNEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "rate_path": (
        "federal funds", "target range", "policy rate", "interest rate", "rate cut",
        "rate hike", "forward guidance", "dot plot", "policy path", "higher for longer",
        "neutral rate", "terminal rate", "stance of monetary policy", "basis points",
        "tightening", "easing", "restrictive", "accommodative",
    ),
    "growth": (
        "gdp", "economic activity", "economic growth", "consumer spending", "household spending",
        "business investment", "capital expenditure", "capex", "labor market", "employment",
        "unemployment", "payroll", "payrolls", "job gains", "jobless", "productivity",
        "recession", "output", "housing", "manufacturing", "demand",
    ),
    "inflation": (
        "inflation", "pce", "cpi", "price stability", "prices", "disinflation",
        "wage", "wages", "compensation", "inflation expectations", "core inflation",
        "shelter", "services inflation", "goods inflation", "price pressures", "2 percent",
    ),
    "liquidity": (
        "balance sheet", "treasury securities", "mortgage-backed", "mbs", "quantitative",
        "runoff", "reserves", "reserve balances", "soma", "repo", "reverse repo",
        "on rrp", "overnight", "asset purchases", "standing repo", "bank term funding",
        "liquidity", "money market",
    ),
    "dollar": (
        "dollar", "exchange rate", "foreign exchange", "currency", "currencies",
        "global financial", "foreign economies", "international", "emerging market",
        "exports", "imports", "net exports", "trade", "tariff", "tariffs",
    ),
    "fin_stability": (
        "financial stability", "banking", "banks", "bank", "credit", "credit conditions",
        "leverage", "hedge fund", "hedge funds", "asset valuation", "valuations",
        "vulnerabilities", "vulnerability", "commercial real estate", "cre",
        "liquidity risk", "redemptions", "default", "delinquency", "stress",
        "nonbank", "financial conditions", "spreads",
    ),
}

# 4) L4 수량 표현 (의사록 위원 의견 분포 — Peskoff / Op-Fed 토대)
_L4_QUANTIFIERS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\b(?:all|unanimous|unanimously)\s+(?:participants|members)\b", re.I), "all", 1.00),
    (re.compile(r"\b(?:almost\s+all|nearly\s+all|virtually\s+all)\b", re.I), "almost_all", 0.90),
    (re.compile(r"\b(?:most|the\s+vast\s+majority\s+of)\s+(?:participants|members)\b", re.I), "most", 0.80),
    (re.compile(r"\b(?:many|a\s+majority\s+of)\s+(?:participants|members)\b", re.I), "many", 0.65),
    (re.compile(r"\b(?:several)\s+(?:participants|members)\b", re.I), "several", 0.45),
    (re.compile(r"\b(?:some|a\s+number\s+of)\s+(?:participants|members)\b", re.I), "some", 0.35),
    (re.compile(r"\b(?:a\s+few|several\s+other)\s+(?:participants|members)\b", re.I), "a_few", 0.20),
    (re.compile(r"\b(?:one|a\s+couple\s+of|two)\s+(?:participants?|members?)\b", re.I), "couple", 0.12),
)
_CONTRAST_MARKER_RE = re.compile(
    r"\b(?:however|while|whereas|by\s+contrast|in\s+contrast|on\s+the\s+other\s+hand|"
    r"conversely|other\s+participants|some\s+other\s+participants|a\s+few\s+other|"
    r"dissent|dissented|preferred\s+to)\b",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def score_loughran_mcdonald(text: str) -> dict[str, float]:
    """Loughran-McDonald 사전 기반 감성/불확실성 점수를 계산합니다 (룩어헤드 0 하한선)."""
    tokens = _tokenize(text)
    n = len(tokens)
    if n == 0:
        return {"lm_net": 0.0, "lm_neg_share": 0.0, "lm_pos_share": 0.0, "lm_unc_share": 0.0}
    n_neg = sum(1 for t in tokens if t in _LM_NEGATIVE)
    n_pos = sum(1 for t in tokens if t in _LM_POSITIVE)
    n_unc = sum(1 for t in tokens if t in _LM_UNCERTAINTY)
    # 정책 긴축/부정 톤 방향: (neg - pos) / max(neg + pos, 1) 또는 전체 토큰 정규화
    denom = max(n_neg + n_pos, 1)
    return {
        "lm_net": float((n_neg - n_pos) / denom),
        "lm_neg_share": float(n_neg / n),
        "lm_pos_share": float(n_pos / n),
        "lm_unc_share": float(n_unc / n),
    }


def score_apel_grimaldi(text: str) -> dict[str, float]:
    """Apel-Grimaldi 매파/비둘기 정책 전용 사전 점수 (부정어 3-토큰 창 반전 포함, 룩어헤드 0)."""
    tokens = _tokenize(text)
    if not tokens:
        return {"ag_score": 0.0, "ag_label_l1": 2.0, "ag_hawk_hits": 0.0, "ag_dove_hits": 0.0}

    hawk = 0.0
    dove = 0.0
    for idx, tok in enumerate(tokens):
        window_prev = tokens[max(0, idx - 3) : idx]
        negated = any(w in _NEGATION_TOKENS for w in window_prev)
        is_h = tok in _AG_HAWKISH and tok != "reduce"
        is_d = tok in _AG_DOVISH and tok != "reduce"
        # "reduce"는 맥락 의존적(reduce inflation vs reduce rates) -> 다음 2토큰 확인
        if tok == "reduce":
            nxt = " ".join(tokens[idx + 1 : idx + 4])
            if "balance sheet" in nxt or "holdings" in nxt or "purchases" in nxt:
                is_h = True
            elif "rate" in nxt or "target" in nxt:
                is_d = True

        if is_h:
            if negated:
                dove += 1.0
            else:
                hawk += 1.0
        elif is_d:
            if negated:
                hawk += 1.0
            else:
                dove += 1.0

    total = hawk + dove
    score = float((hawk - dove) / total) if total > 0 else 0.0
    # L1 3-class 매핑: 0=Dovish, 1=Hawkish, 2=Neutral
    if score >= 0.15:
        l1 = 1.0
    elif score <= -0.15:
        l1 = 0.0
    else:
        l1 = 2.0
    return {
        "ag_score": score,
        "ag_label_l1": l1,
        "ag_hawk_hits": hawk,
        "ag_dove_hits": dove,
    }


def score_six_channels(text: str) -> dict[str, float]:
    """문단/문장에 대해 6개 전달 채널의 방향성 점수(+긴축/매파, -완화/비둘기)를 산출합니다."""
    low = (text or "").lower()
    if not low:
        return {f"ch_{c}": 0.0 for c in CHANNELS}

    ag = score_apel_grimaldi(low)
    tone = ag["ag_score"]
    # 톤이 0이면 키워드 언급 강도에 약한 중립(0.0)을 반환
    out: dict[str, float] = {}
    for ch in CHANNELS:
        hits = sum(1 for kw in _CHANNEL_KEYWORDS[ch] if kw in low)
        if hits == 0:
            out[f"ch_{ch}"] = 0.0
        else:
            # 채널 활성 가중치 * 매파/비둘기 방향성 ([-1, +1] 범위 유지)
            weight = min(1.0, hits / 3.0)
            out[f"ch_{ch}"] = float(tone * weight)
    return out


def compute_l4_quantifier_metrics(paragraphs: list[str]) -> dict[str, float]:
    """의사록 문단 리스트에서 L4 수량 표현 비율(`qshare_l4`)과 문단 이견도 프록시(`disagree_l4`)를 산출합니다.

    - `qshare_l4`: 'some / a few / several' 등 부분 의견(분산) 수량어가 전체 수량어에서 차지하는 비중
    - `disagree_l4`: 대조 표지(however/while/other participants/dissent)와 부분 수량어가 공존하는 문단 비율
    """
    if not paragraphs:
        return {"qshare_l4": np.nan, "disagree_l4": np.nan, "n_quant_mentions": 0.0}

    shares: list[float] = []
    partial_hits = 0
    total_hits = 0
    disagree_paras = 0

    for p in paragraphs:
        found_in_p: list[tuple[str, float]] = []
        for pat, name, val in _L4_QUANTIFIERS:
            if pat.search(p):
                found_in_p.append((name, val))
                shares.append(val)
                total_hits += 1
                if val <= 0.50:
                    partial_hits += 1

        has_contrast = bool(_CONTRAST_MARKER_RE.search(p))
        has_split_quant = len({n for n, _ in found_in_p}) >= 2 or (
            has_contrast and any(v <= 0.50 for _, v in found_in_p)
        )
        if has_split_quant:
            disagree_paras += 1

    if total_hits == 0:
        return {"qshare_l4": 0.0, "disagree_l4": 0.0, "n_quant_mentions": 0.0}

    return {
        "qshare_l4": float(partial_hits / total_hits),
        "disagree_l4": float(disagree_paras / len(paragraphs)),
        "n_quant_mentions": float(total_hits),
    }


def _aggregate_sentences_for_model(
    sent_texts: list[str],
    para_texts: list[str],
    *,
    event_type: str,
    model_version: str,
) -> dict[str, Any]:
    """단일 (event_id, variant, section)에 대한 표준 `text_features` 메트릭을 집계합니다."""
    n_sent = len(sent_texts)
    if n_sent == 0:
        return {
            "hawk_l1": np.nan,
            "hawk_l2": np.nan,
            **{f"ch_{c}": np.nan for c in CHANNELS},
            "disagree_l3": np.nan,
            "qshare_l4": np.nan,
            "agent_disp": np.nan,
            "n_sent": 0,
        }

    if model_version == "apel_grimaldi_v1":
        sent_res = [score_apel_grimaldi(s) for s in sent_texts]
        n_hawk = sum(1 for r in sent_res if r["ag_label_l1"] == 1.0)
        n_dove = sum(1 for r in sent_res if r["ag_label_l1"] == 0.0)
        scores = np.array([r["ag_score"] for r in sent_res], dtype=np.float64)
        hawk_l1 = float((n_hawk - n_dove) / n_sent)
        hawk_l2 = float(np.mean(scores))
        # 문장 스탠스 분산 (LLM agent_disp가 없는 베이스라인의 내부 분산 대리변수)
        sent_disp = float(np.var(scores, ddof=1)) if n_sent > 1 else 0.0
    elif model_version == "lm_dict_v1":
        sent_res = [score_loughran_mcdonald(s) for s in sent_texts]
        scores = np.array([r["lm_net"] for r in sent_res], dtype=np.float64)
        n_hawk = int(np.sum(scores >= 0.15))
        n_dove = int(np.sum(scores <= -0.15))
        hawk_l1 = float((n_hawk - n_dove) / n_sent)
        hawk_l2 = float(np.mean(scores))
        sent_disp = float(np.mean([r["lm_unc_share"] for r in sent_res]))
    else:
        raise ValueError(f"지원하지 않는 베이스라인 model_version: {model_version}")

    # 문단 단위 6채널 집계
    ch_accum: dict[str, list[float]] = {c: [] for c in CHANNELS}
    for p in para_texts:
        ch_scores = score_six_channels(p)
        for c in CHANNELS:
            val = ch_scores[f"ch_{c}"]
            if val != 0.0:
                ch_accum[c].append(val)
    ch_out = {
        f"ch_{c}": (float(np.mean(ch_accum[c])) if ch_accum[c] else 0.0)
        for c in CHANNELS
    }

    # 의사록 전용 L4 수량어/이견도 지표 (L3 LLM 귀속 전 단계에서 규칙 기반 L4 프록시 제공)
    if event_type == "MINUTES":
        l4 = compute_l4_quantifier_metrics(para_texts)
        disagree_l3_proxy = l4["disagree_l4"]
        qshare_l4 = l4["qshare_l4"]
    else:
        disagree_l3_proxy = np.nan
        qshare_l4 = np.nan

    return {
        "hawk_l1": hawk_l1,
        "hawk_l2": hawk_l2,
        **ch_out,
        "disagree_l3": disagree_l3_proxy,
        "qshare_l4": qshare_l4,
        "agent_disp": sent_disp,
        "n_sent": n_sent,
    }


def build_baseline_text_features(
    sentences_df: pd.DataFrame,
    paragraphs_df: pd.DataFrame,
    *,
    models: tuple[str, ...] = ("lm_dict_v1", "apel_grimaldi_v1"),
    variants: tuple[str, ...] = ("raw", "masked"),
) -> pd.DataFrame:
    """룩어헤드 0 사전 베이스라인으로 PDF p.7 표준 `text_features` 테이블을 구축합니다.

    PK: `(event_id, variant, section, model_version)`
    """
    if sentences_df.empty:
        return pd.DataFrame()

    # 빠른 조회를 위해 (event_id, section) 단위 그룹 인덱싱
    para_groups: dict[tuple[str, str], pd.DataFrame] = {
        (str(k[0]), str(k[1])): g
        for k, g in paragraphs_df.groupby(["event_id", "section"], sort=False)
    }

    rows: list[dict[str, Any]] = []
    for (event_id, section), s_grp in sentences_df.groupby(["event_id", "section"], sort=False):
        ev_id = str(event_id)
        sec = str(section)
        legacy_id = str(s_grp["legacy_event_id"].iloc[0])
        ev_type = str(s_grp["event_type"].iloc[0])
        ev_date = str(s_grp["event_date"].iloc[0])
        p_grp = para_groups.get((ev_id, sec), pd.DataFrame())

        for variant in variants:
            col = "text_raw" if variant == "raw" else "text_masked"
            s_texts = s_grp[col].fillna("").astype(str).tolist()
            p_texts = p_grp[col].fillna("").astype(str).tolist() if not p_grp.empty else s_texts

            for model_ver in models:
                metrics = _aggregate_sentences_for_model(
                    s_texts,
                    p_texts,
                    event_type=ev_type,
                    model_version=model_ver,
                )
                rows.append(
                    {
                        "event_id": ev_id,
                        "legacy_event_id": legacy_id,
                        "event_type": ev_type,
                        "event_date": ev_date,
                        "variant": variant,
                        "section": sec,
                        **metrics,
                        "model_version": model_ver,
                        "seed_n": 1,
                    }
                )

    out = pd.DataFrame(rows)
    return out.sort_values(["event_date", "event_id", "model_version", "variant", "section"]).reset_index(drop=True)
