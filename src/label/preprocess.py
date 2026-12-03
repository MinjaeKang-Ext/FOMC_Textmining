"""문서 -> 문단/문장 분할 및 Glasserman & Lin (2023) 익명화 마스킹 전처리 모듈.

연구 설계서 p.6, p.11 원칙:
- 모든 텍스트는 원본(`raw`)과 마스킹(`masked`) 2변종을 끝까지 보존
- 마스킹 대상: 연도·월명, 인물명(의장·위원·기자), 사건 고유명사(COVID/SVB/지역은행 사태 등), 구체적 지표 수치
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

# PDF 페이지 헤더/푸터 제거 패턴 (예: "Page 1 of 18", "October 28, 2026 Chairman Warsh's Press Conference FINAL")
_PAGE_HEADER_RE = re.compile(
    r"^(?:Page\s+\d+\s+of\s+\d+|\d+\s+of\s+\d+|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s+\d{4}\s+Chair(?:man)?\s+[A-Za-z’'\-\s]+FINAL)$",
    re.IGNORECASE,
)

# 익명화 마스킹 규칙 (순서 중요: 구체 사건/인물 -> 날짜 -> 수치)
_MONTHS_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.|Feb\.|Mar\.|Apr\.|Aug\.|Sept?\.|Oct\.|Nov\.|Dec\.)\b",
    re.IGNORECASE,
)
_YEARS_RE = re.compile(r"\b(?:19\d{2}|20\d{2})\b")
_QUARTERS_RE = re.compile(r"\bQ[1-4]\s*(?:19\d{2}|20\d{2})?\b", re.IGNORECASE)

# 역대 의장·주요 연준 위원·화자 접두사
_FED_OFFICIALS_RE = re.compile(
    r"\b(?:(?:Chair(?:man|woman)?|Vice\s+Chair(?:man)?|Governor|President|Mr\.|Ms\.|Dr\.)\s+)?"
    r"(?:Ben\s+Bernanke|Bernanke|Janet\s+Yellen|Yellen|Jerome\s+Powell|Jay\s+Powell|Powell|"
    r"Kevin\s+Warsh|Warsh|Alan\s+Greenspan|Greenspan|Lael\s+Brainard|Brainard|"
    r"Christopher\s+Waller|Waller|John\s+Williams|Williams|Michelle\s+Bowman|Bowman|"
    r"Philip\s+Jefferson|Jefferson|Michael\s+Barr|Barr|Lisa\s+Cook|Cook|"
    r"Adriana\s+Kugler|Kugler|Neel\s+Kashkari|Kashkari|Austan\s+Goolsbee|Goolsbee|"
    r"Mary\s+Daly|Daly|Raphael\s+Bostic|Bostic|Loretta\s+Mester|Mester|"
    r"James\s+Bullard|Bullard|Richard\s+Clarida|Clarida|Randal\s+Quarles|Quarles|"
    r"Stanley\s+Fischer|Fischer|William\s+Dudley|Dudley|Charles\s+Evans|Evans|"
    r"Esther\s+George|George|Patrick\s+Harker|Harker|Thomas\s+Barkin|Barkin|"
    r"Lorie\s+Logan|Logan|Alberto\s+Musalem|Musalem|Beth\s+Hammack|Hammack|"
    r"Jeffrey\s+Schmid|Schmid|Stephen\s+Miran|Miran)\b",
    re.IGNORECASE,
)
# 기자회견 전사 대문자 화자 라벨 (예: "STEVE LIESMAN.", "JEANNA SMIALEK.")
_UPPER_SPEAKER_LABEL_RE = re.compile(
    r"^(?!QUESTION\.|MODERATOR\.)([A-Z][A-Z\-']+(?:\s+[A-Z][A-Z\-']+){1,3})\.",
    re.MULTILINE,
)

# 역사적 사건 고유명사 (LLM이 시점과 후속 수익률을 연상할 수 있는 앵커)
_EVENT_PROPER_NOUNS_RE = re.compile(
    r"\b(?:"
    r"COVID(?:-?19)?|coronavirus|pandemic|Omicron|Delta\s+variant|"
    r"Silicon\s+Valley\s+Bank|SVB|Signature\s+Bank|First\s+Republic|Credit\s+Suisse|"
    r"regional\s+bank(?:ing)?\s+(?:stress|crisis|turmoil|failures?)|"
    r"Lehman(?:\s+Brothers)?|Bear\s+Stearns|Global\s+Financial\s+Crisis|"
    r"Operation\s+Twist|QE[123]|taper\s+tantrum|Brexit|"
    r"Ukraine|Russia(?:'s)?\s+invasion|Middle\s+East|Red\s+Sea|"
    r"Liberation\s+Day|tariff\s+shock|"
    r"SVB\s+collapse|debt\s+ceiling\s+standoff|government\s+shutdown"
    r")\b",
    re.IGNORECASE,
)

# 구체적 수치 (분수 금리 3¾, 소수, 퍼센트, bp, 달러/조 단위 등)
_SPECIFIC_NUMBERS_RE = re.compile(
    r"(?:\$\s*)?\b\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[¼½¾⅛⅜⅝⅞])?"
    r"(?:\s*(?:to|[-–—])\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[¼½¾⅛⅜⅝⅞])?)?"
    r"\s*(?:%|percent(?:age\s+points?)?|basis\s+points?|bps|trillion|billion|million|thousand)?\b",
    re.IGNORECASE,
)

# 문장 분할 보호용 약어
_ABBREV_PLACEHOLDER_MAP: tuple[tuple[str, str], ...] = (
    ("U.S.", "US_ABBR"),
    ("U.K.", "UK_ABBR"),
    ("E.U.", "EU_ABBR"),
    ("Mr.", "Mr_ABBR"),
    ("Ms.", "Ms_ABBR"),
    ("Mrs.", "Mrs_ABBR"),
    ("Dr.", "Dr_ABBR"),
    ("St.", "St_ABBR"),
    ("No.", "No_ABBR"),
    ("vs.", "vs_ABBR"),
    ("e.g.", "eg_ABBR"),
    ("i.e.", "ie_ABBR"),
    ("a.m.", "am_ABBR"),
    ("p.m.", "pm_ABBR"),
    ("Inc.", "Inc_ABBR"),
    ("Corp.", "Corp_ABBR"),
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(\[])")


def strip_page_artifacts(text: str) -> str:
    """PDF 추출 시 삽입된 페이지 번호/헤더 줄을 제거합니다."""
    if not text:
        return ""
    kept: list[str] = []
    for line in text.split("\n"):
        if _PAGE_HEADER_RE.match(line.strip()):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def split_paragraphs(text: str, *, min_chars: int = 40) -> list[str]:
    """문서를 분석 단위 문단 리스트로 분할합니다."""
    cleaned = strip_page_artifacts(text)
    if not cleaned:
        return []
    raw_paras = re.split(r"\n\s*\n", cleaned)
    out: list[str] = []
    for p in raw_paras:
        norm = re.sub(r"\s+", " ", p).strip()
        if len(norm) >= min_chars:
            out.append(norm)
    return out


def split_sentences(text: str, *, min_chars: int = 20) -> list[str]:
    """약어를 보호하면서 텍스트를 문장 단위로 분할합니다."""
    cleaned = strip_page_artifacts(text)
    if not cleaned:
        return []
    # 줄바꿈을 공백으로 정규화하되 문단 경계는 마침표 뒤 공백 유지
    work = re.sub(r"\s+", " ", cleaned).strip()
    for orig, token in _ABBREV_PLACEHOLDER_MAP:
        work = work.replace(orig, token)

    parts = _SENT_SPLIT_RE.split(work)
    out: list[str] = []
    for s in parts:
        restored = s
        for orig, token in _ABBREV_PLACEHOLDER_MAP:
            restored = restored.replace(token, orig)
        restored = restored.strip()
        if len(restored) >= min_chars:
            out.append(restored)
    return out


def mask_text(text: str) -> str:
    """Glasserman & Lin (2023) 익명화 델타 검증용 마스킹을 적용합니다.

    마스킹 대상:
    1) 사건 고유명사 -> [EVENT]
    2) 연준 의장·위원·기자 인물명 -> [OFFICIAL]
    3) 연도·월명·분기 -> [YEAR], [MONTH], [QUARTER]
    4) 구체적 지표 수치(금리/물가/금액 등) -> [NUM]
    """
    if not text:
        return ""
    masked = _EVENT_PROPER_NOUNS_RE.sub("[EVENT]", text)
    masked = _UPPER_SPEAKER_LABEL_RE.sub("[SPEAKER].", masked)
    masked = _FED_OFFICIALS_RE.sub("[OFFICIAL]", masked)
    masked = _QUARTERS_RE.sub("[QUARTER]", masked)
    masked = _YEARS_RE.sub("[YEAR]", masked)
    masked = _MONTHS_RE.sub("[MONTH]", masked)
    masked = _SPECIFIC_NUMBERS_RE.sub(
        lambda m: "[NUM]" if m.group(0).strip() else m.group(0),
        masked,
    )
    masked = re.sub(r"(?:\[NUM\]\s*){2,}", "[NUM] ", masked)
    masked = re.sub(r"(?:\[OFFICIAL\]\s*){2,}", "[OFFICIAL] ", masked)
    masked = re.sub(r"[ \t]{2,}", " ", masked)
    return masked.strip()


def build_interim_corpus(sections_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """섹션 문서 테이블에서 문장/문단 단위의 `raw` 및 `masked` 2변종 코퍼스를 생성합니다.

    Returns:
        (sentences_df, paragraphs_df)
    """
    sent_rows: list[dict[str, Any]] = []
    para_rows: list[dict[str, Any]] = []

    for row in sections_df.itertuples(index=False):
        event_id = str(row.event_id)
        legacy_id = str(getattr(row, "legacy_event_id", event_id))
        event_type = str(row.event_type)
        event_date = str(row.event_date)
        section = str(row.section)
        text = str(row.text or "")
        if not text.strip():
            continue

        for p_idx, para in enumerate(split_paragraphs(text)):
            para_rows.append(
                {
                    "event_id": event_id,
                    "legacy_event_id": legacy_id,
                    "event_type": event_type,
                    "event_date": event_date,
                    "section": section,
                    "para_idx": p_idx,
                    "text_raw": para,
                    "text_masked": mask_text(para),
                }
            )

        for s_idx, sent in enumerate(split_sentences(text)):
            sent_rows.append(
                {
                    "event_id": event_id,
                    "legacy_event_id": legacy_id,
                    "event_type": event_type,
                    "event_date": event_date,
                    "section": section,
                    "sent_idx": s_idx,
                    "text_raw": sent,
                    "text_masked": mask_text(sent),
                }
            )

    sentences_df = pd.DataFrame(sent_rows)
    paragraphs_df = pd.DataFrame(para_rows)
    return sentences_df, paragraphs_df
