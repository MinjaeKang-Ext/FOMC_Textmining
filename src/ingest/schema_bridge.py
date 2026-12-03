"""기존 `fomc_event_study` 산출물과 연구 설계서 표준 `events` 스키마 간의 브릿지 모듈.

기능:
1. 기존 `fomc_events.parquet` (`2011-04-27_decision` 등) -> 연구 설계서 p.7 표준 `events` 스키마:
   - `event_id` (`YYYYMMDD_PRESSER` / `YYYYMMDD_STMT` / `YYYYMMDD_MINUTES` / `YYYYMMDD_SPEECH` 등)
   - `legacy_event_id` (기존 `event_window_*`, `fedwatch_*`, `reddit_*`와 무손실 조인 키)
   - `event_date`, `effective_trading_date`, `event_release_ts` (UTC ISO8601)
   - `event_type` ∈ {STMT, PRESSER, MINUTES, SPEECH, TESTIMONY, BEIGEBOOK}
   - `speaker`, `is_scheduled`, `linked_meeting_id`, `blackout_flag`
2. 기자회견(`PRESSER`) 전문의 Opening(모두발언) vs Q&A(질의응답) 자동 분리 (`all`, `opening`, `qa`)
   - PDF p.6: 모두발언은 사전 유출·각본화되어 정보가 적고 Q&A에 서프라이즈가 집중됨
3. 연설(`SPEECH`), 의회 증언(`TESTIMONY`), 베이지북(`BEIGEBOOK`) 확장 이벤트 병합 지원 (Bauer & Swanson)
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

ET_TZ = ZoneInfo("America/New_York")

EVENT_TYPES: tuple[str, ...] = (
    "STMT",
    "PRESSER",
    "MINUTES",
    "SPEECH",
    "TESTIMONY",
    "BEIGEBOOK",
)

# 기자회견 화자(의장 vs 기자/모더레이터) 판별 정규식
_CHAIR_SPEAKER_RE = re.compile(
    r"^(?:CHAIR(?:MAN)?\s+([A-Z][A-Z\-']+))\.",
    re.MULTILINE,
)
_QA_TRANSITION_RE = re.compile(
    r"^(?!(?:CHAIR(?:MAN)?\s+[A-Z]+|FINAL|PAGE)\b)"
    r"(?:QUESTION|MODERATOR|REPORTER|MR\.?\s+[A-Z]+|MS\.?\s+[A-Z]+|"
    r"[A-Z][A-Z\-\'\.]+(?:\s+[A-Z][A-Z\-\'\.]+){1,3})\.",
    re.MULTILINE,
)
_TAKE_QUESTIONS_RE = re.compile(
    r"(?:glad|happy|pleased|ready)\s+to\s+take\s+(?:your\s+)?questions\.?",
    re.IGNORECASE,
)

# FOMC 의장 임기 기준 기본 매핑 (텍스트 내 의장 표기가 없을 때 폴백)
_CHAIR_BY_DATE: tuple[tuple[str, str], ...] = (
    ("2014-01-31", "Ben Bernanke"),
    ("2018-02-04", "Janet Yellen"),
    ("2026-05-15", "Jerome Powell"),
    ("2099-12-31", "Kevin Warsh"),
)

_CHAIR_SURNAME_MAP: dict[str, str] = {
    "BERNANKE": "Ben Bernanke",
    "YELLEN": "Janet Yellen",
    "POWELL": "Jerome Powell",
    "WARSH": "Kevin Warsh",
}


def detect_chair_speaker(text: str, release_date: str) -> str:
    """기자회견/성명 텍스트 또는 날짜에서 연준 의장 이름을 식별합니다."""
    if text:
        m = _CHAIR_SPEAKER_RE.search(text[:6000])
        if m:
            surname = m.group(1).upper()
            return _CHAIR_SURNAME_MAP.get(surname, surname.title())
    for cutoff, name in _CHAIR_BY_DATE:
        if release_date <= cutoff:
            return name
    return "FOMC Chair"


def to_standard_event_id(release_date: str, event_type: str, suffix: str | None = None) -> str:
    """연구 설계서 p.7 형식(`YYYYMMDD_STMT` 등)의 표준 `event_id`를 생성합니다."""
    compact = str(release_date).replace("-", "")[:8]
    base = f"{compact}_{event_type.upper()}"
    return f"{base}_{suffix}" if suffix else base


def compute_blackout_flag(
    event_date_str: str,
    scheduled_meeting_dates: Iterable[str],
    *,
    event_type: str = "",
) -> bool:
    """연준 공식 블랙아웃 기간(정례 FOMC 회의 2번째 토요일 00:00 ~ 회의 종료 익일) 내 여부 판정.

    참고: 정례 FOMC 발표 자체(`STMT`, `PRESSER`)는 블랙아웃 기간 종료 시점이므로 False 처리하고,
    연설(`SPEECH`)·증언(`TESTIMONY`)·의사록 등 외부 커뮤니케이션이 회의 직전 10일 이내에 발생했는지 플래그합니다.
    """
    if event_type.upper() in ("STMT", "PRESSER"):
        return False
    ev_d = date.fromisoformat(str(event_date_str)[:10])
    for m_str in scheduled_meeting_dates:
        m_d = date.fromisoformat(str(m_str)[:10])
        # 통상 수요일 종료 기준, 2번째 직전 토요일은 약 11일 전 (화/수 회의 기준 10~11일 전)
        blackout_start = m_d - timedelta(days=11)
        blackout_end = m_d + timedelta(days=1)
        if blackout_start <= ev_d <= blackout_end:
            return True
    return False


def split_presser_opening_and_qa(text: str) -> tuple[str, str]:
    """기자회견 전문을 모두발언(`opening`)과 질의응답(`qa`)으로 분리합니다.

    96건의 연준 기자회견 PDF(2011~2026) 전건에서 검증된 2단계 경계 탐지:
    1) 최초 의장 발화 이후 첫 번째 비-의장 화자(기자명/`QUESTION.`/`MODERATOR.`) 출현 지점
    2) 폴백: "happy/glad to take your questions" 문구 직후 지점
    """
    if not text or not text.strip():
        return "", ""

    m_chair = _CHAIR_SPEAKER_RE.search(text)
    search_start = m_chair.end() if m_chair else 0

    m_qa = _QA_TRANSITION_RE.search(text, search_start)
    if m_qa:
        split_pos = m_qa.start()
        return text[:split_pos].strip(), text[split_pos:].strip()

    m_phrase = _TAKE_QUESTIONS_RE.search(text, search_start)
    if m_phrase:
        split_pos = m_phrase.end()
        return text[:split_pos].strip(), text[split_pos:].strip()

    # 경계를 찾지 못한 경우 전체를 opening으로 두고 qa는 빈 문자열
    return text.strip(), ""


def _default_release_ts_utc(release_date: str, event_type: str) -> str:
    """이벤트 유형별 공식 공개 시각(미국 동부 ET)을 UTC ISO8601 문자열로 변환합니다."""
    et = event_type.upper()
    if release_date == "2020-03-15":
        hour, minute = 17, 0
    elif et == "PRESSER":
        hour, minute = 14, 30
    elif et in ("STMT", "MINUTES", "BEIGEBOOK"):
        hour, minute = 14, 0
    else:
        hour, minute = 12, 0
    dt_et = datetime.fromisoformat(f"{release_date}T{hour:02d}:{minute:02d}:00").replace(tzinfo=ET_TZ)
    return dt_et.astimezone(timezone.utc).isoformat()


def build_standard_events_and_sections(
    fomc_events_df: pd.DataFrame,
    fomc_documents_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """기존 `fomc_events`·`fomc_documents`를 연구 설계서 표준 `events` 및 섹션 문서 테이블로 변환합니다.

    Returns:
        (events_std_df, sections_df)
        - events_std_df: PDF p.7 `events` 스키마 + `legacy_event_id` / `effective_trading_date` / `event_release_ts`
        - sections_df: `(event_id, legacy_event_id, section ∈ {all, opening, qa}, text, char_count, word_count)`
    """
    doc_map: dict[str, str] = dict(
        zip(
            fomc_documents_df["event_id"].astype(str),
            fomc_documents_df["text"].fillna("").astype(str),
        )
    )

    scheduled_meetings = (
        fomc_events_df[
            (fomc_events_df["event_type"] == "decision_day")
            & (~fomc_events_df["is_unscheduled"].astype(bool))
        ]["release_date"]
        .astype(str)
        .tolist()
    )

    ev_rows: list[dict[str, object]] = []
    sec_rows: list[dict[str, object]] = []

    for row in fomc_events_df.itertuples(index=False):
        legacy_id = str(row.event_id)
        doc_source = str(row.doc_source)
        rel_date = str(row.release_date)
        eff_date = str(row.effective_trading_date)
        meeting_id = str(row.meeting_id)
        is_sched = not bool(row.is_unscheduled)
        text = doc_map.get(legacy_id, "")

        if doc_source == "press_conference":
            std_type = "PRESSER"
            speaker = detect_chair_speaker(text, rel_date)
        elif doc_source == "statement_fallback":
            std_type = "STMT"
            speaker = "FOMC"
        elif doc_source == "minutes":
            std_type = "MINUTES"
            speaker = "FOMC"
        else:
            std_type = "STMT"
            speaker = "FOMC"

        std_event_id = to_standard_event_id(rel_date, std_type)
        release_ts = _default_release_ts_utc(rel_date, std_type)
        blackout = compute_blackout_flag(rel_date, scheduled_meetings, event_type=std_type)

        ev_rows.append(
            {
                "event_id": std_event_id,
                "legacy_event_id": legacy_id,
                "event_date": rel_date,
                "effective_trading_date": eff_date,
                "event_release_ts": release_ts,
                "event_type": std_type,
                "doc_source": doc_source,
                "speaker": speaker,
                "is_scheduled": is_sched,
                "linked_meeting_id": meeting_id,
                "blackout_flag": blackout,
                "trading_day_idx": int(row.trading_day_idx) if pd.notna(row.trading_day_idx) else None,
                "ndx100_coverage_ratio": (
                    float(row.ndx100_coverage_ratio)
                    if hasattr(row, "ndx100_coverage_ratio") and pd.notna(row.ndx100_coverage_ratio)
                    else None
                ),
            }
        )

        # 문서 섹션 테이블: 기본 all + 기자회견(PRESSER)은 opening / qa 분리 저장
        def _add_sec(sec_name: str, sec_text: str) -> None:
            sec_rows.append(
                {
                    "event_id": std_event_id,
                    "legacy_event_id": legacy_id,
                    "event_type": std_type,
                    "event_date": rel_date,
                    "effective_trading_date": eff_date,
                    "section": sec_name,
                    "text": sec_text,
                    "char_count": len(sec_text),
                    "word_count": len(sec_text.split()) if sec_text else 0,
                }
            )

        _add_sec("all", text)
        if std_type == "PRESSER" and text:
            opening_txt, qa_txt = split_presser_opening_and_qa(text)
            _add_sec("opening", opening_txt)
            _add_sec("qa", qa_txt)

    events_std = pd.DataFrame(ev_rows).sort_values(["event_date", "event_id"]).reset_index(drop=True)
    sections_df = pd.DataFrame(sec_rows).sort_values(["event_date", "event_id", "section"]).reset_index(drop=True)
    return events_std, sections_df


def append_external_events(
    events_std_df: pd.DataFrame,
    sections_df: pd.DataFrame,
    external_df: pd.DataFrame,
    trading_calendar: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """연설(SPEECH)·증언(TESTIMONY)·베이지북(BEIGEBOOK) 등 외부 수집 문서를 표준 스키마에 병합합니다.

    `external_df` 필수 컬럼: `event_date`, `event_type`, `speaker`, `text`
    선택 컬럼: `is_scheduled`, `linked_meeting_id`, `event_release_ts`
    """
    if external_df is None or external_df.empty:
        return events_std_df, sections_df

    cal = sorted(set(trading_calendar))
    cal_idx = {d: i for i, d in enumerate(cal)}
    scheduled_meetings = (
        events_std_df[
            events_std_df["event_type"].isin(["STMT", "PRESSER"])
            & events_std_df["is_scheduled"].astype(bool)
        ]["event_date"]
        .astype(str)
        .tolist()
    )

    existing_ids = set(events_std_df["event_id"].astype(str))
    new_ev_rows: list[dict[str, object]] = []
    new_sec_rows: list[dict[str, object]] = []

    for idx, r in enumerate(external_df.itertuples(index=False)):
        ev_date = str(r.event_date)[:10]
        ev_type = str(r.event_type).upper()
        if ev_type not in EVENT_TYPES:
            raise ValueError(f"지원하지 않는 event_type입니다: {ev_type} (허용: {EVENT_TYPES})")

        speaker = str(getattr(r, "speaker", "") or "Fed Official")
        text = str(getattr(r, "text", "") or "")
        is_sched = bool(getattr(r, "is_scheduled", True))
        linked = str(getattr(r, "linked_meeting_id", "") or "")

        # 같은 날짜에 복수 연설이 있을 경우 고유 접미사 부여
        cand_id = to_standard_event_id(ev_date, ev_type)
        suffix_num = 1
        while cand_id in existing_ids:
            suffix_num += 1
            cand_id = to_standard_event_id(ev_date, ev_type, suffix=f"{suffix_num:02d}")
        existing_ids.add(cand_id)

        # 거래일 캘린더 매핑
        pos = next((i for i, d in enumerate(cal) if d >= ev_date), len(cal) - 1)
        eff_date = cal[pos]
        rel_ts = str(getattr(r, "event_release_ts", "") or _default_release_ts_utc(ev_date, ev_type))
        blackout = compute_blackout_flag(ev_date, scheduled_meetings, event_type=ev_type)

        new_ev_rows.append(
            {
                "event_id": cand_id,
                "legacy_event_id": cand_id,
                "event_date": ev_date,
                "effective_trading_date": eff_date,
                "event_release_ts": rel_ts,
                "event_type": ev_type,
                "doc_source": ev_type.lower(),
                "speaker": speaker,
                "is_scheduled": is_sched,
                "linked_meeting_id": linked,
                "blackout_flag": blackout,
                "trading_day_idx": cal_idx.get(eff_date),
                "ndx100_coverage_ratio": None,
            }
        )
        new_sec_rows.append(
            {
                "event_id": cand_id,
                "legacy_event_id": cand_id,
                "event_type": ev_type,
                "event_date": ev_date,
                "effective_trading_date": eff_date,
                "section": "all",
                "text": text,
                "char_count": len(text),
                "word_count": len(text.split()) if text else 0,
            }
        )

    out_ev = pd.concat([events_std_df, pd.DataFrame(new_ev_rows)], ignore_index=True)
    out_ev = out_ev.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    out_sec = pd.concat([sections_df, pd.DataFrame(new_sec_rows)], ignore_index=True)
    out_sec = out_sec.sort_values(["event_date", "event_id", "section"]).reset_index(drop=True)
    return out_ev, out_sec
