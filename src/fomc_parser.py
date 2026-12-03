"""FOMC PDF 원문(Press Conference / Statement / Published Minutes) 파싱 및 이벤트 마스터 생성 모듈.

기능:
1. FOMC Transcript/Press_Conference/ 스캔
   - FOMCpresconfYYYYMMDD.pdf -> decision_day (doc_source="press_conference")
   - monetaryYYYYMMDDa1.pdf   -> decision_day (doc_source="statement_fallback")
   - Statement(20110809~20151028).pdf -> (YYYYMMDD-statement) 마커 기준 18건 자동 분할
2. FOMC Transcript/Published_Minutes/ 스캔
   - fomcminutesYYYYMMDD_published_YYYY-MM-DD.pdf -> minutes_release (doc_source="minutes")
   - 실제 가격 반응 기준일은 회의일이 아닌 published_YYYY-MM-DD(공개일) 사용
3. 거래일 캘린더 매핑
   - 주말/공휴일 발표(예: 2020-03-15 일요일 긴급 인하)는 직후 첫 거래일(2020-03-16)로 자동 매핑
   - 인접 FOMC 이벤트 간 거래일 거리 및 ±2/±5/±10/±20 겹침 플래그 계산
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# 연준 파일명 기준 회의일 표기 불일치 보정 (예: 2012년 10월 23~24일 회의)
# Statement는 회의 종료일(2012-10-24) 기준, Minutes 파일명은 시작일(2012-10-23) 표기
MINUTES_MEETING_ID_ALIASES: dict[str, str] = {
    "2012-10-23": "2012-10-24",
}

# 비정례(긴급) FOMC 회의 목록 (decision_day 기준)
UNSCHEDULED_MEETINGS: set[str] = {
    "2020-03-03",
    "2020-03-15",
}

PRESCONF_RE = re.compile(r"^FOMCpresconf(\d{8})\.pdf$", re.IGNORECASE)
MONETARY_RE = re.compile(r"^monetary(\d{8})[a-z0-9]*\.pdf$", re.IGNORECASE)
MINUTES_RE = re.compile(
    r"^fomcminutes(\d{8})_published_(\d{4}-\d{2}-\d{2})\.pdf$",
    re.IGNORECASE,
)
STATEMENT_BUNDLE_MARKER_RE = re.compile(r"\((\d{8})-statement\)", re.IGNORECASE)


def _fmt_yyyymmdd(raw: str) -> str:
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"


def clean_extracted_text(text: str) -> str:
    """PDF 추출 텍스트를 NLP/텍스트마이닝용으로 정규화합니다."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    # 각 줄 앞뒤 불필요한 공백 제거 및 다중 공백 정리
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    # 3줄 이상 연속 빈 줄을 2줄(단락 구분)로 축약
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_text(pdf_path: Path) -> tuple[str, int]:
    """단일 PDF에서 전체 텍스트와 페이지 수를 추출합니다."""
    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    full_text = clean_extracted_text("\n\n".join(pages))
    return full_text, len(reader.pages)


def split_statement_bundle(pdf_path: Path) -> list[dict[str, object]]:
    """합본 Statement PDF에서 `(YYYYMMDD-statement)` 마커 기준으로 개별 성명서를 분할합니다."""
    reader = PdfReader(str(pdf_path))
    raw_pages = [(page.extract_text() or "") for page in reader.pages]
    full_raw = "\n".join(raw_pages)
    markers = list(STATEMENT_BUNDLE_MARKER_RE.finditer(full_raw))
    if not markers:
        raise ValueError(f"성명서 날짜 마커 `(YYYYMMDD-statement)`를 찾지 못했습니다: {pdf_path}")

    items: list[dict[str, object]] = []
    for idx, match in enumerate(markers):
        yyyymmdd = match.group(1)
        start = match.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(full_raw)
        chunk_text = clean_extracted_text(full_raw[start:end])
        date_str = _fmt_yyyymmdd(yyyymmdd)
        items.append(
            {
                "meeting_id": date_str,
                "raw_meeting_date": date_str,
                "release_date": date_str,
                "text": chunk_text,
                "page_count": len(reader.pages),
            }
        )
    # 시간순(오래된 날짜 -> 최신 날짜) 정렬
    items.sort(key=lambda x: str(x["release_date"]))
    return items


@dataclass
class FOMCParseResult:
    """FOMC PDF 파싱 및 거래일 매핑 결과."""

    events_df: pd.DataFrame
    documents_df: pd.DataFrame


def parse_fomc_transcripts(
    transcript_dir: Path,
    trading_calendar: Iterable[str],
    *,
    extract_text: bool = True,
    windows: tuple[int, ...] = (2, 5, 10, 20),
) -> FOMCParseResult:
    """`FOMC Transcript/` 내 모든 PDF를 파싱하여 이벤트/문서 테이블을 구축합니다.

    Args:
        transcript_dir: `Press_Conference/`, `Published_Minutes/`를 포함한 루트 폴더
        trading_calendar: 미국 정규장 거래일 목록(`YYYY-MM-DD`, 정렬된 문자열 시퀀스)
        extract_text: True이면 모든 PDF 텍스트 추출 및 합본 18건 분할 수행
        windows: 인접 이벤트 겹침 여부를 계산할 양측 거래일 윈도우 목록
    """
    pc_dir = transcript_dir / "Press_Conference"
    min_dir = transcript_dir / "Published_Minutes"
    if not pc_dir.exists() or not min_dir.exists():
        raise FileNotFoundError(
            f"Press_Conference 또는 Published_Minutes 폴더를 찾을 수 없습니다: {transcript_dir}"
        )

    cal_sorted = sorted({str(d).strip() for d in trading_calendar if str(d).strip()})
    if not cal_sorted:
        raise ValueError("trading_calendar가 비어 있습니다.")
    cal_index = {d: i for i, d in enumerate(cal_sorted)}

    records: list[dict[str, object]] = []

    # 1) Press_Conference 폴더 파싱 (기자회견 + 비기자회견 성명서)
    for pdf_path in sorted(pc_dir.iterdir()):
        if not pdf_path.is_file() or pdf_path.name.startswith(".") or pdf_path.suffix.lower() != ".pdf":
            continue

        rel_path = str(pdf_path.relative_to(transcript_dir.parent)) if transcript_dir.parent in pdf_path.parents else str(pdf_path)

        if pdf_path.name.lower().startswith("statement("):
            bundle_items = split_statement_bundle(pdf_path)
            logger.info("합본 성명서 분할 완료: %s -> %d건", pdf_path.name, len(bundle_items))
            for item in bundle_items:
                meeting_id = str(item["meeting_id"])
                text = str(item["text"]) if extract_text else ""
                records.append(
                    {
                        "event_id": f"{meeting_id}_decision",
                        "meeting_id": meeting_id,
                        "raw_meeting_date": str(item["raw_meeting_date"]),
                        "event_type": "decision_day",
                        "doc_source": "statement_fallback",
                        "release_date": str(item["release_date"]),
                        "has_press_conf": False,
                        "is_unscheduled": meeting_id in UNSCHEDULED_MEETINGS,
                        "is_split_from_bundle": True,
                        "file_path": rel_path,
                        "page_count": int(item["page_count"]),
                        "text": text,
                    }
                )
            continue

        m_pc = PRESCONF_RE.match(pdf_path.name)
        m_mon = MONETARY_RE.match(pdf_path.name)
        if m_pc:
            meeting_id = _fmt_yyyymmdd(m_pc.group(1))
            doc_source = "press_conference"
            has_pc = True
        elif m_mon:
            meeting_id = _fmt_yyyymmdd(m_mon.group(1))
            doc_source = "statement_fallback"
            has_pc = False
        else:
            logger.warning("알 수 없는 Press_Conference 파일 패턴 건너뜀: %s", pdf_path.name)
            continue

        if extract_text:
            text, page_count = extract_pdf_text(pdf_path)
        else:
            text, page_count = "", 0

        records.append(
            {
                "event_id": f"{meeting_id}_decision",
                "meeting_id": meeting_id,
                "raw_meeting_date": meeting_id,
                "event_type": "decision_day",
                "doc_source": doc_source,
                "release_date": meeting_id,
                "has_press_conf": has_pc,
                "is_unscheduled": meeting_id in UNSCHEDULED_MEETINGS,
                "is_split_from_bundle": False,
                "file_path": rel_path,
                "page_count": page_count,
                "text": text,
            }
        )

    # 회의별 기자회견 보유 여부 맵 (minutes 행에도 메타 전파용)
    meeting_has_pc: dict[str, bool] = {
        str(r["meeting_id"]): bool(r["has_press_conf"])
        for r in records
        if r["event_type"] == "decision_day"
    }

    # 2) Published_Minutes 폴더 파싱
    for pdf_path in sorted(min_dir.iterdir()):
        if not pdf_path.is_file() or pdf_path.name.startswith(".") or pdf_path.suffix.lower() != ".pdf":
            continue

        m_min = MINUTES_RE.match(pdf_path.name)
        if not m_min:
            logger.warning("알 수 없는 Published_Minutes 파일 패턴 건너뜀: %s", pdf_path.name)
            continue

        raw_meeting_date = _fmt_yyyymmdd(m_min.group(1))
        meeting_id = MINUTES_MEETING_ID_ALIASES.get(raw_meeting_date, raw_meeting_date)
        release_date = m_min.group(2)
        rel_path = str(pdf_path.relative_to(transcript_dir.parent)) if transcript_dir.parent in pdf_path.parents else str(pdf_path)

        if extract_text:
            text, page_count = extract_pdf_text(pdf_path)
        else:
            text, page_count = "", 0

        records.append(
            {
                "event_id": f"{meeting_id}_minutes",
                "meeting_id": meeting_id,
                "raw_meeting_date": raw_meeting_date,
                "event_type": "minutes_release",
                "doc_source": "minutes",
                "release_date": release_date,
                "has_press_conf": meeting_has_pc.get(meeting_id, False),
                "is_unscheduled": meeting_id in UNSCHEDULED_MEETINGS,
                "is_split_from_bundle": False,
                "file_path": rel_path,
                "page_count": page_count,
                "text": text,
            }
        )

    if not records:
        raise ValueError(f"파싱된 FOMC 이벤트가 없습니다: {transcript_dir}")

    df = pd.DataFrame(records)

    # 중복 event_id 검증
    dups = df[df.duplicated(subset=["event_id"], keep=False)]
    if not dups.empty:
        raise ValueError(f"중복된 event_id가 발견되었습니다: {dups['event_id'].tolist()}")

    # 3) 거래일 캘린더 매핑: release_date 이상인 첫 번째 미국 거래일
    cal_arr = np.array(cal_sorted)
    eff_dates: list[str] = []
    eff_indices: list[int] = []
    for rel_d in df["release_date"]:
        pos = int(np.searchsorted(cal_arr, rel_d, side="left"))
        if pos >= len(cal_sorted):
            raise ValueError(
                f"발표일 {rel_d} 이후의 거래일이 가격 데이터 캘린더(최대 {cal_sorted[-1]})에 없습니다."
            )
        eff_d = cal_sorted[pos]
        eff_dates.append(eff_d)
        eff_indices.append(cal_index[eff_d])

    df["effective_trading_date"] = eff_dates
    df["trading_day_idx"] = eff_indices
    df["release_dow"] = pd.to_datetime(df["release_date"]).dt.day_name().str[:3]
    df["is_non_trading_day_release"] = df["release_date"] != df["effective_trading_date"]

    # 텍스트 통계
    df["char_count"] = df["text"].str.len().astype(int)
    df["word_count"] = df["text"].apply(lambda s: len(s.split()) if isinstance(s, str) and s else 0).astype(int)
    df["text_sha256"] = df["text"].apply(
        lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest() if isinstance(s, str) and s else ""
    )

    # 시간순 정렬 (같은 날이면 decision_day 우선)
    type_order = {"decision_day": 0, "minutes_release": 1}
    df["_type_order"] = df["event_type"].map(type_order).fillna(9)
    df = df.sort_values(["effective_trading_date", "_type_order", "event_id"]).reset_index(drop=True)
    df = df.drop(columns=["_type_order"])

    # 4) 인접 이벤트 간 거래일 거리 및 윈도우 겹침 플래그
    idx_series = df["trading_day_idx"].to_numpy()
    prev_dist = np.full(len(df), np.nan)
    next_dist = np.full(len(df), np.nan)
    if len(df) > 1:
        prev_dist[1:] = idx_series[1:] - idx_series[:-1]
        next_dist[:-1] = idx_series[1:] - idx_series[:-1]

    df["tdays_since_prev_event"] = pd.Series(prev_dist).astype("Int64")
    df["tdays_to_next_event"] = pd.Series(next_dist).astype("Int64")

    # 동일 event_type 간 거리도 계산
    prev_same = pd.Series(index=df.index, dtype="Int64")
    next_same = pd.Series(index=df.index, dtype="Int64")
    for etype, grp in df.groupby("event_type", sort=False):
        g_idx = grp["trading_day_idx"].to_numpy()
        g_pos = grp.index.to_numpy()
        if len(g_idx) > 1:
            prev_same.loc[g_pos[1:]] = g_idx[1:] - g_idx[:-1]
            next_same.loc[g_pos[:-1]] = g_idx[1:] - g_idx[:-1]
    df["tdays_since_prev_same_type"] = prev_same
    df["tdays_to_next_same_type"] = next_same

    for w in windows:
        near_prev = df["tdays_since_prev_event"].notna() & (df["tdays_since_prev_event"] <= w)
        near_next = df["tdays_to_next_event"].notna() & (df["tdays_to_next_event"] <= w)
        df[f"has_other_event_within_{w}d"] = (near_prev | near_next).astype(bool)

    # 메타 테이블(가벼움) vs 원문 텍스트 테이블 분리
    meta_cols = [
        "event_id",
        "meeting_id",
        "raw_meeting_date",
        "event_type",
        "doc_source",
        "release_date",
        "release_dow",
        "effective_trading_date",
        "trading_day_idx",
        "is_non_trading_day_release",
        "has_press_conf",
        "is_unscheduled",
        "is_split_from_bundle",
        "tdays_since_prev_event",
        "tdays_to_next_event",
        "tdays_since_prev_same_type",
        "tdays_to_next_same_type",
        *[f"has_other_event_within_{w}d" for w in windows],
        "file_path",
        "page_count",
        "char_count",
        "word_count",
        "text_sha256",
    ]
    doc_cols = [
        "event_id",
        "meeting_id",
        "event_type",
        "doc_source",
        "release_date",
        "effective_trading_date",
        "file_path",
        "page_count",
        "char_count",
        "word_count",
        "text_sha256",
        "text",
    ]

    events_df = df[meta_cols].copy()
    documents_df = df[doc_cols].copy()
    return FOMCParseResult(events_df=events_df, documents_df=documents_df)
