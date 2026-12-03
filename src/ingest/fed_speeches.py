"""federalreserve.gov 공식 연준 위원 연설(SPEECH) 및 의회 증언(TESTIMONY) 수집 모듈.

연구 설계서 p.4, p.6, p.11, p.13 연결:
- Bauer & Swanson 근거: 정례 FOMC(251건)만으로는 Purged Walk-Forward OOS 표본이 부족하므로
  연준 이사·의장 연설(`SPEECH`)과 의회 증언(`TESTIMONY`)을 이벤트 유니버스에 확장 (목표 1,000건+).
- Fernández-Fuertes (2025) 3층 사전기대: 블랙아웃 개시 전 위원 연설(`blackout_flag == False`)을
  다음 FOMC 회의의 사전 공개 컨텍스트로 공급.

설계 특징:
1. 듀얼 디스커버리 (JSON 피드 우선 + 연도별 HTML 아카이브 보완/폴백):
   - JSON: `https://www.federalreserve.gov/json/ne-speeches.json`, `ne-testimony.json`
   - HTML: `https://www.federalreserve.gov/newsevents/speech/{year}-speeches.htm` (구형 `{year}speech.htm`),
           `https://www.federalreserve.gov/newsevents/testimony/{year}-testimony.htm` (구형 `{year}testimony.htm`)
2. 외부 HTML 파싱 라이브러리 없이 표준 `html.parser` + `requests` + `pypdf`(PDF 폴백)로 동작.
3. 체크포인트 기반 이어받기(`checkpoint.json`), 정중한 속도 제한, 지수 백오프 재시도.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Literal
from urllib.parse import urljoin, urlsplit

import pandas as pd
import requests
from pypdf import PdfReader
from tqdm import tqdm

logger = logging.getLogger(__name__)

FED_BASE = "https://www.federalreserve.gov"
FED_HOSTS = {"www.federalreserve.gov", "federalreserve.gov"}

JSON_FEEDS: dict[str, str] = {
    "SPEECH": f"{FED_BASE}/json/ne-speeches.json",
    "TESTIMONY": f"{FED_BASE}/json/ne-testimony.json",
}

SPEECH_LINK_RE = re.compile(
    r"/newsevents/speech/([a-z\-]+?)(\d{8})([a-z0-9]*)\.(htm|html|pdf)$",
    re.IGNORECASE,
)
TESTIMONY_LINK_RE = re.compile(
    r"/newsevents/testimony/([a-z\-]+?)(\d{8})([a-z0-9]*)\.(htm|html|pdf)$",
    re.IGNORECASE,
)
DATE_TEXT_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s+\d{4}\b",
    re.IGNORECASE,
)
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

# 연준 의장·부의장 판별 (중요도 필터/분석용 메타)
CHAIR_ROLE_RE = re.compile(r"\b(?:Chair(?:man|woman)?|Vice\s+Chair)\b", re.IGNORECASE)

# HTML 본문 추출 시 제외할 보일러플레이트 문구
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:Return\s+to\s+text|Return\s+to\s+top|Last\s+Update:|Watch\s+Live|"
    r"Accessible\s+Keys|Share|Print|Related\s+Content|Board\s+of\s+Governors\s+of\s+the\s+Federal\s+Reserve|"
    r"For\s+release\s+at\s+\d+|Accessible\s+version|View\s+speech\s+charts|"
    r"Please\s+enable\s+JavaScript)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FedCommItem:
    """수집 대상 연준 연설/의회 증언 단일 항목 메타데이터."""

    doc_key: str           # 예: speech_powell20240823a
    event_date: str        # YYYY-MM-DD
    event_type: Literal["SPEECH", "TESTIMONY"]
    speaker: str
    title: str
    location: str
    url: str
    source_feed: str


class _RateLimiter:
    def __init__(self, calls_per_sec: float) -> None:
        self.min_interval = 1.0 / max(calls_per_sec, 0.1)
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


def _parse_any_date(raw: str | None) -> str | None:
    """다양한 날짜 표기('8/23/2024', 'August 23, 2024', '2024-08-23')를 YYYY-MM-DD로 정규화합니다."""
    if not raw:
        return None
    s = str(raw).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    m_sl = SLASH_DATE_RE.search(s)
    if m_sl:
        mm, dd, yyyy = int(m_sl.group(1)), int(m_sl.group(2)), int(m_sl.group(3))
        return f"{yyyy:04d}-{mm:02d}-{dd:02d}"
    m_txt = DATE_TEXT_RE.search(s)
    if m_txt:
        dt = datetime.strptime(m_txt.group(0), "%B %d, %Y")
        return dt.strftime("%Y-%m-%d")
    return None


def _clean_whitespace(text: str) -> str:
    unescaped = html.unescape(text or "")
    cleaned = re.sub(r"\s*Return\s+to\s+text\.?\s*$", "", unescaped, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_slug_and_date_from_url(url: str, event_type: str) -> tuple[str, str | None, str]:
    """URL 경로에서 (doc_key, YYYY-MM-DD, 화자 성 추정치)를 추출합니다."""
    path = urlsplit(url).path
    pattern = SPEECH_LINK_RE if event_type == "SPEECH" else TESTIMONY_LINK_RE
    m = pattern.search(path)
    if not m:
        stem = Path(path).stem or hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        return f"{event_type.lower()}_{stem.lower()}", None, ""
    surname, ymd, suffix, _ext = m.groups()
    d_str = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
    slug = f"{event_type.lower()}_{surname.lower()}{ymd}{suffix.lower()}"
    return slug, d_str, surname.replace("-", " ").title()


def parse_fed_json_feed(
    payload: Any,
    *,
    event_type: Literal["SPEECH", "TESTIMONY"],
) -> list[FedCommItem]:
    """federalreserve.gov의 `ne-speeches.json` / `ne-testimony.json` 배열을 파싱합니다."""
    if not isinstance(payload, list):
        return []

    items: list[FedCommItem] = []
    seen_urls: set[str] = set()
    for rec in payload:
        if not isinstance(rec, dict):
            continue
        link = str(rec.get("l") or rec.get("link") or "").strip()
        if not link:
            continue
        full_url = urljoin(FED_BASE, link)
        parsed = urlsplit(full_url)
        if parsed.hostname not in FED_HOSTS:
            continue
        clean_url = parsed._replace(fragment="").geturl()
        if clean_url in seen_urls:
            continue

        doc_key, url_date, url_speaker = _extract_slug_and_date_from_url(clean_url, event_type)
        ev_date = _parse_any_date(rec.get("d") or rec.get("date")) or url_date
        if not ev_date:
            continue

        speaker = _clean_whitespace(str(rec.get("s") or rec.get("speaker") or "")) or url_speaker or "Fed Official"
        title = _clean_whitespace(str(rec.get("t") or rec.get("title") or ""))
        location = _clean_whitespace(str(rec.get("lo") or rec.get("location") or ""))

        seen_urls.add(clean_url)
        items.append(
            FedCommItem(
                doc_key=doc_key,
                event_date=ev_date,
                event_type=event_type,
                speaker=speaker,
                title=title,
                location=location,
                url=clean_url,
                source_feed="json",
            )
        )
    return items


class _ArchiveIndexHTMLParser(HTMLParser):
    """연도별 `YYYY-speeches.htm` / `YYYY-testimony.htm` HTML 인덱스에서 링크·제목·화자·장소를 추출."""

    def __init__(self, page_url: str, event_type: Literal["SPEECH", "TESTIMONY"]) -> None:
        super().__init__()
        self.page_url = page_url
        self.event_type = event_type
        self.link_re = SPEECH_LINK_RE if event_type == "SPEECH" else TESTIMONY_LINK_RE
        self.rows: list[dict[str, str]] = []

        self._in_a = False
        self._cur_url: str | None = None
        self._cur_a_text: list[str] = []
        self._cur_row: dict[str, str] | None = None
        self._cur_class = ""
        self._capture_field: str | None = None
        self._field_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        if tag == "a":
            href = attr_map.get("href") or ""
            full = urljoin(self.page_url, href)
            parsed = urlsplit(full)
            if parsed.hostname in FED_HOSTS and self.link_re.search(parsed.path):
                self._in_a = True
                self._cur_url = parsed._replace(fragment="").geturl()
                self._cur_a_text = []
        elif tag in ("p", "div", "span", "time"):
            if "news__speaker" in cls or "speaker" in cls:
                self._capture_field = "speaker"
                self._field_buf = []
            elif "news__location" in cls or "location" in cls:
                self._capture_field = "location"
                self._field_buf = []
            elif "itemdate" in cls or "news__date" in cls or tag == "time":
                self._capture_field = "date"
                self._field_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._cur_a_text.append(data)
        if self._capture_field is not None:
            self._field_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_a and self._cur_url:
            title = _clean_whitespace(" ".join(self._cur_a_text))
            row = {
                "url": self._cur_url,
                "title": title,
                "speaker": "",
                "location": "",
                "date": "",
            }
            self.rows.append(row)
            self._cur_row = row
            self._in_a = False
            self._cur_url = None
            self._cur_a_text = []
        elif tag in ("p", "div", "span", "time") and self._capture_field is not None:
            val = _clean_whitespace(" ".join(self._field_buf))
            if self._cur_row is not None and val and not self._cur_row.get(self._capture_field):
                self._cur_row[self._capture_field] = val
            self._capture_field = None
            self._field_buf = []


def parse_fed_archive_html(
    html_text: str,
    *,
    page_url: str,
    event_type: Literal["SPEECH", "TESTIMONY"],
) -> list[FedCommItem]:
    """연도별 HTML 인덱스 페이지에서 연설/증언 목록을 추출합니다."""
    parser = _ArchiveIndexHTMLParser(page_url=page_url, event_type=event_type)
    parser.feed(html_text)
    parser.close()

    items: list[FedCommItem] = []
    seen: set[str] = set()
    for row in parser.rows:
        url = row["url"]
        if url in seen:
            continue
        doc_key, url_date, url_speaker = _extract_slug_and_date_from_url(url, event_type)
        ev_date = _parse_any_date(row.get("date")) or url_date
        if not ev_date:
            continue
        seen.add(url)
        items.append(
            FedCommItem(
                doc_key=doc_key,
                event_date=ev_date,
                event_type=event_type,
                speaker=row.get("speaker") or url_speaker or "Fed Official",
                title=row.get("title") or "",
                location=row.get("location") or "",
                url=url,
                source_feed="html_archive",
            )
        )
    return items


class _FedArticleHTMLParser(HTMLParser):
    """federalreserve.gov 개별 연설/증언 HTML 페이지에서 제목·화자·본문 단락을 추출."""

    _SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "svg", "button", "form"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._article_depth = 0
        self._in_article = False
        self._in_p = False
        self._in_meta_field: str | None = None
        self._buf: list[str] = []

        self.title = ""
        self.speaker = ""
        self.location = ""
        self.article_paragraphs: list[str] = []
        self.fallback_paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = dict(attrs)
        elem_id = (attr_map.get("id") or "").lower()
        cls = (attr_map.get("class") or "").lower()

        if elem_id in ("article", "lefttext") or ("col-xs-12 col-sm-8 col-md-8" in cls):
            self._in_article = True
            self._article_depth += 1
        elif self._in_article:
            self._article_depth += 1

        if t in ("h1", "h2", "h3") and "title" in cls and not self.title:
            self._in_meta_field = "title"
            self._buf = []
        elif t == "p" and "speaker" in cls and not self.speaker:
            self._in_meta_field = "speaker"
            self._buf = []
        elif t == "p" and "location" in cls and not self.location:
            self._in_meta_field = "location"
            self._buf = []
        elif t in ("p", "li", "blockquote"):
            self._in_p = True
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_meta_field is not None or self._in_p:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if self._in_meta_field is not None and t in ("h1", "h2", "h3", "p"):
            val = _clean_whitespace(" ".join(self._buf))
            if self._in_meta_field == "title" and val:
                self.title = val
            elif self._in_meta_field == "speaker" and val:
                self.speaker = val
            elif self._in_meta_field == "location" and val:
                self.location = val
            self._in_meta_field = None
            self._buf = []
        elif self._in_p and t in ("p", "li", "blockquote"):
            para = _clean_whitespace(" ".join(self._buf))
            self._in_p = False
            self._buf = []
            if len(para) >= 35 and not _BOILERPLATE_LINE_RE.match(para):
                if self._in_article:
                    self.article_paragraphs.append(para)
                else:
                    self.fallback_paragraphs.append(para)

        if self._in_article:
            self._article_depth -= 1
            if self._article_depth <= 0:
                self._in_article = False
                self._article_depth = 0


def extract_fed_article_text(html_text: str) -> dict[str, str]:
    """개별 연준 HTML 문서에서 정제된 본문 텍스트 및 메타(제목/화자/장소)를 추출합니다."""
    parser = _FedArticleHTMLParser()
    parser.feed(html_text)
    parser.close()

    paras = parser.article_paragraphs if len(parser.article_paragraphs) >= 2 else (
        parser.article_paragraphs or parser.fallback_paragraphs
    )
    # 중복 문단 제거(순서 보존)
    deduped: list[str] = []
    seen: set[str] = set()
    for p in paras:
        if p not in seen:
            seen.add(p)
            deduped.append(p)

    return {
        "title": parser.title,
        "speaker": parser.speaker,
        "location": parser.location,
        "text": "\n\n".join(deduped).strip(),
    }


def extract_fed_pdf_bytes(pdf_bytes: bytes) -> str:
    """연설/증언 링크가 PDF인 경우 pypdf로 텍스트를 추출합니다."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [(p.extract_text() or "") for p in reader.pages]
    raw = "\n\n".join(pages).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.split("\n")]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


class FedCommsClient:
    """federalreserve.gov 공식 연설/의회 증언 크롤러 클라이언트."""

    def __init__(
        self,
        *,
        user_agent: str = "FOMC-Textmining-Research/1.0 (Academic Research)",
        rate_limit_per_sec: float = 2.5,
        timeout_sec: float = 30.0,
        max_retries: int = 4,
        session: requests.Session | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.headers = {"User-Agent": user_agent}
        self.limiter = _RateLimiter(rate_limit_per_sec)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _get(self, url: str) -> requests.Response:
        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.get(url, headers=self.headers, timeout=self.timeout_sec)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                wait = min(2.0 * (2 ** (attempt - 1)), 20.0)
                logger.warning("네트워크 오류 (%d/%d, %.1fs 대기): %s -> %s", attempt, self.max_retries, wait, url, exc)
                time.sleep(wait)
                continue

            if resp.status_code in (408, 429, 500, 502, 503, 504):
                if attempt == self.max_retries:
                    resp.raise_for_status()
                wait = min(2.5 * (2 ** (attempt - 1)), 30.0)
                logger.warning("HTTP %d (%d/%d, %.1fs 대기): %s", resp.status_code, attempt, self.max_retries, wait, url)
                time.sleep(wait)
                continue

            return resp
        raise RuntimeError(f"요청 실패: {url}")

    def discover_items(
        self,
        *,
        start_date: str = "2011-01-01",
        end_date: str = "2026-11-30",
        event_types: Iterable[Literal["SPEECH", "TESTIMONY"]] = ("SPEECH", "TESTIMONY"),
    ) -> list[FedCommItem]:
        """지정 기간의 연준 연설/의회 증언 메타데이터 목록을 JSON 피드 + 연도별 아카이브에서 수집합니다."""
        start_year = int(start_date[:4])
        end_year = int(end_date[:4])
        by_url: dict[str, FedCommItem] = {}

        for etype in event_types:
            et = etype.upper()
            assert et in ("SPEECH", "TESTIMONY")
            # 1) 공식 JSON 피드 시도 (최신 수년~전체 빠른 확보)
            json_url = JSON_FEEDS[et]
            try:
                resp = self._get(json_url)
                if resp.status_code == 200:
                    raw_text = resp.content.decode("utf-8-sig", errors="replace")
                    payload = json.loads(raw_text)
                    parsed_items = parse_fed_json_feed(payload, event_type=et)  # type: ignore[arg-type]
                    for it in parsed_items:
                        if start_date <= it.event_date <= end_date:
                            by_url[it.url] = it
                    logger.info("[%s] JSON 피드에서 %d건 발견 (%s)", et, len(parsed_items), json_url)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] JSON 피드 조회 실패 (연도별 HTML 아카이브로 계속): %s", et, exc)

            # 2) 연도별 HTML 아카이브로 누락 연도 보완 (2011~2026 전체 커버 보장)
            covered_years = {int(it.event_date[:4]) for it in by_url.values() if it.event_type == et}
            for year in range(start_year, end_year + 1):
                if year in covered_years and len(
                    [it for it in by_url.values() if it.event_type == et and it.event_date.startswith(str(year))]
                ) >= 5:
                    continue

                if et == "SPEECH":
                    cand_urls = [
                        f"{FED_BASE}/newsevents/speech/{year}-speeches.htm",
                        f"{FED_BASE}/newsevents/speech/{year}speech.htm",
                    ]
                else:
                    cand_urls = [
                        f"{FED_BASE}/newsevents/testimony/{year}-testimony.htm",
                        f"{FED_BASE}/newsevents/testimony/{year}testimony.htm",
                    ]

                for arch_url in cand_urls:
                    try:
                        resp = self._get(arch_url)
                        if resp.status_code != 200:
                            continue
                        html_text = resp.content.decode("utf-8", errors="replace")
                        arch_items = parse_fed_archive_html(html_text, page_url=arch_url, event_type=et)  # type: ignore[arg-type]
                        added = 0
                        for it in arch_items:
                            if start_date <= it.event_date <= end_date and it.url not in by_url:
                                by_url[it.url] = it
                                added += 1
                        if arch_items:
                            logger.info("[%s %d] HTML 아카이브에서 %d건 보완 (%s)", et, year, added, arch_url)
                            break
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("[%s %d] 아카이브 조회 생략(%s): %s", et, year, arch_url, exc)

        items = sorted(by_url.values(), key=lambda x: (x.event_date, x.event_type, x.doc_key))
        return items

    def fetch_document(self, item: FedCommItem) -> dict[str, Any]:
        """단일 연설/증언 원문 페이지(HTML 또는 PDF)를 다운로드해 표준 레코드로 반환합니다."""
        resp = self._get(item.url)
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()

        if item.url.lower().endswith(".pdf") or "application/pdf" in ctype or resp.content.startswith(b"%PDF-"):
            text = extract_fed_pdf_bytes(resp.content)
            title = item.title
            speaker = item.speaker
            location = item.location
        else:
            html_text = resp.content.decode("utf-8", errors="replace")
            extracted = extract_fed_article_text(html_text)
            text = extracted["text"]
            title = item.title or extracted["title"]
            speaker = item.speaker if (item.speaker and item.speaker != "Fed Official") else (extracted["speaker"] or item.speaker)
            location = item.location or extracted["location"]

        return {
            "doc_key": item.doc_key,
            "event_date": item.event_date,
            "event_type": item.event_type,
            "speaker": speaker,
            "is_chair_or_vice": bool(CHAIR_ROLE_RE.search(speaker)),
            "is_scheduled": True,
            "title": title,
            "location": location,
            "url": item.url,
            "source_feed": item.source_feed,
            "text": text,
            "char_count": len(text),
            "word_count": len(text.split()) if text else 0,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if text else "",
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        }


def collect_fed_speeches_and_testimony(
    *,
    items: list[FedCommItem],
    out_dir: Path,
    client: FedCommsClient | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """발견된 연설/증언 목록을 체크포인트 이어받기 방식으로 수집하고 통합 Parquet을 생성합니다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = out_dir / "docs_by_key"
    docs_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.json"
    completed: set[str] = set()
    if resume and checkpoint_path.exists():
        try:
            completed = set(json.loads(checkpoint_path.read_text(encoding="utf-8")).get("completed", []))
        except (OSError, ValueError):
            completed = set()

    cli = client or FedCommsClient()
    n_ok = 0
    n_skipped = 0
    errors: list[dict[str, str]] = []

    pbar = tqdm(items, desc="Fed Speeches/Testimony", unit="doc")
    for item in pbar:
        pbar.set_postfix_str(item.doc_key)
        doc_path = docs_dir / f"{item.doc_key}.json"
        if resume and item.doc_key in completed and doc_path.exists():
            n_skipped += 1
            continue

        try:
            rec = cli.fetch_document(item)
            doc_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            completed.add(item.doc_key)
            checkpoint_path.write_text(
                json.dumps({"completed": sorted(completed)}, indent=2),
                encoding="utf-8",
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] 수집 실패 (%s): %s", item.doc_key, item.url, exc)
            errors.append({"doc_key": item.doc_key, "url": item.url, "error": str(exc)})

    # 전체 JSON 레코드를 단일 통합 Parquet으로 병합
    all_records: list[dict[str, Any]] = []
    for p in sorted(docs_dir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("word_count", 0) > 0:
                all_records.append(rec)
        except (OSError, ValueError):
            continue

    merged_path = out_dir / "fed_speeches_and_testimony.parquet"
    if all_records:
        df = pd.DataFrame(all_records).drop_duplicates(subset=["doc_key"], keep="last")
        df = df.sort_values(["event_date", "event_type", "doc_key"]).reset_index(drop=True)
        df.to_parquet(merged_path, index=False)
    else:
        df = pd.DataFrame()

    report = {
        "requested_items": len(items),
        "downloaded_now": n_ok,
        "skipped_resume": n_skipped,
        "errors_count": len(errors),
        "total_merged_docs": int(len(df)),
        "counts_by_type": df["event_type"].value_counts().to_dict() if not df.empty else {},
        "date_range": [str(df["event_date"].min()), str(df["event_date"].max())] if not df.empty else None,
        "merged_parquet": str(merged_path) if not df.empty else None,
        "errors_sample": errors[:20],
    }
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def select_pre_blackout_speeches(
    events_std_df: pd.DataFrame,
    sections_df: pd.DataFrame,
    *,
    meeting_date: str,
    lookback_days: int = 30,
) -> pd.DataFrame:
    """3층 사전기대(Fernández-Fuertes 2025)용: 특정 FOMC 회의 전 블랙아웃 개시 전 위원 연설만 추출합니다.

    엄격히 `event_date < meeting_date` 이면서 `blackout_flag == False` 인 연설/증언만 반환.
    """
    m_dt = pd.Timestamp(meeting_date)
    start_dt = (m_dt - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    ev = events_std_df[
        events_std_df["event_type"].isin(["SPEECH", "TESTIMONY"])
        & (~events_std_df["blackout_flag"].astype(bool))
        & (events_std_df["event_date"].astype(str) >= start_dt)
        & (events_std_df["event_date"].astype(str) < meeting_date)
    ].copy()
    if ev.empty:
        return ev

    sec_all = sections_df[sections_df["section"] == "all"][["event_id", "text", "word_count"]]
    return ev.merge(sec_all, on="event_id", how="left").sort_values(["event_date", "event_id"]).reset_index(drop=True)
