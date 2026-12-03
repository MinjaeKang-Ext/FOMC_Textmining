"""FOMC 연구 윈도우(2011~2026) 기반 Reddit 여론(게시글·댓글) 수집 파이프라인.

지원 백엔드 (Dual-Backend):
1. `arctic_shift` (기본값, 2011~2026 과거 연구 윈도우 수집 권장):
   - 엔드포인트: https://arctic-shift.photon-reddit.com/api/posts/search, /api/comments/search
   - API 키 불필요, 정확한 UTC 타임스탬프(after/before) 기반 과거 구간 조회 가능
   - 주의: 실시간 대비 약 36시간 지연
2. `reddit_official` (공식 Reddit OAuth2 API):
   - 엔드포인트: https://www.reddit.com/api/v1/access_token + https://oauth.reddit.com
   - .env에 REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT 필요
   - 용도: 최근 36시간 이내 최신 FOMC 이벤트 수집, 또는 이미 수집된 post_id 목록의
     최신 스코어/댓글 보강(`enrich_posts_with_official_api`)
   - ※ 공식 API 자체는 목록 1,000건 제한 및 과거 날짜 범위(2011~2024) 검색을 지원하지 않으므로
     장기 과거 연구에는 `arctic_shift` 백엔드를 사용하세요.

특징:
- FOMC 이벤트 마스터(`fomc_events.parquet`)와 미국 거래일 캘린더를 결합해 각 이벤트의
  `[t - pre_days, t + post_days]` 구간을 미국 동부시각(ET) 기준 UTC epoch로 정확히 산출
- 수집된 모든 게시글/댓글에 상대 거래일(`tau`)과 발표 시각(14:00 ET) 기준
  `session_phase` (`pre_event` / `post_event_day0` / `post_event_followup`) 자동 태깅
- FOMC/거시 키워드 매칭 태깅, 중단 후 이어받기(Checkpoint), Parquet 저장 및 일별 집계 생성
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

ET_TZ = ZoneInfo("America/New_York")

ARCTIC_SHIFT_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
ARCTIC_SHIFT_COMMENTS_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_OAUTH_BASE = "https://oauth.reddit.com"

DEFAULT_SUBREDDITS: tuple[str, ...] = (
    "investing",
    "stocks",
    "wallstreetbets",
    "Economics",
    "StockMarket",
)

# FOMC / 통화정책 / 나스닥 관련 대표 키워드 (로컬 태깅 및 선택적 필터링용)
DEFAULT_FOMC_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "federal reserve",
    "the fed",
    "powell",
    "yellen",
    "bernanke",
    "rate cut",
    "rate hike",
    "interest rate",
    "fed funds",
    "dot plot",
    "hawkish",
    "dovish",
    "fomc minutes",
    "fed minutes",
    "quantitative tightening",
    "quantitative easing",
    "inflation",
    "cpi",
    "pce",
    "basis points",
    "bps",
    "nasdaq",
    "qqq",
    "ndx",
)

# 서버측 쿼리용 핵심 키워드 (너무 많은 잡음 글을 줄이면서 FOMC 여론을 수집할 때 사용)
DEFAULT_SERVER_QUERIES: tuple[str, ...] = (
    "fed",
    "fomc",
    "powell",
    "interest rate",
    "inflation",
)


@dataclass
class EventWindowSpec:
    """단일 FOMC 이벤트의 Reddit 수집 시간 구간 명세."""

    event_id: str
    meeting_id: str
    event_type: str
    release_date: str
    effective_trading_date: str
    trading_day_idx: int
    start_date_et: str
    end_date_et: str
    after_utc: int
    before_utc: int
    event_release_utc: int  # 미국 동부 14:00 ET 기준 (주말 발표 2020-03-15는 17:00 ET)


def build_event_window_specs(
    fomc_events_df: pd.DataFrame,
    trading_calendar: list[str],
    *,
    pre_days: int = 5,
    post_days: int = 5,
    event_type: Literal["all", "decision_day", "minutes_release"] = "all",
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[EventWindowSpec]:
    """FOMC 이벤트 목록에서 거래일 기준 `[t - pre_days, t + post_days]` 수집 윈도우를 생성합니다."""
    cal = sorted(set(trading_calendar))
    cal_idx = {d: i for i, d in enumerate(cal)}

    df = fomc_events_df.copy()
    if event_type != "all":
        df = df[df["event_type"] == event_type]
    if start_date:
        df = df[df["effective_trading_date"] >= start_date]
    if end_date:
        df = df[df["effective_trading_date"] <= end_date]
    df = df.sort_values(["effective_trading_date", "event_id"]).reset_index(drop=True)

    specs: list[EventWindowSpec] = []
    for ev in df.itertuples(index=False):
        eff_d = str(ev.effective_trading_date)
        rel_d = str(ev.release_date)
        if eff_d not in cal_idx:
            continue
        t0 = cal_idx[eff_d]
        s_idx = max(0, t0 - pre_days)
        e_idx = min(len(cal) - 1, t0 + post_days)
        s_date = cal[s_idx]
        e_date = cal[e_idx]

        start_et = datetime.fromisoformat(f"{s_date}T00:00:00").replace(tzinfo=ET_TZ)
        end_et = datetime.fromisoformat(f"{e_date}T23:59:59").replace(tzinfo=ET_TZ)
        # 정례 발표 14:00 ET, 일요일 긴급회의(2020-03-15) 17:00 ET
        rel_hour = 17 if rel_d == "2020-03-15" else 14
        rel_et = datetime.fromisoformat(f"{rel_d}T{rel_hour:02d}:00:00").replace(tzinfo=ET_TZ)

        specs.append(
            EventWindowSpec(
                event_id=str(ev.event_id),
                meeting_id=str(ev.meeting_id),
                event_type=str(ev.event_type),
                release_date=rel_d,
                effective_trading_date=eff_d,
                trading_day_idx=t0,
                start_date_et=s_date,
                end_date_et=e_date,
                after_utc=int(start_et.astimezone(timezone.utc).timestamp()),
                before_utc=int(end_et.astimezone(timezone.utc).timestamp()),
                event_release_utc=int(rel_et.astimezone(timezone.utc).timestamp()),
            )
        )
    return specs


def compile_keyword_pattern(keywords: tuple[str, ...] | list[str]) -> re.Pattern[str]:
    escaped = [re.escape(k.strip()) for k in keywords if k.strip()]
    if not escaped:
        return re.compile(r"(?!)")  # match nothing
    # 단어 경계 기반 대소문자 무시 매칭
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


def tag_fomc_keywords(text: str, pattern: re.Pattern[str]) -> tuple[bool, str]:
    if not text:
        return False, ""
    found = sorted({m.group(0).lower() for m in pattern.finditer(text)})
    return bool(found), ",".join(found)


def map_created_utc_to_tau(
    created_utc: int,
    *,
    event_spec: EventWindowSpec,
    cal_dates: list[str],
) -> tuple[str, str, int | None, str]:
    """게시 시각(UTC epoch)을 미국 동부시각, 거래일, 상대 거래일(tau), 세션 구분으로 매핑합니다."""
    dt_et = datetime.fromtimestamp(created_utc, tz=timezone.utc).astimezone(ET_TZ)
    dt_et_str = dt_et.strftime("%Y-%m-%d %H:%M:%S")
    d_et = dt_et.strftime("%Y-%m-%d")

    # 해당 날짜 이후 첫 거래일(주말 글은 다음 영업일, 장중/평일 글은 당일 거래일)
    pos = int(np.searchsorted(cal_dates, d_et, side="left"))
    if pos >= len(cal_dates):
        pos = len(cal_dates) - 1
    aligned_td = cal_dates[pos]
    tau = pos - event_spec.trading_day_idx

    if created_utc < event_spec.event_release_utc:
        phase = "pre_event"
    elif aligned_td == event_spec.effective_trading_date:
        phase = "post_event_day0"
    else:
        phase = "post_event_followup"

    return dt_et_str, aligned_td, tau, phase


class _RateLimiter:
    def __init__(self, calls_per_sec: float) -> None:
        self.min_interval = 1.0 / max(calls_per_sec, 0.05)
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


class ArcticShiftClient:
    """Arctic Shift 무료 과거 Reddit 아카이브 API 클라이언트 (2005~2026 지원)."""

    def __init__(
        self,
        *,
        user_agent: str = "FOMC_Textmining_Research/1.0",
        rate_limit_per_sec: float = 1.0,
        timeout_sec: float = 30.0,
        max_retries: int = 4,
        session: requests.Session | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.headers = {"User-Agent": user_agent}
        self.limiter = _RateLimiter(rate_limit_per_sec)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.get(url, params=params, headers=self.headers, timeout=self.timeout_sec)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                wait = min(2.0 * (2 ** (attempt - 1)), 20.0)
                logger.warning("Arctic Shift 네트워크 오류 (%d/%d, %.1fs 대기): %s", attempt, self.max_retries, wait, exc)
                time.sleep(wait)
                continue

            if resp.status_code in (422, 429, 500, 502, 503, 504):
                if attempt == self.max_retries:
                    resp.raise_for_status()
                wait = min(2.5 * (2 ** (attempt - 1)), 30.0)
                logger.warning(
                    "Arctic Shift HTTP %d (%d/%d, %.1fs 대기)",
                    resp.status_code,
                    attempt,
                    self.max_retries,
                    wait,
                )
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()
        return {"data": []}

    def fetch_posts(
        self,
        *,
        subreddit: str,
        after_utc: int,
        before_utc: int,
        query: str | None = None,
        search_field: Literal["title", "query"] = "title",
        max_posts: int = 500,
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        """지정된 서브레딧 및 UTC 구간에서 게시글을 시간순(`asc`) 페이지네이션으로 수집합니다.

        참고: Arctic Shift는 전체 본문 검색(`query=`) 시 타임아웃(HTTP 422)이 잦으므로
        인덱스 기반 제목 검색(`search_field="title"`, 기본값) 또는 전체 조회(`query=None`)를 권장합니다.
        """
        collected: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        cursor = int(after_utc)
        limit = min(max(page_size, 1), 100)

        while len(collected) < max_posts and cursor < before_utc:
            params: dict[str, Any] = {
                "subreddit": subreddit,
                "after": cursor,
                "before": before_utc,
                "sort": "asc",
                "limit": min(limit, max_posts - len(collected)),
            }
            if query:
                params[search_field] = query

            payload = self._get_json(ARCTIC_SHIFT_POSTS_URL, params)
            batch = payload.get("data") or []
            if not batch:
                break

            max_ts = cursor
            added = 0
            for item in batch:
                pid = str(item.get("id", ""))
                ts = int(item.get("created_utc") or 0)
                if ts > max_ts:
                    max_ts = ts
                if not pid or pid in seen_ids:
                    continue
                if ts < after_utc or ts > before_utc:
                    continue
                seen_ids.add(pid)
                collected.append(item)
                added += 1

            if len(batch) < params["limit"]:
                break
            next_cursor = max_ts + 1 if max_ts >= cursor else cursor + 1
            if next_cursor <= cursor or added == 0:
                break
            cursor = next_cursor

        return collected

    def fetch_comments_for_post(
        self,
        *,
        link_id: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """특정 게시글(`t3_...` 또는 post_id)의 댓글을 조회합니다."""
        clean_id = link_id if link_id.startswith("t3_") else f"t3_{link_id}"
        payload = self._get_json(
            ARCTIC_SHIFT_COMMENTS_URL,
            {
                "link_id": clean_id,
                "sort": "asc",
                "limit": min(max(limit, 1), 100),
            },
        )
        return payload.get("data") or []


class OfficialRedditClient:
    """공식 Reddit OAuth2 API 클라이언트 (최근 이벤트 조회 및 post_id 최신 스코어/댓글 보강용)."""

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        user_agent: str | None = None,
        rate_limit_per_sec: float = 0.8,
        timeout_sec: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        self.client_id = (client_id or os.getenv("REDDIT_CLIENT_ID", "")).strip()
        self.client_secret = (client_secret or os.getenv("REDDIT_CLIENT_SECRET", "")).strip()
        self.user_agent = (
            user_agent or os.getenv("REDDIT_USER_AGENT", "FOMC_Textmining_Research/1.0")
        ).strip()
        self.session = session or requests.Session()
        self.limiter = _RateLimiter(rate_limit_per_sec)
        self.timeout_sec = timeout_sec
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def get_access_token(self) -> str:
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token

        if (
            not self.client_id
            or not self.client_secret
            or self.client_id.startswith("your_")
            or self.client_secret.startswith("your_")
        ):
            raise ValueError(
                "REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET이 설정되지 않았습니다. "
                ".env 파일에 공식 Reddit 앱 키를 입력하거나 --backend arctic_shift를 사용하세요."
            )

        resp = self.session.post(
            REDDIT_TOKEN_URL,
            auth=(self.client_id, self.client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self.user_agent},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        payload = resp.json()
        self._access_token = str(payload["access_token"])
        expires_in = float(payload.get("expires_in", 3600))
        self._token_expires_at = time.time() + expires_in
        return self._access_token

    def _oauth_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        token = self.get_access_token()
        self.limiter.wait()
        resp = self.session.get(
            f"{REDDIT_OAUTH_BASE}{path}",
            params=params or {},
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": self.user_agent,
            },
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return resp.json()

    def search_recent_posts(
        self,
        *,
        subreddit: str,
        query: str,
        after_utc: int,
        before_utc: int,
        time_filter: str = "year",
        max_posts: int = 200,
    ) -> list[dict[str, Any]]:
        """공식 API `/r/{sub}/search`로 최근 게시글을 검색한 뒤 UTC 구간으로 필터링합니다."""
        collected: list[dict[str, Any]] = []
        after_cursor: str | None = None

        while len(collected) < max_posts:
            params: dict[str, Any] = {
                "q": query,
                "restrict_sr": "on",
                "sort": "new",
                "t": time_filter,
                "limit": min(100, max_posts - len(collected)),
            }
            if after_cursor:
                params["after"] = after_cursor
            payload = self._oauth_get(f"/r/{subreddit}/search", params=params)
            children = payload.get("data", {}).get("children", [])
            if not children:
                break

            reached_older = False
            for ch in children:
                item = ch.get("data", {})
                ts = int(item.get("created_utc") or 0)
                if ts < after_utc:
                    reached_older = True
                    continue
                if after_utc <= ts <= before_utc:
                    collected.append(item)
            after_cursor = payload.get("data", {}).get("after")
            if not after_cursor or reached_older:
                break
        return collected

    def enrich_post_scores(self, post_ids: list[str]) -> pd.DataFrame:
        """최대 100개씩 배치로 공식 `/api/info`를 호출해 최신 score / upvote_ratio / num_comments를 보강합니다."""
        rows: list[dict[str, Any]] = []
        clean_ids = [pid if pid.startswith("t3_") else f"t3_{pid}" for pid in post_ids if pid]
        for i in range(0, len(clean_ids), 100):
            batch = clean_ids[i : i + 100]
            payload = self._oauth_get("/api/info", params={"id": ",".join(batch)})
            for ch in payload.get("data", {}).get("children", []):
                d = ch.get("data", {})
                rows.append(
                    {
                        "post_id": str(d.get("id", "")),
                        "live_score": d.get("score"),
                        "live_upvote_ratio": d.get("upvote_ratio"),
                        "live_num_comments": d.get("num_comments"),
                    }
                )
        return pd.DataFrame(rows)


def normalize_posts_for_event(
    raw_posts: list[dict[str, Any]],
    *,
    event_spec: EventWindowSpec,
    cal_dates: list[str],
    keyword_pattern: re.Pattern[str],
    min_score: int | None = None,
    keep_fomc_only: bool = False,
) -> pd.DataFrame:
    """수집된 원시 게시글 리스트를 FOMC 연구용 표준 스키마 DataFrame으로 정규화합니다."""
    if not raw_posts:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    collected_at_iso = datetime.now(timezone.utc).isoformat()
    for p in raw_posts:
        pid = str(p.get("id", "")).strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)

        score = p.get("score")
        if min_score is not None and score is not None and int(score) < min_score:
            continue

        created_utc = int(p.get("created_utc") or 0)
        if created_utc <= 0:
            continue

        title = str(p.get("title") or "").strip()
        selftext = str(p.get("selftext") or "").strip()
        if selftext in ("[removed]", "[deleted]"):
            selftext = ""
        combined_text = f"{title}\n{selftext}".strip()
        is_fomc, matched_kw = tag_fomc_keywords(combined_text, keyword_pattern)
        if keep_fomc_only and not is_fomc:
            continue

        dt_et_str, aligned_td, tau, phase = map_created_utc_to_tau(
            created_utc, event_spec=event_spec, cal_dates=cal_dates
        )

        rows.append(
            {
                "event_id": event_spec.event_id,
                "meeting_id": event_spec.meeting_id,
                "event_type": event_spec.event_type,
                "effective_trading_date": event_spec.effective_trading_date,
                "post_id": pid,
                "subreddit": str(p.get("subreddit") or ""),
                "author": str(p.get("author") or ""),
                "created_utc": created_utc,
                "created_et": dt_et_str,
                "aligned_trading_date": aligned_td,
                "tau": tau,
                "session_phase": phase,
                "score": int(score) if score is not None else np.nan,
                "upvote_ratio": float(p["upvote_ratio"]) if p.get("upvote_ratio") is not None else np.nan,
                "num_comments": int(p["num_comments"]) if p.get("num_comments") is not None else np.nan,
                "is_fomc_related": is_fomc,
                "matched_keywords": matched_kw,
                "title": title,
                "selftext": selftext,
                "permalink": str(p.get("permalink") or ""),
                "url": str(p.get("url") or ""),
                "collected_at": collected_at_iso,
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["created_utc", "post_id"]).reset_index(drop=True)


def aggregate_daily_reddit_activity(posts_df: pd.DataFrame) -> pd.DataFrame:
    """수집된 게시글을 `(event_id, tau, session_phase, subreddit)` 단위로 집계합니다."""
    if posts_df.empty:
        return pd.DataFrame()
    agg = (
        posts_df.groupby(
            ["event_id", "meeting_id", "event_type", "effective_trading_date", "tau", "session_phase", "subreddit"],
            as_index=False,
        )
        .agg(
            post_count=("post_id", "nunique"),
            fomc_post_count=("is_fomc_related", "sum"),
            total_score=("score", "sum"),
            median_score=("score", "median"),
            total_comments=("num_comments", "sum"),
        )
        .sort_values(["effective_trading_date", "event_id", "tau", "subreddit"])
        .reset_index(drop=True)
    )
    agg["fomc_post_share"] = (agg["fomc_post_count"] / agg["post_count"]).round(4)
    return agg


def build_reddit_daily_schema(
    posts_df: pd.DataFrame,
    *,
    stance_col: str = "stance_score",
    total_activity_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """연구 설계서(p.8) 표준 `reddit_daily` 테이블(PK: sub, date)로 변환합니다.

    Args:
        posts_df: `normalize_posts_for_event` 산출물 (선택적으로 L1 동일 체계 `stance_score` 포함)
        stance_col: 개별 게시글 매파(+1)/중립(0)/비둘기(-1) 점수 컬럼명
        total_activity_df: 서브레딧 전체 활동량 분모 테이블 (`sub`, `date`, `n_posts_total`)
    """
    cols = [
        "sub",
        "date",
        "n_posts_fomc",
        "n_posts_total",
        "stance_mean",
        "stance_disp",
        "score_wt_stance",
        "collected_at",
    ]
    if posts_df.empty:
        return pd.DataFrame(columns=cols)

    work = posts_df.copy()
    work["sub"] = work["subreddit"].astype(str)
    work["date"] = work["aligned_trading_date"].astype(str)
    if "collected_at" not in work.columns:
        work["collected_at"] = datetime.now(timezone.utc).isoformat()
    if stance_col not in work.columns:
        work[stance_col] = np.nan

    def _agg_group(g: pd.DataFrame) -> pd.Series:
        n_total_obs = int(g["post_id"].nunique())
        fomc_g = g[g["is_fomc_related"].astype(bool)]
        n_fomc = int(fomc_g["post_id"].nunique())
        st = pd.to_numeric(fomc_g[stance_col], errors="coerce")
        valid_mask = st.notna()
        if valid_mask.any():
            vals = st[valid_mask].to_numpy(dtype=np.float64)
            stance_mean = float(np.mean(vals))
            stance_disp = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
            scores = pd.to_numeric(fomc_g.loc[valid_mask, "score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            weights = np.maximum(scores, 0.0) + 1.0
            score_wt = float(np.average(vals, weights=weights))
        else:
            stance_mean = np.nan
            stance_disp = np.nan
            score_wt = np.nan
        return pd.Series(
            {
                "n_posts_fomc": n_fomc,
                "n_posts_total": n_total_obs,
                "stance_mean": stance_mean,
                "stance_disp": stance_disp,
                "score_wt_stance": score_wt,
                "collected_at": str(g["collected_at"].max()),
            }
        )

    out = work.groupby(["sub", "date"], as_index=False).apply(_agg_group, include_groups=False)
    if total_activity_df is not None and not total_activity_df.empty:
        tot = total_activity_df[["sub", "date", "n_posts_total"]].rename(
            columns={"n_posts_total": "_ext_total"}
        )
        out = out.merge(tot, on=["sub", "date"], how="left")
        out["n_posts_total"] = out["_ext_total"].fillna(out["n_posts_total"]).astype(int)
        out = out.drop(columns=["_ext_total"])
    else:
        out["n_posts_total"] = out["n_posts_total"].astype(int)
    out["n_posts_fomc"] = out["n_posts_fomc"].astype(int)
    return out[cols].sort_values(["date", "sub"]).reset_index(drop=True)


def collect_reddit_for_fomc_windows(
    *,
    specs: list[EventWindowSpec],
    cal_dates: list[str],
    subreddits: tuple[str, ...] = DEFAULT_SUBREDDITS,
    backend: Literal["arctic_shift", "reddit_official"] = "arctic_shift",
    queries: tuple[str, ...] | None = DEFAULT_SERVER_QUERIES,
    search_field: Literal["title", "query"] = "title",
    fomc_keywords: tuple[str, ...] = DEFAULT_FOMC_KEYWORDS,
    max_posts_per_sub_query: int = 300,
    min_score: int | None = None,
    keep_fomc_only: bool = False,
    include_comments: bool = False,
    comments_per_post: int = 20,
    top_posts_for_comments: int = 15,
    out_dir: Path,
    resume: bool = True,
    rate_limit_per_sec: float = 1.0,
) -> dict[str, Any]:
    """FOMC 이벤트 윈도우별 Reddit 게시글(및 선택적 댓글)을 체크포인트 기반으로 수집·저장합니다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    posts_dir = out_dir / "posts_by_event"
    comments_dir = out_dir / "comments_by_event"
    posts_dir.mkdir(parents=True, exist_ok=True)
    if include_comments:
        comments_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = out_dir / "checkpoint.json"
    completed: set[str] = set()
    if resume and checkpoint_path.exists():
        try:
            completed = set(json.loads(checkpoint_path.read_text(encoding="utf-8")).get("completed", []))
        except (OSError, ValueError):
            completed = set()

    kw_pattern = compile_keyword_pattern(fomc_keywords)
    query_list: list[str | None] = list(queries) if queries else [None]

    arctic_client = ArcticShiftClient(rate_limit_per_sec=rate_limit_per_sec) if backend == "arctic_shift" else None
    official_client = OfficialRedditClient(rate_limit_per_sec=rate_limit_per_sec) if backend == "reddit_official" else None

    summary_rows: list[dict[str, Any]] = []
    pbar = tqdm(specs, desc=f"Reddit ({backend})", unit="event")

    for spec in pbar:
        pbar.set_postfix_str(spec.event_id)
        ev_post_path = posts_dir / f"{spec.event_id}.parquet"
        if resume and spec.event_id in completed and ev_post_path.exists():
            summary_rows.append({"event_id": spec.event_id, "status": "skipped_resume"})
            continue

        raw_posts: list[dict[str, Any]] = []
        errors: list[str] = []

        for sub in subreddits:
            for q in query_list:
                try:
                    if backend == "arctic_shift":
                        assert arctic_client is not None
                        batch = arctic_client.fetch_posts(
                            subreddit=sub,
                            after_utc=spec.after_utc,
                            before_utc=spec.before_utc,
                            query=q,
                            search_field=search_field,
                            max_posts=max_posts_per_sub_query,
                        )
                    else:
                        assert official_client is not None
                        batch = official_client.search_recent_posts(
                            subreddit=sub,
                            query=q or "fed OR fomc OR powell",
                            after_utc=spec.after_utc,
                            before_utc=spec.before_utc,
                            max_posts=max_posts_per_sub_query,
                        )
                    raw_posts.extend(batch)
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"{sub}(q={q}): {exc}"
                    logger.error("[%s] Reddit 수집 오류: %s", spec.event_id, err_msg)
                    errors.append(err_msg)

        df_posts = normalize_posts_for_event(
            raw_posts,
            event_spec=spec,
            cal_dates=cal_dates,
            keyword_pattern=kw_pattern,
            min_score=min_score,
            keep_fomc_only=keep_fomc_only,
        )
        df_posts.to_parquet(ev_post_path, index=False)

        n_comments = 0
        if include_comments and not df_posts.empty and backend == "arctic_shift":
            assert arctic_client is not None
            # 스코어/댓글 수 상위 게시글에 대해서만 댓글 수집 (볼륨 폭증 방지)
            top_df = df_posts.sort_values(["score", "num_comments"], ascending=False).head(top_posts_for_comments)
            comment_rows: list[dict[str, Any]] = []
            for prow in top_df.itertuples(index=False):
                try:
                    c_batch = arctic_client.fetch_comments_for_post(
                        link_id=str(prow.post_id),
                        limit=comments_per_post,
                    )
                    for c in c_batch:
                        body = str(c.get("body") or "").strip()
                        if not body or body in ("[removed]", "[deleted]"):
                            continue
                        cts = int(c.get("created_utc") or 0)
                        if cts <= 0:
                            continue
                        cdt_et, c_td, c_tau, c_phase = map_created_utc_to_tau(
                            cts, event_spec=spec, cal_dates=cal_dates
                        )
                        comment_rows.append(
                            {
                                "event_id": spec.event_id,
                                "post_id": str(prow.post_id),
                                "comment_id": str(c.get("id") or ""),
                                "subreddit": str(prow.subreddit),
                                "author": str(c.get("author") or ""),
                                "created_utc": cts,
                                "created_et": cdt_et,
                                "aligned_trading_date": c_td,
                                "tau": c_tau,
                                "session_phase": c_phase,
                                "score": c.get("score"),
                                "body": body,
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s/%s] 댓글 수집 오류: %s", spec.event_id, prow.post_id, exc)
            if comment_rows:
                df_c = pd.DataFrame(comment_rows)
                df_c.to_parquet(comments_dir / f"{spec.event_id}.parquet", index=False)
                n_comments = len(df_c)

        if not errors:
            completed.add(spec.event_id)
            checkpoint_path.write_text(
                json.dumps({"completed": sorted(completed)}, indent=2),
                encoding="utf-8",
            )

        summary_rows.append(
            {
                "event_id": spec.event_id,
                "status": "ok" if not errors else "partial_error",
                "posts": len(df_posts),
                "fomc_posts": int(df_posts["is_fomc_related"].sum()) if not df_posts.empty else 0,
                "comments": n_comments,
                "errors": errors,
            }
        )

    # 전체 이벤트 병합 Parquet + 일별 활동 집계 테이블 생성
    all_post_files = sorted(posts_dir.glob("*.parquet"))
    post_frames = [df for p in all_post_files if not (df := pd.read_parquet(p)).empty]
    merged_posts_path = out_dir / "_merged_reddit_posts.parquet"
    daily_agg_path = out_dir / "reddit_daily_activity.parquet"

    total_posts = 0
    if post_frames:
        merged_posts = pd.concat(post_frames, ignore_index=True)
        merged_posts.to_parquet(merged_posts_path, index=False)
        total_posts = len(merged_posts)
        daily_agg = aggregate_daily_reddit_activity(merged_posts)
        daily_agg.to_parquet(daily_agg_path, index=False)

    merged_comments_path = out_dir / "_merged_reddit_comments.parquet"
    total_comments = 0
    if include_comments:
        all_c_files = sorted(comments_dir.glob("*.parquet"))
        c_frames = [df for p in all_c_files if not (df := pd.read_parquet(p)).empty]
        if c_frames:
            merged_c = pd.concat(c_frames, ignore_index=True)
            merged_c.to_parquet(merged_comments_path, index=False)
            total_comments = len(merged_c)

    report = {
        "backend": backend,
        "subreddits": list(subreddits),
        "queries": list(queries) if queries else [],
        "events_requested": len(specs),
        "total_merged_posts": total_posts,
        "total_merged_comments": total_comments,
        "merged_posts_path": str(merged_posts_path) if total_posts else None,
        "daily_activity_path": str(daily_agg_path) if total_posts else None,
        "merged_comments_path": str(merged_comments_path) if total_comments else None,
        "events": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
