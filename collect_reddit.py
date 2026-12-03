#!/usr/bin/env python3
"""FOMC 연구 윈도우 기반 Reddit 여론(게시글·댓글) 수집 CLI.

사용 예시:
  # 1) 실제 호출 없이 수집 대상 FOMC 이벤트·UTC 윈도우·쿼리 계획 확인
  python3 collect_reddit.py --dry-run

  # 2) 최근 FOMC 3건만 먼저 파일럿 테스트 수집 (Arctic Shift, API 키 불필요)
  python3 collect_reddit.py --event-type decision_day --start 2024-09-01 --end 2024-12-31 --pre-days 5 --post-days 5

  # 3) 2011~2026 전체 FOMC 결정일 ±5거래일 여론 수집 (중단 후 재실행 시 자동 이어받기)
  python3 collect_reddit.py --event-type decision_day --pre-days 5 --post-days 5

  # 4) 양측 20거래일 전체 + 상위 게시글 댓글까지 수집
  python3 collect_reddit.py --event-type all --pre-days 20 --post-days 20 --include-comments

  # 5) 공식 Reddit OAuth2 API 사용 (최근 이벤트 수집 또는 이미 수집된 글의 최신 스코어 보강)
  python3 collect_reddit.py --backend reddit_official --start 2026-10-01
  python3 collect_reddit.py --enrich-scores-official
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from config import PROJECT_ROOT
from src.reddit_collector import (
    DEFAULT_FOMC_KEYWORDS,
    DEFAULT_SERVER_QUERIES,
    DEFAULT_SUBREDDITS,
    OfficialRedditClient,
    build_event_window_specs,
    collect_reddit_for_fomc_windows,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FOMC 연구 윈도우(2011~2026) Reddit 게시글/댓글 수집 파이프라인",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        choices=["arctic_shift", "reddit_official"],
        default="arctic_shift",
        help="수집 백엔드 (2011~2026 과거 연구: arctic_shift 권장 / 최근 실시간: reddit_official)",
    )
    parser.add_argument(
        "--event-type",
        choices=["all", "decision_day", "minutes_release"],
        default="decision_day",
        help="수집 대상 FOMC 이벤트 유형",
    )
    parser.add_argument("--pre-days", type=int, default=5, help="이벤트 직전 수집 거래일 수 (최대 20 권장)")
    parser.add_argument("--post-days", type=int, default=5, help="이벤트 이후 수집 거래일 수 (최대 20 권장)")
    parser.add_argument("--start", default=None, help="이벤트 시작일 필터 (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="이벤트 종료일 필터 (YYYY-MM-DD)")
    parser.add_argument("--offset", type=int, default=0, help="앞에서 N개 이벤트 건너뛰기")
    parser.add_argument("--limit", type=int, default=None, help="최대 N개 이벤트만 수집 (테스트용)")
    parser.add_argument(
        "--subreddits",
        default=",".join(DEFAULT_SUBREDDITS),
        help="수집할 서브레딧 목록 (쉼표 구분)",
    )
    parser.add_argument(
        "--queries",
        default=",".join(DEFAULT_SERVER_QUERIES),
        help="서버측 검색 키워드 목록 (쉼표 구분). 빈 문자열('') 지정 시 서브레딧 전체 글 수집",
    )
    parser.add_argument(
        "--search-field",
        choices=["title", "query"],
        default="title",
        help="Arctic Shift 검색 필드 (title 권장: query는 서버 타임아웃 422 빈발)",
    )
    parser.add_argument(
        "--max-posts-per-sub-query",
        type=int,
        default=300,
        help="이벤트 × 서브레딧 × 쿼리당 최대 수집 게시글 수",
    )
    parser.add_argument("--min-score", type=int, default=None, help="최소 추천수(score) 필터")
    parser.add_argument(
        "--keep-fomc-only",
        action="store_true",
        help="FOMC/거시 키워드가 제목·본문에 포함된 글만 저장",
    )
    parser.add_argument(
        "--include-comments",
        action="store_true",
        help="이벤트별 상위 게시글의 댓글도 함께 수집 (arctic_shift 지원)",
    )
    parser.add_argument("--comments-per-post", type=int, default=20, help="게시글당 최대 댓글 수")
    parser.add_argument("--top-posts-for-comments", type=int, default=15, help="이벤트당 댓글 수집할 상위 글 수")
    parser.add_argument("--rate-limit", type=float, default=1.0, help="초당 최대 API 요청 수")
    parser.add_argument("--no-resume", action="store_true", help="체크포인트 무시하고 처음부터 재수집")
    parser.add_argument("--dry-run", action="store_true", help="API 호출 없이 수집 계획만 출력")
    parser.add_argument(
        "--enrich-scores-official",
        action="store_true",
        help="이미 수집된 _merged_reddit_posts.parquet에 공식 Reddit OAuth API로 최신 스코어/댓글 수 보강",
    )
    parser.add_argument(
        "--events-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fomc_event_study" / "fomc_events.parquet",
        help="FOMC 이벤트 마스터 Parquet 경로",
    )
    parser.add_argument(
        "--calendar-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "etfs" / "daily_adj_20110101_to_20261130" / "QQQ.parquet",
        help="미국 거래일 캘린더 기준 Parquet 경로",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "reddit" / "fomc_windows",
        help="수집 결과 Parquet 저장 폴더",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger(__name__)

    if args.enrich_scores_official:
        merged_path = args.out_dir / "_merged_reddit_posts.parquet"
        if not merged_path.exists():
            raise FileNotFoundError(f"보강할 파일이 없습니다: {merged_path}")
        df_posts = pd.read_parquet(merged_path)
        client = OfficialRedditClient(rate_limit_per_sec=args.rate_limit)
        unique_ids = df_posts["post_id"].dropna().astype(str).unique().tolist()
        log.info("공식 Reddit API로 %d개 게시글 최신 스코어 보강 시작...", len(unique_ids))
        enriched = client.enrich_post_scores(unique_ids)
        out_df = df_posts.merge(enriched, on="post_id", how="left")
        out_path = args.out_dir / "_merged_reddit_posts_enriched.parquet"
        out_df.to_parquet(out_path, index=False)
        log.info("최신 스코어 보강 완료 -> %s (%d rows)", out_path, len(out_df))
        return 0

    events_df = pd.read_parquet(args.events_parquet)
    cal_df = pd.read_parquet(args.calendar_parquet)
    cal_dates = sorted(cal_df["date"].astype(str).unique().tolist())

    specs = build_event_window_specs(
        events_df,
        cal_dates,
        pre_days=args.pre_days,
        post_days=args.post_days,
        event_type=args.event_type,
        start_date=args.start,
        end_date=args.end,
    )
    if args.offset > 0:
        specs = specs[args.offset :]
    if args.limit is not None and args.limit > 0:
        specs = specs[: args.limit]

    subreddits = tuple(s.strip() for s in args.subreddits.split(",") if s.strip())
    queries = tuple(q.strip() for q in args.queries.split(",") if q.strip()) if args.queries.strip() else None

    if args.dry_run:
        n_q = len(queries) if queries else 1
        total_calls_min = len(specs) * len(subreddits) * n_q
        log.info("=== Reddit 수집 DRY RUN 계획 확인 ===")
        log.info("백엔드: %s", args.backend)
        log.info("대상 이벤트: %d건 (type=%s, 윈도우=[-%d, +%d] 거래일)", len(specs), args.event_type, args.pre_days, args.post_days)
        log.info("서브레딧 (%d개): %s", len(subreddits), list(subreddits))
        log.info("서버 쿼리 (%d개): %s", n_q, list(queries) if queries else ["(전체 글)"])
        log.info("최소 API 요청 수(1페이지 기준): %d회 | 저장 경로: %s", total_calls_min, args.out_dir)
        if specs:
            log.info("첫 이벤트 윈도우: %s -> %s ~ %s (UTC %d..%d)", specs[0].event_id, specs[0].start_date_et, specs[0].end_date_et, specs[0].after_utc, specs[0].before_utc)
            log.info("마지막 이벤트 윈도우: %s -> %s ~ %s (UTC %d..%d)", specs[-1].event_id, specs[-1].start_date_et, specs[-1].end_date_et, specs[-1].after_utc, specs[-1].before_utc)
        return 0

    report = collect_reddit_for_fomc_windows(
        specs=specs,
        cal_dates=cal_dates,
        subreddits=subreddits,
        backend=args.backend,
        queries=queries,
        search_field=args.search_field,
        fomc_keywords=DEFAULT_FOMC_KEYWORDS,
        max_posts_per_sub_query=args.max_posts_per_sub_query,
        min_score=args.min_score,
        keep_fomc_only=args.keep_fomc_only,
        include_comments=args.include_comments,
        comments_per_post=args.comments_per_post,
        top_posts_for_comments=args.top_posts_for_comments,
        out_dir=args.out_dir,
        resume=not args.no_resume,
        rate_limit_per_sec=args.rate_limit,
    )
    log.info(
        "Reddit 수집 완료: events=%d, posts=%d, comments=%d -> %s",
        report["events_requested"],
        report["total_merged_posts"],
        report["total_merged_comments"],
        args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
