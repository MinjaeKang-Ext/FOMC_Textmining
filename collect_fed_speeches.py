#!/usr/bin/env python3
"""federalreserve.gov 공식 연준 위원 연설(SPEECH) 및 의회 증언(TESTIMONY) 수집 CLI.

사용 예시:
  # 1) 실제 본문 다운로드 없이 대상 건수·연도별 분포 먼저 확인 (권장)
  python3 collect_fed_speeches.py --dry-run

  # 2) 최근 10건만 파일럿 테스트 수집
  python3 collect_fed_speeches.py --start 2025-01-01 --limit 10

  # 3) 2011-01-01 ~ 2026-11-30 전체 연설 + 의회 증언 수집 (중단 후 재실행 시 자동 이어받기)
  python3 collect_fed_speeches.py

  # 4) 연설(SPEECH)만 수집
  python3 collect_fed_speeches.py --types speech
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Literal

from config import DEFAULT_END_DATE, DEFAULT_START_DATE, PROJECT_ROOT
from src.ingest.fed_speeches import FedCommsClient, collect_fed_speeches_and_testimony


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="federalreserve.gov 공식 연준 위원 연설(SPEECH) · 의회 증언(TESTIMONY) 수집기",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--start", default=DEFAULT_START_DATE or "2011-01-01", help="수집 시작일 (YYYY-MM-DD)")
    parser.add_argument("--end", default=DEFAULT_END_DATE or "2026-11-30", help="수집 종료일 (YYYY-MM-DD)")
    parser.add_argument(
        "--types",
        default="speech,testimony",
        help="수집 대상 유형 (쉼표 구분: speech,testimony)",
    )
    parser.add_argument("--limit", type=int, default=None, help="최대 N건만 수집 (파일럿 테스트용)")
    parser.add_argument("--offset", type=int, default=0, help="앞에서 N건 건너뛰기")
    parser.add_argument("--rate-limit", type=float, default=2.5, help="초당 최대 요청 수 (정중한 크롤링 권장 <= 3.0)")
    parser.add_argument("--no-resume", action="store_true", help="체크포인트 무시하고 처음부터 재수집")
    parser.add_argument("--dry-run", action="store_true", help="본문 다운로드 없이 인덱스 건수·연도별 분포만 확인")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "fed_comms",
        help="수집 결과 저장 폴더",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger(__name__)

    type_map: dict[str, Literal["SPEECH", "TESTIMONY"]] = {
        "speech": "SPEECH",
        "speeches": "SPEECH",
        "testimony": "TESTIMONY",
        "testimonies": "TESTIMONY",
    }
    raw_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    event_types: list[Literal["SPEECH", "TESTIMONY"]] = []
    for rt in raw_types:
        if rt not in type_map:
            raise ValueError(f"지원하지 않는 유형입니다: {rt} (허용: speech, testimony)")
        if type_map[rt] not in event_types:
            event_types.append(type_map[rt])

    client = FedCommsClient(rate_limit_per_sec=args.rate_limit)
    items = client.discover_items(
        start_date=args.start,
        end_date=args.end,
        event_types=event_types,
    )
    if args.offset > 0:
        items = items[args.offset :]
    if args.limit is not None and args.limit > 0:
        items = items[: args.limit]

    by_type = Counter(it.event_type for it in items)
    by_year = Counter(it.event_date[:4] for it in items)
    log.info(
        "발견된 문서: 총 %d건 (%s) | 기간: %s ~ %s",
        len(items),
        dict(by_type),
        args.start,
        args.end,
    )

    if args.dry_run:
        log.info("=== DRY RUN 연도별 분포 ===")
        for yr in sorted(by_year):
            log.info("  - %s: %d건", yr, by_year[yr])
        if items:
            log.info("첫 항목: %s | %s | %s | %s", items[0].event_date, items[0].event_type, items[0].speaker, items[0].url)
            log.info("마지막 항목: %s | %s | %s | %s", items[-1].event_date, items[-1].event_type, items[-1].speaker, items[-1].url)
        return 0

    report = collect_fed_speeches_and_testimony(
        items=items,
        out_dir=args.out_dir,
        client=client,
        resume=not args.no_resume,
    )
    log.info(
        "수집 완료: 통합=%d건 (신규=%d, 이어받기 생략=%d, 오류=%d) -> %s",
        report["total_merged_docs"],
        report["downloaded_now"],
        report["skipped_resume"],
        report["errors_count"],
        report["merged_parquet"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
