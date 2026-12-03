"""연준 위원 연설(SPEECH) 및 의회 증언(TESTIMONY) 수집·통합 모듈 단위 테스트."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.event_study import build_price_summaries_for_external_events
from src.ingest.fed_speeches import (
    FedCommItem,
    FedCommsClient,
    collect_fed_speeches_and_testimony,
    extract_fed_article_text,
    parse_fed_archive_html,
    parse_fed_json_feed,
    select_pre_blackout_speeches,
)
from src.ingest.schema_bridge import append_external_events


class TestFedSpeechesSuite(unittest.TestCase):
    def test_parse_json_feed_and_archive_html(self) -> None:
        json_payload = [
            {
                "d": "8/23/2024",
                "t": "Review and Outlook",
                "s": "Chair Jerome H. Powell",
                "lo": "Jackson Hole, Wyoming",
                "l": "/newsevents/speech/powell20240823a.htm",
            },
            {
                "d": "01/16/2025",
                "t": "Monetary Policy Path",
                "s": "Governor Christopher J. Waller",
                "lo": "Washington, D.C.",
                "l": "/newsevents/speech/waller20250116a.htm",
            },
        ]
        items = parse_fed_json_feed(json_payload, event_type="SPEECH")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].event_date, "2024-08-23")
        self.assertEqual(items[0].doc_key, "speech_powell20240823a")
        self.assertEqual(items[1].event_date, "2025-01-16")

        html = """
        <html><body>
          <div class="row eventlist__event">
            <time class="itemDate">July 9, 2024</time>
            <a href="/newsevents/testimony/powell20240709a.htm">Semiannual Monetary Policy Report to the Congress</a>
            <p class="news__speaker">Chair Jerome H. Powell</p>
            <p class="news__location">Before the Senate Banking Committee</p>
          </div>
        </body></html>
        """
        t_items = parse_fed_archive_html(
            html,
            page_url="https://www.federalreserve.gov/newsevents/testimony/2024-testimony.htm",
            event_type="TESTIMONY",
        )
        self.assertEqual(len(t_items), 1)
        self.assertEqual(t_items[0].event_date, "2024-07-09")
        self.assertEqual(t_items[0].event_type, "TESTIMONY")
        self.assertIn("Powell", t_items[0].speaker)

    def test_extract_article_html_modern_and_legacy(self) -> None:
        modern_html = """
        <html><body>
          <nav><p>Navigation menu text that should be completely ignored by the parser.</p></nav>
          <div id="article">
            <h3 class="title">Economic Outlook and Monetary Policy</h3>
            <p class="speaker">Chair Jerome H. Powell</p>
            <p class="location">Jackson Hole, Wyoming</p>
            <div class="col-xs-12 col-sm-8 col-md-8">
              <p>The time has come for policy to adjust. The direction of travel is clear and the timing will depend on incoming data.</p>
              <p>Inflation has declined significantly and the labor market is no longer overheated, allowing a balanced approach.</p>
              <p>Last Update: August 23, 2024</p>
              <p>Return to top</p>
            </div>
          </div>
        </body></html>
        """
        res = extract_fed_article_text(modern_html)
        self.assertEqual(res["title"], "Economic Outlook and Monetary Policy")
        self.assertIn("Powell", res["speaker"])
        self.assertIn("The time has come for policy to adjust.", res["text"])
        self.assertIn("Inflation has declined significantly", res["text"])
        self.assertNotIn("Last Update", res["text"])
        self.assertNotIn("Navigation menu", res["text"])

    def test_collect_checkpoint_resume_and_pre_blackout_selector(self) -> None:
        items = [
            FedCommItem(
                doc_key="speech_powell20240823a",
                event_date="2024-08-23",
                event_type="SPEECH",
                speaker="Chair Jerome H. Powell",
                title="Jackson Hole",
                location="Wyoming",
                url="https://www.federalreserve.gov/newsevents/speech/powell20240823a.htm",
                source_feed="json",
            ),
            FedCommItem(
                doc_key="speech_waller20240912a",
                event_date="2024-09-12",  # 2024-09-18 회의 블랙아웃 기간 내
                event_type="SPEECH",
                speaker="Governor Christopher J. Waller",
                title="Pre-meeting remark",
                location="DC",
                url="https://www.federalreserve.gov/newsevents/speech/waller20240912a.htm",
                source_feed="json",
            ),
        ]

        mock_client = MagicMock(spec=FedCommsClient)
        mock_client.fetch_document.side_effect = lambda it: {
            "doc_key": it.doc_key,
            "event_date": it.event_date,
            "event_type": it.event_type,
            "speaker": it.speaker,
            "is_chair_or_vice": "Chair" in it.speaker,
            "is_scheduled": True,
            "title": it.title,
            "location": it.location,
            "url": it.url,
            "source_feed": it.source_feed,
            "text": f"Official speech text by {it.speaker} discussing inflation and the labor market outlook.",
            "char_count": 85,
            "word_count": 14,
            "text_sha256": "abc",
            "collected_at_utc": "2026-12-02T00:00:00+00:00",
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rep1 = collect_fed_speeches_and_testimony(items=items, out_dir=out_dir, client=mock_client, resume=True)
            self.assertEqual(rep1["downloaded_now"], 2)
            self.assertEqual(rep1["total_merged_docs"], 2)

            # 재실행 시 체크포인트로 2건 모두 스킵
            rep2 = collect_fed_speeches_and_testimony(items=items, out_dir=out_dir, client=mock_client, resume=True)
            self.assertEqual(rep2["downloaded_now"], 0)
            self.assertEqual(rep2["skipped_resume"], 2)
            self.assertEqual(mock_client.fetch_document.call_count, 2)

            ext_df = pd.read_parquet(out_dir / "fed_speeches_and_testimony.parquet")

        # schema_bridge 결합 + 블랙아웃 필터 검증
        cal = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-07-01", "2024-10-31")]
        base_ev = pd.DataFrame(
            [
                {
                    "event_id": "20240918_PRESSER",
                    "legacy_event_id": "2024-09-18_decision",
                    "event_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                    "event_release_ts": "2024-09-18T18:30:00+00:00",
                    "event_type": "PRESSER",
                    "doc_source": "press_conference",
                    "speaker": "Jerome Powell",
                    "is_scheduled": True,
                    "linked_meeting_id": "2024-09-18",
                    "blackout_flag": False,
                    "trading_day_idx": cal.index("2024-09-18"),
                    "ndx100_coverage_ratio": 1.0,
                }
            ]
        )
        base_sec = pd.DataFrame(
            [
                {
                    "event_id": "20240918_PRESSER",
                    "legacy_event_id": "2024-09-18_decision",
                    "event_type": "PRESSER",
                    "event_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                    "section": "all",
                    "text": "Press conference text.",
                    "char_count": 22,
                    "word_count": 3,
                }
            ]
        )
        merged_ev, merged_sec = append_external_events(base_ev, base_sec, ext_df, cal)
        self.assertEqual(len(merged_ev), 3)

        pre_b = select_pre_blackout_speeches(merged_ev, merged_sec, meeting_date="2024-09-18", lookback_days=30)
        # 2024-08-23은 블랙아웃 전 -> 포함, 2024-09-12는 블랙아웃 내 -> 제외
        self.assertEqual(len(pre_b), 1)
        self.assertEqual(pre_b.iloc[0]["event_date"], "2024-08-23")

        # 외부 이벤트 가격 요약 산출 테스트
        bench_daily = pd.DataFrame(
            {
                "symbol": ["NDX"] * len(cal),
                "date": cal,
                "open": [100.0 + i * 0.2 for i in range(len(cal))],
                "high": [101.0 + i * 0.2 for i in range(len(cal))],
                "low": [99.0 + i * 0.2 for i in range(len(cal))],
                "close": [100.5 + i * 0.2 for i in range(len(cal))],
                "volume": [1000.0] * len(cal),
            }
        )
        const_daily = bench_daily.assign(symbol="AAPL", exchange="NAS")
        mem = pd.DataFrame(
            [{"historical_symbol": "AAPL", "kis_symbol": "AAPL", "opt_in": "2011-01-01", "opt_out": ""}]
        )
        ext_only = merged_ev[merged_ev["event_type"] == "SPEECH"]
        b_sum, c_sum = build_price_summaries_for_external_events(
            external_events_df=ext_only,
            benchmark_daily_df=bench_daily,
            constituents_daily_df=const_daily,
            membership_df=mem,
            benchmark_symbols=("NDX",),
        )
        self.assertEqual(len(b_sum), 2)
        self.assertEqual(len(c_sum), 2)
        self.assertTrue(b_sum["parkinson_5"].notna().all())
        self.assertTrue(c_sum["ret_fwd_5"].notna().all())


if __name__ == "__main__":
    unittest.main()
