"""Databento ZQ, CME FedWatch 역산, Kuttner 서프라이즈 및 Reddit FOMC 윈도우 파이프라인 단위 테스트."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.databento_zq import (
    STAT_TYPE_CLEARED_VOLUME,
    STAT_TYPE_OPEN_INTEREST,
    STAT_TYPE_SETTLEMENT_PRICE,
    normalize_zq_statistics_df,
    parse_zq_contract_ym,
)
from src.fedwatch import (
    compute_fedwatch_distribution,
    compute_fedwatch_for_fomc_events,
    merge_zq_prices,
)
from src.reddit_collector import (
    DEFAULT_FOMC_KEYWORDS,
    ArcticShiftClient,
    aggregate_daily_reddit_activity,
    build_event_window_specs,
    compile_keyword_pattern,
    map_created_utc_to_tau,
    normalize_posts_for_event,
)

ET_TZ = ZoneInfo("America/New_York")


class _FakeHTTPResp:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[_FakeHTTPResp]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> _FakeHTTPResp:
        self.calls.append({"url": url, **kwargs})
        return self.responses.pop(0)


class TestFedWatchAndRedditSuite(unittest.TestCase):
    # -------------------------------------------------------------------------
    # 1. Databento ZQ 파싱 & 정제 테스트
    # -------------------------------------------------------------------------
    def test_parse_zq_contract_ym(self) -> None:
        self.assertEqual(parse_zq_contract_ym("ZQZ24", "2024-09-18"), "2024-12")
        self.assertEqual(parse_zq_contract_ym("ZQU24", "2024-09-01"), "2024-09")
        # 1자리 연도 경계 (2019-11에서 ZQF0 -> 2020-01)
        self.assertEqual(parse_zq_contract_ym("ZQF0", "2019-11-15"), "2020-01")
        self.assertEqual(parse_zq_contract_ym("ZQF5", "2014-12-01"), "2015-01")
        # 캘린더 스프레드 제외
        self.assertIsNone(parse_zq_contract_ym("ZQF24-ZQG24", "2024-01-05"))
        self.assertIsNone(parse_zq_contract_ym("ESZ24", "2024-09-01"))

    def test_normalize_zq_statistics_fixed_and_float(self) -> None:
        raw = pd.DataFrame(
            {
                "ts_event": pd.to_datetime(
                    [
                        "2024-09-17T20:00:00Z",
                        "2024-09-17T20:05:00Z",
                        "2024-09-17T20:06:00Z",
                        "2024-09-17T20:00:00Z",
                    ]
                ),
                "symbol": ["ZQU24", "ZQU24", "ZQU24", "ZQU24-ZQV24"],
                "stat_type": [
                    STAT_TYPE_SETTLEMENT_PRICE,
                    STAT_TYPE_CLEARED_VOLUME,
                    STAT_TYPE_OPEN_INTEREST,
                    STAT_TYPE_SETTLEMENT_PRICE,
                ],
                # 1e9 고정소수점 스케일 테스트
                "price": [94_835_000_000, 0, 0, 100_000_000],
                "quantity": [0, 125000, 410000, 0],
            }
        )
        out = normalize_zq_statistics_df(raw)
        self.assertEqual(len(out), 1)
        self.assertEqual(out["symbol"].iloc[0], "ZQU24")
        self.assertEqual(out["contract_ym"].iloc[0], "2024-09")
        self.assertAlmostEqual(out["settle_price"].iloc[0], 94.835, places=6)
        self.assertAlmostEqual(out["implied_rate"].iloc[0], 5.165, places=6)
        self.assertEqual(out["cleared_volume"].iloc[0], 125000)
        self.assertEqual(out["open_interest"].iloc[0], 410000)

    # -------------------------------------------------------------------------
    # 2. CME FedWatch 확률 역산 & Kuttner(2001) 서프라이즈 테스트
    # -------------------------------------------------------------------------
    def test_fedwatch_distribution_cases(self) -> None:
        # Case A: 완전 동결 (0bp)
        d0 = compute_fedwatch_distribution(0.0)
        self.assertAlmostEqual(d0["prob_hold"], 1.0, places=10)
        self.assertAlmostEqual(d0["uncertainty_entropy"], 0.0, places=10)

        # Case B: -25bp 35% / -50bp 65% (기대 변화 = -0.4125%p)
        d1 = compute_fedwatch_distribution(-0.4125)
        self.assertAlmostEqual(d1["prob_cut_50"], 0.65, places=10)
        self.assertAlmostEqual(d1["prob_cut_25"], 0.35, places=10)
        self.assertAlmostEqual(d1["prob_any_cut"], 1.0, places=10)
        self.assertEqual(d1["most_likely_move_bps"], -50.0)

        # Case C: 50:50 최대 불확실성 (entropy = ln(2))
        d2 = compute_fedwatch_distribution(-0.375)
        self.assertAlmostEqual(d2["prob_cut_50"], 0.5, places=10)
        self.assertAlmostEqual(d2["prob_cut_25"], 0.5, places=10)
        self.assertAlmostEqual(d2["uncertainty_entropy"], math.log(2.0), places=10)

        # Case D: +25bp 80% / 동결 20%
        d3 = compute_fedwatch_distribution(0.20)
        self.assertAlmostEqual(d3["prob_hike_25"], 0.80, places=10)
        self.assertAlmostEqual(d3["prob_hold"], 0.20, places=10)
        self.assertAlmostEqual(d3["prob_any_hike"], 0.80, places=10)

    def test_fedwatch_mid_month_and_late_month_kuttner(self) -> None:
        # 2024-07-31 (월말, N=31, k=31 -> days_after=0 -> 8월 익월 앵커 강제 사용)
        # 2024-09-18 (월중, N=30, k=18 -> days_after=12 -> 9월 가중 역산 사용)
        cal_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-07-01", "2024-10-15")]
        events_df = pd.DataFrame(
            [
                {
                    "event_id": "2024-07-31_decision",
                    "meeting_id": "2024-07-31",
                    "event_type": "decision_day",
                    "release_date": "2024-07-31",
                    "effective_trading_date": "2024-07-31",
                    "is_unscheduled": False,
                },
                {
                    "event_id": "2024-09-18_decision",
                    "meeting_id": "2024-09-18",
                    "event_type": "decision_day",
                    "release_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                    "is_unscheduled": False,
                },
            ]
        )

        # 합성 ZQ 가격 생성
        # - 2024-07-30/31: r_start=5.33%, 8월 ZQ(비회의월)가 7/30 5.33% -> 7/31 5.31% (-2bp 서프라이즈)
        # - 2024-09-17 (tau=-1): r_start=5.33% (8월 비회의월 앵커), 9월 ZQ = (18/30)*5.33 + (12/30)*(5.33 - 0.4125) = 5.165%
        #   => 9/17 기대인하 = -41.25bp (50bp 인하 65%, 25bp 인하 35%)
        # - 2024-09-18 (tau=0): 실제 50bp 인하로 9월 ZQ = (18/30)*5.33 + (12/30)*4.83 = 5.130%
        #   => Kuttner 서프라이즈 = (30/12)*(5.130 - 5.165) * 100 = -8.75bp
        zq_rows: list[dict[str, Any]] = []
        for d in cal_dates:
            # 2024-08 (비회의월 앵커)
            r_aug = 5.31 if d == "2024-07-31" else 5.33
            zq_rows.append({"trade_date": d, "contract_ym": "2024-08", "settle_price": 100.0 - r_aug})
            # 2024-07
            zq_rows.append({"trade_date": d, "contract_ym": "2024-07", "settle_price": 100.0 - 5.33})
            # 2024-09
            r_sep = 5.130 if d >= "2024-09-18" else 5.165
            zq_rows.append({"trade_date": d, "contract_ym": "2024-09", "settle_price": 100.0 - r_sep})
            # 2024-10 (비회의월)
            r_oct = 4.83 if d >= "2024-09-18" else 4.9175
            zq_rows.append({"trade_date": d, "contract_ym": "2024-10", "settle_price": 100.0 - r_oct})

        zq_merged = merge_zq_prices(pd.DataFrame(zq_rows), None)
        fred_df = pd.DataFrame(
            {
                "date": cal_dates,
                "effr": [4.83 if d >= "2024-09-19" else 5.33 for d in cal_dates],
                "target_upper": [5.00 if d >= "2024-09-19" else 5.50 for d in cal_dates],
                "target_lower": [4.75 if d >= "2024-09-19" else 5.25 for d in cal_dates],
            }
        )

        res = compute_fedwatch_for_fomc_events(
            zq_df=zq_merged,
            fomc_events_df=events_df,
            trading_calendar=cal_dates,
            fred_effr_df=fred_df,
            windows=(2, 5),
        )
        s = res.event_summary_df.set_index("event_id")

        # 7월 말 회의: 익월(8월) 앵커 사용 확인
        jul = s.loc["2024-07-31_decision"]
        self.assertTrue(bool(jul["used_next_month_anchor"]))
        self.assertEqual(jul["kuttner_method"], "next_month_diff")
        self.assertAlmostEqual(jul["kuttner_surprise_bps"], -2.0, places=6)

        # 9월 회의: 50bp 65% / 25bp 35%, Kuttner -8.75bp, 실제 -50bp 확인
        sep = s.loc["2024-09-18_decision"]
        self.assertFalse(bool(sep["used_next_month_anchor"]))
        self.assertAlmostEqual(sep["m1_prob_cut_50"], 0.65, places=6)
        self.assertAlmostEqual(sep["m1_prob_cut_25"], 0.35, places=6)
        self.assertAlmostEqual(sep["kuttner_surprise_bps"], -8.75, places=6)
        self.assertAlmostEqual(sep["actual_move_bps"], -50.0, places=6)
        self.assertAlmostEqual(sep["surprise_vs_actual_bps"], -8.75, places=6)

    # -------------------------------------------------------------------------
    # 3. Reddit FOMC 윈도우 매핑 & 수집 파이프라인 테스트
    # -------------------------------------------------------------------------
    def test_reddit_event_window_tau_and_session_phase(self) -> None:
        cal = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-09-01", "2024-09-30")]
        ev_df = pd.DataFrame(
            [
                {
                    "event_id": "2024-09-18_decision",
                    "meeting_id": "2024-09-18",
                    "event_type": "decision_day",
                    "release_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                }
            ]
        )
        specs = build_event_window_specs(ev_df, cal, pre_days=2, post_days=2)
        self.assertEqual(len(specs), 1)
        spec = specs[0]
        self.assertEqual(spec.start_date_et, "2024-09-16")
        self.assertEqual(spec.end_date_et, "2024-09-20")

        # 13:55 ET (발표 5분 전) -> tau=0, pre_event
        ts_before = int(datetime(2024, 9, 18, 13, 55, 0, tzinfo=ET_TZ).astimezone(timezone.utc).timestamp())
        _, td1, tau1, phase1 = map_created_utc_to_tau(ts_before, event_spec=spec, cal_dates=cal)
        self.assertEqual(td1, "2024-09-18")
        self.assertEqual(tau1, 0)
        self.assertEqual(phase1, "pre_event")

        # 14:10 ET (발표 10분 후) -> tau=0, post_event_day0
        ts_after = int(datetime(2024, 9, 18, 14, 10, 0, tzinfo=ET_TZ).astimezone(timezone.utc).timestamp())
        _, td2, tau2, phase2 = map_created_utc_to_tau(ts_after, event_spec=spec, cal_dates=cal)
        self.assertEqual(td2, "2024-09-18")
        self.assertEqual(tau2, 0)
        self.assertEqual(phase2, "post_event_day0")

        # 2024-09-19 10:00 ET -> tau=+1, post_event_followup
        ts_next = int(datetime(2024, 9, 19, 10, 0, 0, tzinfo=ET_TZ).astimezone(timezone.utc).timestamp())
        _, td3, tau3, phase3 = map_created_utc_to_tau(ts_next, event_spec=spec, cal_dates=cal)
        self.assertEqual(td3, "2024-09-19")
        self.assertEqual(tau3, 1)
        self.assertEqual(phase3, "post_event_followup")

    def test_arctic_shift_pagination_normalize_and_aggregate(self) -> None:
        cal = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-09-01", "2024-09-30")]
        ev_df = pd.DataFrame(
            [
                {
                    "event_id": "2024-09-18_decision",
                    "meeting_id": "2024-09-18",
                    "event_type": "decision_day",
                    "release_date": "2024-09-18",
                    "effective_trading_date": "2024-09-18",
                }
            ]
        )
        spec = build_event_window_specs(ev_df, cal, pre_days=2, post_days=2)[0]
        ts1 = int(datetime(2024, 9, 18, 11, 0, 0, tzinfo=ET_TZ).astimezone(timezone.utc).timestamp())
        ts2 = int(datetime(2024, 9, 18, 15, 0, 0, tzinfo=ET_TZ).astimezone(timezone.utc).timestamp())

        fake_session = _FakeSession(
            [
                _FakeHTTPResp(
                    200,
                    {
                        "data": [
                            {
                                "id": "p1",
                                "subreddit": "investing",
                                "author": "user1",
                                "created_utc": ts1,
                                "score": 120,
                                "upvote_ratio": 0.91,
                                "num_comments": 45,
                                "title": "Will Powell deliver a 50 bps rate cut at FOMC today?",
                                "selftext": "Watching QQQ and fed funds futures closely.",
                            },
                            {
                                "id": "p2",
                                "subreddit": "investing",
                                "author": "user2",
                                "created_utc": ts2,
                                "score": 50,
                                "upvote_ratio": 0.85,
                                "num_comments": 12,
                                "title": "My dividend portfolio update",
                                "selftext": "[removed]",
                            },
                        ]
                    },
                )
            ]
        )
        client = ArcticShiftClient(rate_limit_per_sec=100.0, session=fake_session)  # type: ignore[arg-type]
        raw = client.fetch_posts(
            subreddit="investing",
            after_utc=spec.after_utc,
            before_utc=spec.before_utc,
            max_posts=100,
        )
        self.assertEqual(len(raw), 2)

        kw_pat = compile_keyword_pattern(DEFAULT_FOMC_KEYWORDS)
        df_norm = normalize_posts_for_event(raw, event_spec=spec, cal_dates=cal, keyword_pattern=kw_pat)
        self.assertEqual(len(df_norm), 2)
        self.assertTrue(bool(df_norm.loc[df_norm["post_id"] == "p1", "is_fomc_related"].iloc[0]))
        self.assertFalse(bool(df_norm.loc[df_norm["post_id"] == "p2", "is_fomc_related"].iloc[0]))
        self.assertEqual(df_norm.loc[df_norm["post_id"] == "p2", "selftext"].iloc[0], "")
        self.assertEqual(df_norm.loc[df_norm["post_id"] == "p1", "session_phase"].iloc[0], "pre_event")
        self.assertEqual(df_norm.loc[df_norm["post_id"] == "p2", "session_phase"].iloc[0], "post_event_day0")

        agg = aggregate_daily_reddit_activity(df_norm)
        self.assertEqual(len(agg), 2)
        self.assertEqual(int(agg["post_count"].sum()), 2)
        self.assertEqual(int(agg["fomc_post_count"].sum()), 1)


if __name__ == "__main__":
    unittest.main()
