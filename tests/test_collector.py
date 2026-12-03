"""KIS API 클라이언트(일봉/분봉), 마스터 로더, 수집기 단위 테스트 (Mock 기반)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from config import CollectorConfig
from src.collector import NasdaqDataCollector, _build_period_tag
from src.kis_client import KISClient, parse_boundary_datetime
from src.master_loader import (
    MASTER_COLUMNS,
    _parse_n100_changes_yaml,
    load_tickers_from_file,
    parse_nasdaq_master,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    """KIS REST API 동작을 모사하는 Mock 세션."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self.responses.pop(0)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self.responses.pop(0)


class TestCollectorSuite(unittest.TestCase):
    def test_parse_boundary_datetime(self) -> None:
        self.assertEqual(
            parse_boundary_datetime("2012-01-01", is_end=False),
            datetime(2012, 1, 1, 0, 0, 0),
        )
        self.assertEqual(
            parse_boundary_datetime("2026.11.30", is_end=True),
            datetime(2026, 11, 30, 23, 59, 59),
        )
        self.assertEqual(
            parse_boundary_datetime("2026-11-01 09:30", is_end=True),
            datetime(2026, 11, 1, 9, 30, 59),
        )
        self.assertIsNone(parse_boundary_datetime(None, is_end=False))

    def test_token_caching_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / ".kis_token_cache.json"
            future = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            session = FakeSession(
                [
                    FakeResponse(
                        200,
                        {"access_token": "tok_abc123", "access_token_token_expired": future},
                    )
                ]
            )
            client1 = KISClient(
                app_key="REAL_KEY",
                app_secret="REAL_SECRET",
                token_cache_path=cache_path,
                session=session,
            )
            self.assertEqual(client1.get_access_token(), "tok_abc123")
            self.assertEqual(len(session.calls), 1)

            session2 = FakeSession([])
            client2 = KISClient(
                app_key="REAL_KEY",
                app_secret="REAL_SECRET",
                token_cache_path=cache_path,
                session=session2,
            )
            self.assertEqual(client2.get_access_token(), "tok_abc123")
            self.assertEqual(len(session2.calls), 0)

    def test_fetch_overseas_index_daily_sliding_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "token.json"
            future = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            session = FakeSession(
                [
                    FakeResponse(200, {"access_token": "tok", "access_token_token_expired": future}),
                    # Page 1: 2012-01-05, 2012-01-04
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"hts_kor_isnm": "E-Mini Nasdaq 100 지수선물"},
                            "output2": [
                                {
                                    "stck_bsop_date": "20120105",
                                    "ovrs_nmix_oprc": "2340.0",
                                    "ovrs_nmix_hgpr": "2360.0",
                                    "ovrs_nmix_lwpr": "2335.0",
                                    "ovrs_nmix_prpr": "2355.0",
                                    "acml_vol": "200000",
                                    "mod_yn": "N",
                                },
                                {
                                    "stck_bsop_date": "20120104",
                                    "ovrs_nmix_oprc": "2330.0",
                                    "ovrs_nmix_hgpr": "2345.0",
                                    "ovrs_nmix_lwpr": "2320.0",
                                    "ovrs_nmix_prpr": "2340.0",
                                    "acml_vol": "190000",
                                    "mod_yn": "N",
                                },
                            ],
                        },
                    ),
                    # Page 2: 2012-01-03 (FID_INPUT_DATE_2 = 20120103)
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"hts_kor_isnm": "E-Mini Nasdaq 100 지수선물"},
                            "output2": [
                                {
                                    "stck_bsop_date": "20120103",
                                    "ovrs_nmix_oprc": "2310.0",
                                    "ovrs_nmix_hgpr": "2335.0",
                                    "ovrs_nmix_lwpr": "2305.0",
                                    "ovrs_nmix_prpr": "2330.0",
                                    "acml_vol": "180000",
                                    "mod_yn": "N",
                                },
                            ],
                        },
                    ),
                    # Page 3: empty -> stop
                    FakeResponse(200, {"rt_cd": "0", "output1": {}, "output2": []}),
                ]
            )
            client = KISClient(
                app_key="K",
                app_secret="S",
                token_cache_path=cache_path,
                rate_limit_per_sec=100,
                session=session,
            )
            res = client.fetch_overseas_index_daily_chart(
                "ENXH", start_date="2012-01-01", end_date="2012-01-05", asset_type="futures"
            )
            self.assertEqual(res.filtered_rows, 3)
            self.assertEqual(res.df["date"].tolist(), ["2012-01-03", "2012-01-04", "2012-01-05"])
            self.assertFalse(res.truncated_before_start)

            gets = [c for c in session.calls if c["method"] == "GET"]
            self.assertEqual(gets[1]["params"]["FID_INPUT_DATE_2"], "20120103")

    def test_fetch_overseas_stock_daily_adjusted_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "token.json"
            future = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            session = FakeSession(
                [
                    FakeResponse(200, {"access_token": "tok", "access_token_token_expired": future}),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASQQQ"},
                            "output2": [
                                {
                                    "xymd": "20120105",
                                    "open": "56.0",
                                    "high": "56.8",
                                    "low": "55.9",
                                    "clos": "56.7",
                                    "tvol": "40000000",
                                    "tamt": "2200000000",
                                    "diff": "0.5",
                                    "rate": "0.89",
                                },
                                {
                                    "xymd": "20120104",
                                    "open": "55.8",
                                    "high": "56.3",
                                    "low": "55.5",
                                    "clos": "56.2",
                                    "tvol": "38000000",
                                    "tamt": "2100000000",
                                    "diff": "0.2",
                                    "rate": "0.36",
                                },
                            ],
                        },
                    ),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASQQQ"},
                            "output2": [
                                {
                                    "xymd": "20120103",
                                    "open": "55.5",
                                    "high": "56.1",
                                    "low": "55.4",
                                    "clos": "56.0",
                                    "tvol": "42000000",
                                    "tamt": "2300000000",
                                    "diff": "0.8",
                                    "rate": "1.45",
                                },
                                {
                                    "xymd": "20111230",
                                    "open": "55.0",
                                    "high": "55.3",
                                    "low": "54.9",
                                    "clos": "55.2",
                                    "tvol": "30000000",
                                    "tamt": "1650000000",
                                    "diff": "-0.1",
                                    "rate": "-0.18",
                                },
                            ],
                        },
                    ),
                ]
            )
            client = KISClient(
                app_key="K",
                app_secret="S",
                token_cache_path=cache_path,
                rate_limit_per_sec=100,
                session=session,
            )
            res = client.fetch_overseas_stock_daily_chart(
                "QQQ", start_date="2012-01-01", end_date="2012-01-05", adjusted=True
            )
            self.assertEqual(res.pages_fetched, 2)
            self.assertEqual(res.filtered_rows, 3)
            self.assertEqual(res.df["date"].tolist(), ["2012-01-03", "2012-01-04", "2012-01-05"])
            self.assertTrue(all(res.df["adjusted"].tolist()))

            gets = [c for c in session.calls if c["method"] == "GET"]
            self.assertEqual(gets[0]["params"]["MODP"], "1")
            self.assertEqual(gets[1]["params"]["BYMD"], "20120103")

    def test_fetch_overseas_stock_minute_pagination_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "token.json"
            future = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            session = FakeSession(
                [
                    FakeResponse(200, {"access_token": "tok", "access_token_token_expired": future}),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASAAPL", "next": "1"},
                            "output2": [
                                {
                                    "xymd": "20261120",
                                    "xhms": "155900",
                                    "kymd": "20261121",
                                    "khms": "055900",
                                    "open": "230.0",
                                    "high": "231.0",
                                    "low": "229.5",
                                    "last": "230.5",
                                    "evol": "1000",
                                    "eamt": "230500",
                                },
                                {
                                    "xymd": "20261120",
                                    "xhms": "155800",
                                    "kymd": "20261121",
                                    "khms": "055800",
                                    "open": "229.0",
                                    "high": "230.2",
                                    "low": "228.9",
                                    "last": "230.0",
                                    "evol": "900",
                                    "eamt": "207000",
                                },
                            ],
                        },
                    ),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASAAPL", "next": "1"},
                            "output2": [
                                {
                                    "xymd": "20261120",
                                    "xhms": "155700",
                                    "kymd": "20261121",
                                    "khms": "055700",
                                    "open": "228.5",
                                    "high": "229.2",
                                    "low": "228.0",
                                    "last": "229.0",
                                    "evol": "800",
                                    "eamt": "183200",
                                },
                            ],
                        },
                    ),
                ]
            )
            client = KISClient(
                app_key="K",
                app_secret="S",
                token_cache_path=cache_path,
                rate_limit_per_sec=100,
                session=session,
            )
            res = client.fetch_overseas_stock_minute_chart(
                "AAPL",
                start_date="2026-11-20 15:57:00",
                end_date="2026-11-20 15:58:59",
            )
            self.assertEqual(res.filtered_rows, 2)
            self.assertEqual(res.df["local_time"].tolist(), ["155700", "155800"])

    def test_master_parser_and_custom_ticker_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cod_path = Path(tmpdir) / "nasmst.cod"

            def _make_row(symb: str, stis: str, enam: str) -> str:
                vals = [""] * len(MASTER_COLUMNS)
                vals[0] = "US"
                vals[2] = "NAS"
                vals[4] = symb
                vals[7] = enam
                vals[8] = stis
                vals[9] = "USD"
                return "\t".join(vals)

            cod_path.write_text(
                "\n".join(
                    [
                        _make_row("AAPL", "2", "APPLE INC"),
                        _make_row("QQQ", "3", "INVESCO QQQ TRUST"),
                        _make_row("NVDA", "2", "NVIDIA CORP"),
                    ]
                ),
                encoding="cp949",
            )

            stocks_only = parse_nasdaq_master(cod_path, security_types=("2",))
            self.assertEqual(stocks_only["symb"].tolist(), ["AAPL", "NVDA"])

            txt_path = Path(tmpdir) / "tickers.txt"
            txt_path.write_text("# comment\naapl\nNVDA, MSFT\nAAPL\n", encoding="utf-8")
            self.assertEqual(load_tickers_from_file(txt_path), ["AAPL", "NVDA", "MSFT"])

    def test_daily_collector_merge_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_path = tmp / "token.json"
            future = (datetime.now() + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S")
            session = FakeSession(
                [
                    FakeResponse(200, {"access_token": "tok", "access_token_token_expired": future}),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASQQQ"},
                            "output2": [
                                {
                                    "xymd": "20261130",
                                    "open": "650.0",
                                    "high": "660.0",
                                    "low": "648.0",
                                    "clos": "659.5",
                                    "tvol": "50000000",
                                    "tamt": "32000000000",
                                    "diff": "5.0",
                                    "rate": "0.76",
                                }
                            ],
                        },
                    ),
                    FakeResponse(
                        200,
                        {
                            "rt_cd": "0",
                            "output1": {"rsym": "DNASONEQ"},
                            "output2": [
                                {
                                    "xymd": "20261130",
                                    "open": "95.9",
                                    "high": "96.9",
                                    "low": "95.6",
                                    "clos": "96.5",
                                    "tvol": "600000",
                                    "tamt": "59000000",
                                    "diff": "1.2",
                                    "rate": "1.33",
                                }
                            ],
                        },
                    ),
                ]
            )
            client = KISClient(
                app_key="K",
                app_secret="S",
                token_cache_path=cache_path,
                rate_limit_per_sec=100,
                session=session,
            )
            cfg = CollectorConfig(
                freq="daily",
                start_date="2026-11-30",
                end_date="2026-11-30",
                adjusted_price=True,
                data_dir=tmp / "data",
                output_format="csv",
                resume=True,
                merge_output=True,
            )
            collector = NasdaqDataCollector(client, cfg)
            res = collector.collect_etfs()
            self.assertEqual([r["status"] for r in res], ["ok", "ok"])

            tag = _build_period_tag("2026-11-30", "2026-11-30", freq="daily", adjusted=True, include_adj_tag=True)
            merged_csv = tmp / "data" / "etfs" / tag / "_merged_etfs.csv"
            self.assertTrue(merged_csv.exists())
            merged_df = pd.read_csv(merged_csv)
            self.assertEqual(sorted(merged_df["symbol"].tolist()), ["ONEQ", "QQQ"])

            # 재실행 시 이어받기 건너뜀 확인
            res2 = collector.collect_etfs()
            self.assertEqual([r["status"] for r in res2], ["skipped_resume", "skipped_resume"])

    def test_parse_n100_changes_yaml(self) -> None:
        sample = """---
year: 2012
tickers_on_Jan_1:
  - AAPL
  - HANS
  - ORCL
changes:
  # comment line
  '2012-01-09':
    difference:
      - HANS
    union:
      - MNST
  "2012-07-15":
    difference:
      - ORCL
"""
        parsed = _parse_n100_changes_yaml(sample)
        self.assertEqual(parsed["tickers_on_Jan_1"], ["AAPL", "HANS", "ORCL"])
        self.assertEqual(parsed["changes"]["2012-01-09"]["difference"], ["HANS"])
        self.assertEqual(parsed["changes"]["2012-01-09"]["union"], ["MNST"])
        self.assertEqual(parsed["changes"]["2012-07-15"]["difference"], ["ORCL"])


if __name__ == "__main__":
    unittest.main()
