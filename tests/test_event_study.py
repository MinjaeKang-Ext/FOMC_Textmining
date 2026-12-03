"""FOMC PDF 파서 및 다중 윈도우(±2,5,10,20) / CAR 이벤트 스터디 파이프라인 단위 테스트."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.event_study import (
    _cum_ar_anchored,
    _cum_ret_anchored,
    _fit_market_model_ols,
    _window_compound_return,
    _window_sum,
    prepare_aligned_series,
)
from src.fomc_parser import clean_extracted_text


class TestEventStudySuite(unittest.TestCase):
    def test_clean_extracted_text(self) -> None:
        raw = "Line 1   with\xa0nbsp\r\n\r\n\r\n\r\n  Line 2\t\there  \n"
        self.assertEqual(clean_extracted_text(raw), "Line 1 with nbsp\n\nLine 2 here")

    def test_market_model_ols_exact(self) -> None:
        rng = np.random.default_rng(42)
        r_mkt = rng.normal(0.0005, 0.015, size=100)
        true_alpha = 0.0012
        true_beta = 1.35
        r_stock = true_alpha + true_beta * r_mkt
        alpha, beta, r2, resid_std, n = _fit_market_model_ols(r_stock, r_mkt, min_obs=40)
        self.assertEqual(n, 100)
        self.assertAlmostEqual(alpha, true_alpha, places=10)
        self.assertAlmostEqual(beta, true_beta, places=10)
        self.assertAlmostEqual(r2, 1.0, places=10)
        self.assertAlmostEqual(resid_std, 0.0, places=10)

        # 관측치 부족 시 NaN 반환 확인
        a2, b2, _, _, n2 = _fit_market_model_ols(r_stock[:10], r_mkt[:10], min_obs=40)
        self.assertEqual(n2, 10)
        self.assertTrue(np.isnan(a2))
        self.assertTrue(np.isnan(b2))

    def test_anchored_cum_ar_and_cum_ret(self) -> None:
        # tau = -2, -1, 0, +1, +2 (anchor at tau=-1 -> idx=1)
        ar = np.array([0.01, 0.02, 0.03, -0.01, 0.04])
        car = _cum_ar_anchored(ar, anchor_idx=1)
        self.assertAlmostEqual(car[0], -0.02, places=10)  # tau=-2 -> -ar[-1]
        self.assertAlmostEqual(car[1], 0.0, places=10)    # tau=-1 -> 0
        self.assertAlmostEqual(car[2], 0.03, places=10)   # tau=0 -> ar[0]
        self.assertAlmostEqual(car[3], 0.02, places=10)   # tau=+1 -> ar[0]+ar[+1]
        self.assertAlmostEqual(car[4], 0.06, places=10)   # tau=+2 -> ar[0]+ar[+1]+ar[+2]

        # 구간 합계 CAR 검증
        self.assertAlmostEqual(_window_sum(ar, 1, 3), 0.02 + 0.03 - 0.01, places=10)
        # 복리 누적수익률 검증
        self.assertAlmostEqual(
            _window_compound_return(ar, 2, 3),
            (1.03 * 0.99) - 1.0,
            places=10,
        )

        # 종가 기준 누적수익률 검증
        closes = np.array([98.0, 100.0, 105.0, 110.0, 99.0])
        cr = _cum_ret_anchored(closes, anchor_idx=1)
        self.assertAlmostEqual(cr[1], 0.0, places=10)
        self.assertAlmostEqual(cr[2], 0.05, places=10)
        self.assertAlmostEqual(cr[4], -0.01, places=10)

    def test_prepare_aligned_series_returns_and_vol_ratio(self) -> None:
        dates = [f"2020-01-{d:02d}" for d in range(1, 26)]
        df = pd.DataFrame(
            {
                "date": dates,
                "open": [100.0 + i for i in range(25)],
                "high": [102.0 + i for i in range(25)],
                "low": [99.0 + i for i in range(25)],
                "close": [101.0 + i for i in range(25)],
                "volume": [1000.0] * 24 + [3000.0],
            }
        )
        ser = prepare_aligned_series(df, dates, symbol="TEST", exchange="NAS", asset_group="stock")
        self.assertTrue(np.isnan(ser.daily_ret[0]))
        self.assertAlmostEqual(ser.daily_ret[1], 102.0 / 101.0 - 1.0, places=10)
        self.assertAlmostEqual(ser.gap_ret[1], 101.0 / 101.0 - 1.0, places=10)
        self.assertAlmostEqual(ser.intraday_ret[1], 102.0 / 101.0 - 1.0, places=10)
        # 마지막 날 거래량 3000 / 직전 20일 평균 1000 = 3.0
        self.assertAlmostEqual(ser.vol_ratio[-1], 3.0, places=10)


if __name__ == "__main__":
    unittest.main()
