"""30-Day Federal Funds Futures(ZQ) 기반 CME FedWatch 금리 확률 역산 및 Kuttner(2001) 서프라이즈 산출 모듈.

CME FedWatch 공식 방법론 핵심:
1. ZQ 선물 가격 -> 해당 달 월평균 실효연방기금금리(EFFR) 기대치:
       r_implied(M) = 100 - Price_ZQ(M)
2. FOMC 회의월 M (총 N일, 회의 결정일 k일 -> 익일 k+1일부터 새 금리 적용):
   - 회의 전 k일간 r_start, 회의 후 (N - k)일간 r_end 적용:
       r_implied(M) = (k / N) * r_start + ((N - k) / N) * r_end
   - 따라서 회의 후 기대금리:
       r_end = (N / (N - k)) * (r_implied(M) - (k / N) * r_start)
   - 월말 회의(N - k <= late_month_threshold, 예: 1월 31일, 7월 31일, 10월 29일)는 분모 (N-k)가 작아
     노이즈가 증폭되므로, 익월(M+1)에 FOMC 회의가 없으면 익월 ZQ(100 - P_{M+1})를 직접 r_end로 사용
     (CME FedWatch 앵커월 원칙 & Kuttner 2001 월말 규칙).
3. 25bp 단위 이항 확률 분포:
       steps = (r_end - r_start) / 0.25
       n_low = floor(steps),  n_high = n_low + 1
       P(n_high * 25bp) = steps - n_low,  P(n_low * 25bp) = 1 - P(n_high * 25bp)
4. Kuttner (2001) Monetary Policy Surprise:
   - 이벤트 당일(tau=0) vs 직전 거래일(tau=-1)의 ZQ 암묵금리 변화에 일수 가중치 N/(N-k) 적용
   - 월말 회의(N - k <= 5)는 익월 계약(M+1) 변화량 사용
"""

from __future__ import annotations

import calendar
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ET_TZ = ZoneInfo("America/New_York")
STEP_SIZE_PCT = 0.25  # 25bp = 0.25%p
DEFAULT_LATE_MONTH_DAYS_LEFT = 5  # 월말 잔여일 <= 5일이고 익월 비회의월이면 익월 ZQ 앵커 사용


def _shift_ym(ym: str, months: int) -> str:
    year = int(ym[:4])
    month = int(ym[5:7])
    total = year * 12 + (month - 1) + months
    ny, nm = divmod(total, 12)
    return f"{ny:04d}-{nm + 1:02d}"


def _days_in_month(ym: str) -> int:
    return calendar.monthrange(int(ym[:4]), int(ym[5:7]))[1]


def compute_fedwatch_distribution(expected_move_pct: float) -> dict[str, Any]:
    """기대 금리 변화폭(%p)을 CME FedWatch 25bp 이항 확률 분포로 변환합니다."""
    if not np.isfinite(expected_move_pct):
        return {
            "expected_move_bps": np.nan,
            "steps_25bp": np.nan,
            "move_low_bps": np.nan,
            "move_high_bps": np.nan,
            "prob_low": np.nan,
            "prob_high": np.nan,
            "most_likely_move_bps": np.nan,
            "prob_cut_75plus": np.nan,
            "prob_cut_50": np.nan,
            "prob_cut_25": np.nan,
            "prob_hold": np.nan,
            "prob_hike_25": np.nan,
            "prob_hike_50": np.nan,
            "prob_hike_75plus": np.nan,
            "prob_any_cut": np.nan,
            "prob_any_hike": np.nan,
            "uncertainty_entropy": np.nan,
            "uncertainty_var": np.nan,
            "uncertainty_std_bps": np.nan,
        }

    steps = expected_move_pct / STEP_SIZE_PCT
    n_low = int(math.floor(steps))
    n_high = n_low + 1
    p_high = float(steps - n_low)
    p_low = float(1.0 - p_high)

    # 부동소수점 경계 보정
    if p_high < 1e-12:
        p_high = 0.0
        p_low = 1.0
    elif p_low < 1e-12:
        p_low = 0.0
        p_high = 1.0

    move_low_bps = n_low * 25
    move_high_bps = n_high * 25
    most_likely = move_high_bps if p_high > p_low else move_low_bps

    buckets = {
        "prob_cut_75plus": 0.0,
        "prob_cut_50": 0.0,
        "prob_cut_25": 0.0,
        "prob_hold": 0.0,
        "prob_hike_25": 0.0,
        "prob_hike_50": 0.0,
        "prob_hike_75plus": 0.0,
    }
    prob_any_cut = 0.0
    prob_any_hike = 0.0

    for mv, pr in ((move_low_bps, p_low), (move_high_bps, p_high)):
        if pr <= 0.0:
            continue
        if mv <= -75:
            buckets["prob_cut_75plus"] += pr
        elif mv == -50:
            buckets["prob_cut_50"] += pr
        elif mv == -25:
            buckets["prob_cut_25"] += pr
        elif mv == 0:
            buckets["prob_hold"] += pr
        elif mv == 25:
            buckets["prob_hike_25"] += pr
        elif mv == 50:
            buckets["prob_hike_50"] += pr
        else:
            buckets["prob_hike_75plus"] += pr

        if mv < 0:
            prob_any_cut += pr
        elif mv > 0:
            prob_any_hike += pr

    # Shannon Entropy (0 = 100% 확신, ln(2)≈0.693 = 50:50 최대 불확실성)
    entropy = 0.0
    for pr in (p_low, p_high):
        if pr > 1e-15:
            entropy -= pr * math.log(pr)
    # 25bp 이항 분포 분산 (bps^2) 및 표준편차 (bps)
    uncertainty_var = float(p_low * p_high * (25.0 ** 2))
    uncertainty_std_bps = float(math.sqrt(max(uncertainty_var, 0.0)))

    return {
        "expected_move_bps": expected_move_pct * 100.0,
        "steps_25bp": steps,
        "move_low_bps": float(move_low_bps),
        "move_high_bps": float(move_high_bps),
        "prob_low": p_low,
        "prob_high": p_high,
        "most_likely_move_bps": float(most_likely),
        **buckets,
        "prob_any_cut": prob_any_cut,
        "prob_any_hike": prob_any_hike,
        "uncertainty_entropy": entropy,
        "uncertainty_var": uncertainty_var,
        "uncertainty_std_bps": uncertainty_std_bps,
    }


def merge_zq_prices(
    settlements_df: pd.DataFrame | None,
    ohlcv_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """ZQ 공식 정산가(settlement)를 우선 사용하고, 결측 시 ohlcv-1d 종가로 보완합니다."""
    parts: list[pd.DataFrame] = []
    if settlements_df is not None and not settlements_df.empty:
        s = settlements_df[["trade_date", "contract_ym", "settle_price"]].copy()
        s = s.rename(columns={"settle_price": "price"})
        s["price_source"] = "settlement"
        parts.append(s)

    if ohlcv_df is not None and not ohlcv_df.empty:
        o = ohlcv_df[["trade_date", "contract_ym", "close"]].copy()
        o = o.rename(columns={"close": "price"})
        o["price_source"] = "ohlcv_close"
        parts.append(o)

    if not parts:
        raise ValueError("ZQ settlement 또는 ohlcv-1d 데이터가 최소 하나 이상 필요합니다.")

    # settlement 우선 (concat 순서 + keep="first")
    combined = pd.concat(parts, ignore_index=True)
    combined = combined[combined["price"].notna() & (combined["price"] > 50.0) & (combined["price"] <= 105.0)]
    combined = (
        combined.drop_duplicates(subset=["trade_date", "contract_ym"], keep="first")
        .sort_values(["trade_date", "contract_ym"])
        .reset_index(drop=True)
    )
    combined["implied_rate"] = 100.0 - combined["price"]
    return combined


@dataclass
class FedWatchResult:
    """CME FedWatch 역산 결과 (일별 이벤트 윈도우 + 회의별 요약)."""

    daily_window_df: pd.DataFrame
    event_summary_df: pd.DataFrame


def compute_fedwatch_for_fomc_events(
    *,
    zq_df: pd.DataFrame,
    fomc_events_df: pd.DataFrame,
    trading_calendar: list[str],
    fred_effr_df: pd.DataFrame | None = None,
    windows: tuple[int, ...] = (2, 5, 10, 20),
    late_month_days_left: int = DEFAULT_LATE_MONTH_DAYS_LEFT,
) -> FedWatchResult:
    """FOMC 결정일(decision_day)별 연구 윈도우(`tau = -max_tau..+max_tau`)의 FedWatch 확률과 Kuttner 서프라이즈를 역산합니다."""
    windows_sorted = tuple(sorted({int(w) for w in windows if int(w) > 0}))
    max_tau = max(windows_sorted)
    cal_dates = sorted(set(trading_calendar))
    cal_idx = {d: i for i, d in enumerate(cal_dates)}

    # 1) ZQ 암묵금리 룩업: (trade_date, contract_ym) -> (implied_rate, price_source)
    zq_lookup: dict[tuple[str, str], tuple[float, str]] = {
        (str(r.trade_date), str(r.contract_ym)): (float(r.implied_rate), str(r.price_source))
        for r in zq_df.itertuples(index=False)
    }

    # 2) FRED EFFR 및 기준금리 상·하단 룩업 (선택)
    effr_map: dict[str, float] = {}
    taru_map: dict[str, float] = {}
    tarl_map: dict[str, float] = {}
    if fred_effr_df is not None and not fred_effr_df.empty:
        fdf = fred_effr_df.sort_values("date").copy()
        for col in ("effr", "target_upper", "target_lower"):
            if col in fdf.columns:
                fdf[col] = pd.to_numeric(fdf[col], errors="coerce").ffill()
        for r in fdf.itertuples(index=False):
            d = str(r.date)
            if hasattr(r, "effr") and np.isfinite(r.effr):
                effr_map[d] = float(r.effr)
            if hasattr(r, "target_upper") and np.isfinite(r.target_upper):
                taru_map[d] = float(r.target_upper)
            if hasattr(r, "target_lower") and np.isfinite(r.target_lower):
                tarl_map[d] = float(r.target_lower)

    # 3) FOMC decision_day 목록 추출 및 회의월 집합 구성
    dec_events = fomc_events_df[fomc_events_df["event_type"] == "decision_day"].copy()
    dec_events = dec_events.sort_values("effective_trading_date").reset_index(drop=True)
    fomc_months: set[str] = {str(d)[:7] for d in dec_events["release_date"]}

    def _lookup_effr_on_or_before(d_str: str) -> float:
        if not effr_map:
            return np.nan
        if d_str in effr_map:
            return effr_map[d_str]
        # 최대 5일 이전까지 탐색
        dt = date.fromisoformat(d_str)
        for back in range(1, 6):
            cand = (dt - pd.Timedelta(days=back)).isoformat()
            if cand in effr_map:
                return effr_map[cand]
        return np.nan

    def _estimate_start_rate(trade_date: str, meeting_ym: str) -> tuple[float, str]:
        """회의 직전 기준 실효금리(EFFR_start) 추정.

        우선순위:
        1. 직전월(M-1)이 비회의월이고 ZQ(M-1) 정산가가 존재 -> ZQ(M-1) 암묵금리 (CME 공식 앵커월 방식)
        2. FRED 실측 일별 EFFR(DFF) 존재 -> 거래일 기준 EFFR
        3. 직전월 ZQ(M-1) 존재 -> ZQ(M-1) 암묵금리 (폴백)
        """
        prev_ym = _shift_ym(meeting_ym, -1)
        prev_zq = zq_lookup.get((trade_date, prev_ym))
        if prev_ym not in fomc_months and prev_zq is not None:
            return prev_zq[0], "prev_non_fomc_zq"

        effr_val = _lookup_effr_on_or_before(trade_date)
        if np.isfinite(effr_val):
            return effr_val, "fred_effr"

        if prev_zq is not None:
            return prev_zq[0], "prev_month_zq_fallback"
        return np.nan, "missing"

    daily_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for ev in dec_events.itertuples(index=False):
        eff_d = str(ev.effective_trading_date)
        rel_d = str(ev.release_date)
        if eff_d not in cal_idx:
            continue
        t0 = cal_idx[eff_d]

        meeting_ym = rel_d[:7]
        next_ym = _shift_ym(meeting_ym, +1)
        m2_ym = _shift_ym(meeting_ym, +2)
        m3_ym = _shift_ym(meeting_ym, +3)
        m6_ym = _shift_ym(meeting_ym, +6)
        n_days = _days_in_month(meeting_ym)
        # 회의 결정일 k (발표 당일은 기존 금리, 익일 k+1일부터 새 금리 적용)
        k_day = int(rel_d[8:10])
        days_after = n_days - k_day
        next_is_non_fomc = next_ym not in fomc_months
        use_next_month_anchor = (days_after <= 0) or (
            days_after <= late_month_days_left and next_is_non_fomc
        )

        # 윈도우 내 tau -> row 매핑 (요약 계산용)
        tau_map: dict[int, dict[str, Any]] = {}

        for tau in range(-max_tau, max_tau + 1):
            idx = t0 + tau
            if idx < 0 or idx >= len(cal_dates):
                continue
            td = cal_dates[idx]

            cur_zq = zq_lookup.get((td, meeting_ym))
            nxt_zq = zq_lookup.get((td, next_ym))
            m2_zq = zq_lookup.get((td, m2_ym))
            m3_zq = zq_lookup.get((td, m3_ym))
            m6_zq = zq_lookup.get((td, m6_ym))
            r_cur = cur_zq[0] if cur_zq is not None else np.nan
            r_nxt = nxt_zq[0] if nxt_zq is not None else np.nan
            r_m2 = m2_zq[0] if m2_zq is not None else np.nan
            r_m3 = m3_zq[0] if m3_zq is not None else np.nan
            r_m6 = m6_zq[0] if m6_zq is not None else np.nan
            p_src = cur_zq[1] if cur_zq is not None else (nxt_zq[1] if nxt_zq is not None else "missing")

            r_start, start_src = _estimate_start_rate(td, meeting_ym)

            # 회의월 가중 역산 r_end
            if np.isfinite(r_cur) and np.isfinite(r_start) and days_after > 0:
                r_end_cur = (n_days / days_after) * (r_cur - (k_day / n_days) * r_start)
            else:
                r_end_cur = np.nan

            # 익월 비회의월 앵커 r_end
            r_end_nxt = r_nxt if (next_is_non_fomc and np.isfinite(r_nxt)) else np.nan

            # CME FedWatch 최종 r_end 선택
            if use_next_month_anchor and np.isfinite(r_end_nxt):
                r_end = r_end_nxt
                end_method = "next_month_anchor"
            elif np.isfinite(r_end_cur):
                r_end = r_end_cur
                end_method = "meeting_month_weighted"
            elif np.isfinite(r_end_nxt):
                r_end = r_end_nxt
                end_method = "next_month_fallback"
            else:
                r_end = np.nan
                end_method = "missing"

            exp_move_pct = (r_end - r_start) if (np.isfinite(r_end) and np.isfinite(r_start)) else np.nan
            dist = compute_fedwatch_distribution(exp_move_pct)

            drow = {
                "event_id": ev.event_id,
                "meeting_id": ev.meeting_id,
                "release_date": rel_d,
                "effective_trading_date": eff_d,
                "is_unscheduled": bool(ev.is_unscheduled),
                "tau": tau,
                "trade_date": td,
                "meeting_ym": meeting_ym,
                "days_in_month": n_days,
                "meeting_day": k_day,
                "days_after_meeting": days_after,
                "zq_cur_implied_rate": r_cur,
                "zq_next_implied_rate": r_nxt,
                "zq_m2_implied_rate": r_m2,
                "zq_m3_implied_rate": r_m3,
                "zq_m6_implied_rate": r_m6,
                "price_source": p_src,
                "effr_start": r_start,
                "effr_start_source": start_src,
                "effr_end": r_end,
                "effr_end_method": end_method,
                **dist,
            }
            daily_rows.append(drow)
            tau_map[tau] = drow

        # Kuttner (2001) Surprise 계산: tau=0 vs tau=-1
        r0 = tau_map.get(0)
        rm1 = tau_map.get(-1)
        kuttner_bps = np.nan
        kuttner_method = "missing"
        if r0 is not None and rm1 is not None:
            if use_next_month_anchor and np.isfinite(r0["zq_next_implied_rate"]) and np.isfinite(rm1["zq_next_implied_rate"]):
                kuttner_bps = (r0["zq_next_implied_rate"] - rm1["zq_next_implied_rate"]) * 100.0
                kuttner_method = "next_month_diff"
            elif days_after > 0 and np.isfinite(r0["zq_cur_implied_rate"]) and np.isfinite(rm1["zq_cur_implied_rate"]):
                scale = n_days / days_after
                kuttner_bps = scale * (r0["zq_cur_implied_rate"] - rm1["zq_cur_implied_rate"]) * 100.0
                kuttner_method = "kuttner_scaled_cur_month"
            elif np.isfinite(r0["zq_next_implied_rate"]) and np.isfinite(rm1["zq_next_implied_rate"]):
                kuttner_bps = (r0["zq_next_implied_rate"] - rm1["zq_next_implied_rate"]) * 100.0
                kuttner_method = "next_month_fallback"

        # Gürkaynak (2005) level & slope 서프라이즈 분리:
        # - level: 6주 이후 계약(M+2, 결측 시 M+3 -> M+1) 변화량 (단순 시점 변경 오염 제거)
        # - slope: 원월물(M+6, 결측 시 M+3) 변화량 - 근월물(M+1, 결측 시 M+2) 변화량 (정책경로 기울기)
        gurkaynak_level_bps = np.nan
        gurkaynak_slope_bps = np.nan
        if r0 is not None and rm1 is not None:
            for key in ("zq_m2_implied_rate", "zq_m3_implied_rate", "zq_next_implied_rate"):
                if np.isfinite(r0[key]) and np.isfinite(rm1[key]):
                    gurkaynak_level_bps = (r0[key] - rm1[key]) * 100.0
                    break
            far_diff = np.nan
            for key in ("zq_m6_implied_rate", "zq_m3_implied_rate"):
                if np.isfinite(r0[key]) and np.isfinite(rm1[key]):
                    far_diff = (r0[key] - rm1[key]) * 100.0
                    break
            near_diff = np.nan
            for key in ("zq_next_implied_rate", "zq_m2_implied_rate"):
                if np.isfinite(r0[key]) and np.isfinite(rm1[key]):
                    near_diff = (r0[key] - rm1[key]) * 100.0
                    break
            if np.isfinite(far_diff) and np.isfinite(near_diff):
                gurkaynak_slope_bps = far_diff - near_diff

        # 1층 방어: 사전기대(tau=-1) 정보 마감 시점 (직전 거래일 미국 동부 16:00 ET -> UTC ISO8601)
        info_cutoff_ts = None
        if rm1 is not None:
            dt_cut = datetime.fromisoformat(f"{rm1['trade_date']}T16:00:00").replace(tzinfo=ET_TZ)
            info_cutoff_ts = dt_cut.astimezone(timezone.utc).isoformat()

        # 실제 기준금리 변동 (FRED DFEDTARU 기준: t+1 vs t-1)
        actual_move_bps = np.nan
        if taru_map and (t0 - 1) >= 0 and (t0 + 1) < len(cal_dates):
            u_before = taru_map.get(cal_dates[t0 - 1])
            u_after = taru_map.get(cal_dates[t0 + 1])
            if u_before is not None and u_after is not None:
                actual_move_bps = (u_after - u_before) * 100.0

        exp_m1 = rm1["expected_move_bps"] if rm1 is not None else np.nan
        surprise_vs_actual = (
            actual_move_bps - exp_m1
            if np.isfinite(actual_move_bps) and np.isfinite(exp_m1)
            else np.nan
        )

        srow: dict[str, Any] = {
            "event_id": ev.event_id,
            "meeting_id": ev.meeting_id,
            "release_date": rel_d,
            "effective_trading_date": eff_d,
            "is_unscheduled": bool(ev.is_unscheduled),
            "meeting_ym": meeting_ym,
            "days_in_month": n_days,
            "days_after_meeting": days_after,
            "used_next_month_anchor": use_next_month_anchor,
            "info_cutoff_ts": info_cutoff_ts,
            "actual_move_bps": actual_move_bps,
            "kuttner_surprise_bps": kuttner_bps,
            "kuttner_method": kuttner_method,
            "gurkaynak_level_bps": gurkaynak_level_bps,
            "gurkaynak_slope_bps": gurkaynak_slope_bps,
            "surprise_vs_actual_bps": surprise_vs_actual,
            # 발표 직전(tau=-1) FedWatch 확률 스냅샷 (1층 exp_rate_mkt / unc_mkt 원천)
            "m1_effr_start": rm1["effr_start"] if rm1 else np.nan,
            "m1_effr_end": rm1["effr_end"] if rm1 else np.nan,
            "m1_expected_move_bps": exp_m1,
            "m1_most_likely_move_bps": rm1["most_likely_move_bps"] if rm1 else np.nan,
            "m1_prob_cut_50": rm1["prob_cut_50"] if rm1 else np.nan,
            "m1_prob_cut_25": rm1["prob_cut_25"] if rm1 else np.nan,
            "m1_prob_hold": rm1["prob_hold"] if rm1 else np.nan,
            "m1_prob_hike_25": rm1["prob_hike_25"] if rm1 else np.nan,
            "m1_prob_hike_50": rm1["prob_hike_50"] if rm1 else np.nan,
            "m1_prob_any_cut": rm1["prob_any_cut"] if rm1 else np.nan,
            "m1_prob_any_hike": rm1["prob_any_hike"] if rm1 else np.nan,
            "m1_uncertainty_entropy": rm1["uncertainty_entropy"] if rm1 else np.nan,
            "m1_uncertainty_var": rm1["uncertainty_var"] if rm1 else np.nan,
            "m1_uncertainty_std_bps": rm1["uncertainty_std_bps"] if rm1 else np.nan,
        }

        # 사전 기조 변화 (tau = -2, -5, -10, -20 -> -1 동안 시장 컨센서스가 얼마나 이동했는지)
        for k in windows_sorted:
            rk = tau_map.get(-k)
            ek = rk["expected_move_bps"] if rk is not None else np.nan
            srow[f"pre_m{k}_expected_move_bps"] = ek
            srow[f"pre_m{k}_prob_hold"] = rk["prob_hold"] if rk is not None else np.nan
            srow[f"pre_m{k}_entropy"] = rk["uncertainty_entropy"] if rk is not None else np.nan
            srow[f"consensus_shift_m{k}_to_m1_bps"] = (
                exp_m1 - ek if np.isfinite(exp_m1) and np.isfinite(ek) else np.nan
            )

        summary_rows.append(srow)

    return FedWatchResult(
        daily_window_df=pd.DataFrame(daily_rows),
        event_summary_df=pd.DataFrame(summary_rows),
    )
