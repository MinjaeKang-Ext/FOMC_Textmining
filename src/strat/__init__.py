"""4대 FOMC 이벤트 전략 패키지 (C: 횡단면 롱숏 주 엔진, A: 베타 프리미엄, D: 의사록 잔차, B: 변동폭 스프레드)."""

from src.strat.strategy_a import run_strategy_a
from src.strat.strategy_b import compute_tail_risk_report, extract_event_only_iv, run_strategy_b
from src.strat.strategy_c import neutralize_long_short_weights, run_strategy_c
from src.strat.strategy_d import compute_minutes_residual_disagreement, run_strategy_d

__all__ = [
    "compute_minutes_residual_disagreement",
    "compute_tail_risk_report",
    "extract_event_only_iv",
    "neutralize_long_short_weights",
    "run_strategy_a",
    "run_strategy_b",
    "run_strategy_c",
    "run_strategy_d",
]
