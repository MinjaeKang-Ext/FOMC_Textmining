"""수집 기간, 주기(일봉/분봉), 대상, API 호출 속도 등 사용자 설정을 관리하는 모듈.

필요에 따라 아래 값을 수정하거나, 실행 시 CLI 옵션(--freq, --start, --end 등)으로 덮어쓸 수 있습니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# =============================================================================
# 1. 수집 주기 및 기간 설정 (미국 현지 일자 기준)
#    ※ 나중에 원하는 기간으로 여기를 수정하거나 CLI 인자(--start, --end)를 넘기면 됩니다.
# =============================================================================
DEFAULT_FREQ: Literal["daily", "minute"] = "daily"
DEFAULT_START_DATE: str | None = "2011-01-01"
DEFAULT_END_DATE: str | None = "2026-11-30"
DEFAULT_ADJUSTED_PRICE: bool = True   # 일봉 수정주가 반영 여부 (MODP="1")
DEFAULT_INCLUDE_REMOVED: bool = True  # 나스닥 100 과거 편출 종목 포함 여부 (생존편향 완화)

# =============================================================================
# 2. 수집 대상 설정
# =============================================================================
# 나스닥 100 선물 (KIS frgn_code.mst 공식 코드, FHKST03030100, market_div_code="N")
# - ENXH: CME E-Mini Nasdaq 100 지수선물 연속 일봉 (2008년~현재 제공)
DEFAULT_FUTURES_SYMBOLS: dict[str, str] = {
    "ENXH": "E_MINI_NASDAQ_100_FUTURES",
}

# 나스닥 현물 지수 (FHKST03030100 일봉 / FHKST03030200 분봉, market_div_code="N")
# - NDX:  나스닥 100 지수 (일봉 1985-10-01~)
# - COMP: 나스닥 종합지수 (일봉 2000-01-03~)
DEFAULT_INDEX_SYMBOLS: dict[str, str] = {
    "NDX": "NASDAQ_100_INDEX",
    "COMP": "NASDAQ_COMPOSITE_INDEX",
}

# 나스닥 지수 추종 ETF (HHDFS76240000 수정주가 일봉 / HHDFS76950200 분봉)
# - QQQ:  나스닥 100 ETF (Invesco QQQ Trust)
# - ONEQ: 나스닥 종합지수 ETF (Fidelity Nasdaq Composite Index ETF)
DEFAULT_ETF_SYMBOLS: dict[str, str] = {
    "QQQ": "NASDAQ_100_ETF",
    "ONEQ": "NASDAQ_COMPOSITE_ETF",
}
# 이전 버전 호환 별칭
DEFAULT_INDEX_PROXY_ETFS = DEFAULT_ETF_SYMBOLS

# =============================================================================
# 3. API 호출 및 분봉 설정
# =============================================================================
DEFAULT_INTERVAL_MINUTES: int = 1        # --freq minute일 때 분봉 간격(1/5/30/60 등)
DEFAULT_EXCHANGE_CODE: str = "NAS"       # 나스닥 거래소 코드
DEFAULT_INCLUDE_PREV_DAY: bool = True    # 분봉 PINC="1" (전일 포함)
DEFAULT_RECORDS_PER_CALL: int = 120      # 분봉 1회 요청 건수 (최대 120)
DEFAULT_MAX_PAGES_PER_SYMBOL: int = 500  # 종목당 최대 연속조회 페이지 수 안전장치

# 실전 계좌 초당 호출 한도 (연속조회 실측 기준 5 req/s 이하가 HTTP 500/EGW00201 없이 안정적)
DEFAULT_RATE_LIMIT_PER_SEC: float = 5.0
DEFAULT_REQUEST_TIMEOUT_SEC: float = 15.0
DEFAULT_MAX_RETRIES: int = 4

# =============================================================================
# 4. 마스터 파일 / 나스닥100 구성종목 API / 저장 경로 설정
# =============================================================================
NASDAQ_MASTER_URL: str = "https://new.real.download.dws.co.kr/common/master/nasmst.cod.zip"
US_EXCHANGE_MASTER_URLS: dict[str, str] = {
    "NAS": "https://new.real.download.dws.co.kr/common/master/nasmst.cod.zip",
    "NYS": "https://new.real.download.dws.co.kr/common/master/nysmst.cod.zip",
    "AMS": "https://new.real.download.dws.co.kr/common/master/amsmst.cod.zip",
}
NASDAQ100_API_URL: str = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
NASDAQ100_HISTORY_YAML_URL_TEMPLATE: str = (
    "https://raw.githubusercontent.com/jmccarrell/n100tickers/main/"
    "src/nasdaq_100_ticker_history/n100-ticker-changes-{year}.yaml"
)

# nasmst.cod의 증권구분(stis) 코드:
#   "1": 지수, "2": 주식(보통주/ADR), "3": ETP(ETF/ETN), "4": 워런트
DEFAULT_SECURITY_TYPES: tuple[str, ...] = ("2",)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_TOKEN_CACHE_PATH: Path = PROJECT_ROOT / ".kis_token_cache.json"
DEFAULT_OUTPUT_FORMAT: Literal["parquet", "csv"] = "parquet"


@dataclass
class CollectorConfig:
    """수집 작업 실행 설정."""

    freq: Literal["daily", "minute"] = DEFAULT_FREQ
    start_date: str | None = DEFAULT_START_DATE
    end_date: str | None = DEFAULT_END_DATE
    adjusted_price: bool = DEFAULT_ADJUSTED_PRICE
    include_removed: bool = DEFAULT_INCLUDE_REMOVED
    interval_minutes: int = DEFAULT_INTERVAL_MINUTES
    exchange_code: str = DEFAULT_EXCHANGE_CODE
    include_prev_day: bool = DEFAULT_INCLUDE_PREV_DAY
    records_per_call: int = DEFAULT_RECORDS_PER_CALL
    max_pages_per_symbol: int = DEFAULT_MAX_PAGES_PER_SYMBOL
    rate_limit_per_sec: float = DEFAULT_RATE_LIMIT_PER_SEC
    request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC
    max_retries: int = DEFAULT_MAX_RETRIES
    futures_symbols: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_FUTURES_SYMBOLS))
    index_symbols: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_INDEX_SYMBOLS))
    etf_symbols: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ETF_SYMBOLS))
    security_types: tuple[str, ...] = DEFAULT_SECURITY_TYPES
    data_dir: Path = DEFAULT_DATA_DIR
    token_cache_path: Path = DEFAULT_TOKEN_CACHE_PATH
    output_format: Literal["parquet", "csv"] = DEFAULT_OUTPUT_FORMAT
    resume: bool = True
    refresh_master: bool = False
    merge_output: bool = False
