"""한국투자증권(KIS) Open API 클라이언트.

지원 API:
1. OAuth 접근토큰 발급 (/oauth2/tokenP) + 로컬 파일 캐싱
2. 해외지수/선물 일봉조회 (TR_ID: FHKST03030100, /uapi/overseas-price/v1/quotations/inquire-daily-chartprice)
   - 나스닥100 지수(NDX), 나스닥 종합지수(COMP), E-Mini 나스닥100 선물(ENXH)
   - 날짜 슬라이딩 연속조회로 2012년~현재 등 장기 일봉 수집 가능
3. 해외주식/ETF 수정주가 일봉조회 (TR_ID: HHDFS76240000, /uapi/overseas-price/v1/quotations/dailyprice)
   - 나스닥100 ETF(QQQ), 나스닥 종합지수 ETF(ONEQ), 나스닥100/전체 개별종목
   - MODP="1"(수정주가) 지원, BYMD 슬라이딩 연속조회로 2007-08-20 이후 장기 일봉 수집 가능
4. 해외지수분봉조회 (TR_ID: FHKST03030200, /uapi/overseas-price/v1/quotations/inquire-time-indexchartprice)
   - 실전투자 전용, 1회 최대 102건(최근 약 1시간 42분), 연속조회 불가
5. 해외주식분봉조회 (TR_ID: HHDFS76950200, /uapi/overseas-price/v1/quotations/inquire-time-itemchartprice)
   - 실전투자 전용, 1회 최대 120건, KEYB 연속조회 지원 (서버 보관 한계: 최근 약 1개월)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from config import DEFAULT_TOKEN_CACHE_PATH

logger = logging.getLogger(__name__)

REAL_BASE_URL = "https://openapi.koreainvestment.com:9443"
TOKEN_ENDPOINT = "/oauth2/tokenP"

# 일봉 엔드포인트 & TR ID
OVERSEAS_INDEX_DAILY_ENDPOINT = "/uapi/overseas-price/v1/quotations/inquire-daily-chartprice"
OVERSEAS_STOCK_DAILY_ENDPOINT = "/uapi/overseas-price/v1/quotations/dailyprice"
TR_ID_OVERSEAS_INDEX_DAILY = "FHKST03030100"
TR_ID_OVERSEAS_STOCK_DAILY = "HHDFS76240000"

# 분봉 엔드포인트 & TR ID
OVERSEAS_INDEX_MINUTE_ENDPOINT = "/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice"
OVERSEAS_STOCK_MINUTE_ENDPOINT = "/uapi/overseas-price/v1/quotations/inquire-time-itemchartprice"
TR_ID_OVERSEAS_INDEX_MINUTE = "FHKST03030200"
TR_ID_OVERSEAS_STOCK_MINUTE = "HHDFS76950200"

# 토큰 만료/오류 및 속도 제한 관련 KIS 에러 코드
TOKEN_ERROR_CODES = {"EGW00121", "EGW00123"}
RATE_LIMIT_ERROR_CODES = {"EGW00201"}


class KISAPIError(RuntimeError):
    """KIS Open API 호출 실패 예외."""

    def __init__(self, message: str, *, msg_cd: str = "", status_code: int | None = None) -> None:
        super().__init__(message)
        self.msg_cd = msg_cd
        self.status_code = status_code


@dataclass
class FetchResult:
    """단일 심볼(종목/지수/선물/ETF) 수집 결과 및 진단 메타데이터."""

    symbol: str
    asset_type: str  # "futures" | "index" | "etf" | "stock" | "index_proxy"
    df: pd.DataFrame
    pages_fetched: int = 0
    raw_rows: int = 0
    filtered_rows: int = 0
    earliest_local_dt: str | None = None
    latest_local_dt: str | None = None
    reached_server_limit: bool = False
    truncated_before_start: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def parse_boundary_datetime(value: str | None, *, is_end: bool) -> datetime | None:
    """사용자 입력 기간 문자열을 datetime으로 정규화합니다.

    허용 형식:
      - YYYY-MM-DD
      - YYYY.MM.DD
      - YYYYMMDD
      - YYYY-MM-DD HH:MM
      - YYYY-MM-DD HH:MM:SS
      - YYYYMMDDHHMMSS
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None

    date_only_formats = ("%Y-%m-%d", "%Y.%m.%d", "%Y%m%d")
    for fmt in date_only_formats:
        try:
            dt = datetime.strptime(text, fmt)
            if is_end:
                return dt.replace(hour=23, minute=59, second=59)
            return dt.replace(hour=0, minute=0, second=0)
        except ValueError:
            continue

    datetime_formats = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y%m%d%H%M%S",
    )
    for fmt in datetime_formats:
        try:
            dt = datetime.strptime(text, fmt)
            if fmt == "%Y-%m-%d %H:%M" and is_end:
                return dt.replace(second=59)
            return dt
        except ValueError:
            continue

    raise ValueError(
        f"지원하지 않는 날짜/시간 형식입니다: '{value}'. "
        "예: '2012-01-01', '2026-11-30', '2026-11-30 14:35:00'"
    )


def _first_non_empty(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return ""


def _to_float(val: str) -> float | None:
    if not val:
        return None
    try:
        return float(val.replace(",", ""))
    except ValueError:
        return None


def _parse_yyyymmdd(date_str: str) -> date | None:
    d = date_str.strip()
    if len(d) != 8 or not d.isdigit():
        return None
    try:
        return datetime.strptime(d, "%Y%m%d").date()
    except ValueError:
        return None


def _parse_yyyymmdd_hhmmss(date_str: str, time_str: str) -> datetime | None:
    d = date_str.strip()
    t = time_str.strip()
    if not d or not t:
        return None
    if len(t) == 4:
        t = t + "00"
    elif len(t) == 5:
        t = "0" + t
    elif len(t) < 6:
        t = t.zfill(6)
    try:
        return datetime.strptime(f"{d}{t[:6]}", "%Y%m%d%H%M%S")
    except ValueError:
        return None


class SlidingWindowRateLimiter:
    """초당 호출 건수 제한을 지키는 스레드 안전 레이트 리미터."""

    def __init__(self, max_calls_per_sec: float) -> None:
        self.max_calls_per_sec = max(0.5, float(max_calls_per_sec))
        self.min_interval = 1.0 / self.max_calls_per_sec
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= 1.0:
                    self._timestamps.popleft()

                if len(self._timestamps) < max(1, int(self.max_calls_per_sec)):
                    if not self._timestamps or (now - self._timestamps[-1]) >= self.min_interval:
                        self._timestamps.append(now)
                        return
                    sleep_for = self.min_interval - (now - self._timestamps[-1])
                else:
                    sleep_for = 1.0 - (now - self._timestamps[0]) + 0.01

            if sleep_for > 0:
                time.sleep(sleep_for)


class KISClient:
    """한국투자증권 Open API REST 클라이언트 (실전투자 계좌용)."""

    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        *,
        base_url: str | None = None,
        token_cache_path: Path | str = DEFAULT_TOKEN_CACHE_PATH,
        rate_limit_per_sec: float = 5.0,
        timeout_sec: float = 15.0,
        max_retries: int = 4,
        session: requests.Session | None = None,
    ) -> None:
        self.app_key = (app_key or os.getenv("KIS_APP_KEY", "")).strip()
        self.app_secret = (app_secret or os.getenv("KIS_APP_SECRET", "")).strip()
        self.base_url = (base_url or os.getenv("KIS_BASE_URL", REAL_BASE_URL)).rstrip("/")

        if not self.app_key or not self.app_secret:
            raise ValueError(
                "KIS_APP_KEY와 KIS_APP_SECRET이 필요합니다. "
                ".env 파일을 생성하거나 환경변수로 설정해 주세요."
            )
        if "openapivts" in self.base_url:
            raise ValueError(
                "모의투자 도메인(openapivts)은 해외지수/해외주식 차트 API를 지원하지 않습니다. "
                f"실전투자 도메인({REAL_BASE_URL})과 실전 앱키를 사용해 주세요."
            )

        self.token_cache_path = Path(token_cache_path)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.rate_limiter = SlidingWindowRateLimiter(rate_limit_per_sec)

        self._token_lock = threading.Lock()
        self._access_token: str | None = None
        self._token_expires_at: datetime | None = None
        self._app_key_hash = hashlib.sha256(self.app_key.encode("utf-8")).hexdigest()[:16]

    # -------------------------------------------------------------------------
    # OAuth 토큰 관리 (로컬 캐시 재사용으로 EGW00133 1분 제한 방지)
    # -------------------------------------------------------------------------
    def _load_cached_token(self) -> bool:
        if not self.token_cache_path.exists():
            return False
        try:
            payload = json.loads(self.token_cache_path.read_text(encoding="utf-8"))
            if payload.get("app_key_hash") != self._app_key_hash:
                return False
            token = payload.get("access_token")
            expires_at_str = payload.get("expires_at")
            if not token or not expires_at_str:
                return False
            expires_at = datetime.fromisoformat(expires_at_str)
            if expires_at <= datetime.now() + timedelta(minutes=10):
                return False
            self._access_token = token
            self._token_expires_at = expires_at
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("토큰 캐시 로드 실패(재발급 진행): %s", exc)
            return False

    def _save_cached_token(self, token: str, expires_at: datetime) -> None:
        try:
            self.token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "app_key_hash": self._app_key_hash,
                "access_token": token,
                "expires_at": expires_at.isoformat(),
                "saved_at": datetime.now().isoformat(),
            }
            self.token_cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning("토큰 캐시 저장 실패(동작에는 영향 없음): %s", exc)

    def get_access_token(self, *, force_refresh: bool = False) -> str:
        with self._token_lock:
            now = datetime.now()
            if (
                not force_refresh
                and self._access_token
                and self._token_expires_at
                and self._token_expires_at > now + timedelta(minutes=10)
            ):
                return self._access_token

            if not force_refresh and self._load_cached_token() and self._access_token:
                logger.info("캐시된 KIS 접근 토큰을 재사용합니다.")
                return self._access_token

            url = f"{self.base_url}{TOKEN_ENDPOINT}"
            body = {
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            }
            logger.info("새 KIS 접근 토큰을 발급합니다...")
            resp = self.session.post(
                url,
                headers={"content-type": "application/json"},
                json=body,
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                raise KISAPIError(
                    f"토큰 발급 실패 (HTTP {resp.status_code}): {resp.text}",
                    status_code=resp.status_code,
                )

            data = resp.json()
            token = data.get("access_token")
            if not token:
                raise KISAPIError(f"토큰 응답에 access_token이 없습니다: {data}")

            expired_str = data.get("access_token_token_expired", "")
            expires_at: datetime | None = None
            if expired_str:
                try:
                    expires_at = datetime.strptime(expired_str.strip(), "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    expires_at = None
            if expires_at is None:
                expires_in = int(data.get("expires_in", 86400))
                expires_at = now + timedelta(seconds=expires_in)

            self._access_token = token
            self._token_expires_at = expires_at
            self._save_cached_token(token, expires_at)
            logger.info("KIS 접근 토큰 발급 완료 (만료: %s)", expires_at.isoformat(sep=" "))
            return token

    # -------------------------------------------------------------------------
    # 공통 GET 요청 (레이트 리밋 + 지수 백오프 재시도 + 토큰 자동 갱신)
    # -------------------------------------------------------------------------
    def _request_get(
        self,
        endpoint: str,
        tr_id: str,
        params: dict[str, str],
        *,
        tr_cont: str = "",
    ) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        token_refreshed = False

        for attempt in range(1, self.max_retries + 1):
            self.rate_limiter.acquire()
            token = self.get_access_token()
            headers = {
                "content-type": "application/json; charset=utf-8",
                "authorization": f"Bearer {token}",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
                "tr_id": tr_id,
                "custtype": "P",
            }
            if tr_cont:
                headers["tr_cont"] = tr_cont

            try:
                resp = self.session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=self.timeout_sec,
                )
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise KISAPIError(f"네트워크 오류 ({endpoint}): {exc}") from exc
                wait = min(2.0 ** attempt, 15.0)
                logger.warning("네트워크 오류 재시도 (%d/%d, %.1fs 대기): %s", attempt, self.max_retries, wait, exc)
                time.sleep(wait)
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    raise KISAPIError(
                        f"HTTP {resp.status_code} 오류 ({endpoint}): {resp.text}",
                        status_code=resp.status_code,
                    )
                err_code = ""
                try:
                    err_code = str(resp.json().get("msg_cd", ""))
                except ValueError:
                    pass
                wait = (
                    0.6 * attempt
                    if err_code in RATE_LIMIT_ERROR_CODES
                    else min(1.5 * (2 ** (attempt - 1)), 20.0)
                )
                logger.warning(
                    "HTTP %d 응답%s, 재시도 (%d/%d, %.1fs 대기)",
                    resp.status_code,
                    f" ({err_code})" if err_code else "",
                    attempt,
                    self.max_retries,
                    wait,
                )
                time.sleep(wait)
                continue

            try:
                data = resp.json()
            except ValueError as exc:
                raise KISAPIError(
                    f"JSON 파싱 실패 (HTTP {resp.status_code}): {resp.text[:300]}",
                    status_code=resp.status_code,
                ) from exc

            rt_cd = str(data.get("rt_cd", ""))
            msg_cd = str(data.get("msg_cd", ""))
            msg1 = str(data.get("msg1", ""))

            if resp.status_code == 200 and rt_cd == "0":
                return data

            if (resp.status_code == 401 or msg_cd in TOKEN_ERROR_CODES) and not token_refreshed:
                logger.warning("토큰 만료/오류(%s) 감지 -> 토큰 재발급 후 재시도합니다.", msg_cd)
                self.get_access_token(force_refresh=True)
                token_refreshed = True
                continue

            if msg_cd in RATE_LIMIT_ERROR_CODES and attempt < self.max_retries:
                wait = min(1.0 * attempt, 10.0)
                logger.warning("초당 호출 한도 초과(%s), %.1fs 대기 후 재시도...", msg_cd, wait)
                time.sleep(wait)
                continue

            raise KISAPIError(
                f"KIS API 오류 [{tr_id}] rt_cd={rt_cd}, msg_cd={msg_cd}, msg1={msg1}",
                msg_cd=msg_cd,
                status_code=resp.status_code,
            )

        raise KISAPIError(f"최대 재시도 횟수({self.max_retries}) 초과: {endpoint}")

    # -------------------------------------------------------------------------
    # 1) 해외지수 / 해외지수선물 일봉조회 (FHKST03030100): NDX, COMP, ENXH 등
    # -------------------------------------------------------------------------
    def fetch_overseas_index_daily_chart(
        self,
        symbol: str,
        *,
        market_div_code: str = "N",
        start_date: str | None = None,
        end_date: str | None = None,
        period_div_code: str = "D",
        max_pages: int = 500,
        asset_type: str = "index",
    ) -> FetchResult:
        """해외지수/해외지수선물 기간별 일봉(FHKST03030100)을 날짜 슬라이딩 연속조회로 수집합니다.

        지원 심볼 예시 (frgn_code.mst 기준, market_div_code="N"):
          - NDX:  NASDAQ 100 지수 (1985-10-01~)
          - COMP: NASDAQ 종합지수 (2000-01-03~)
          - ENXH: CME E-Mini Nasdaq 100 지수선물 연속 일봉 (2008년~)
        """
        start_dt = parse_boundary_datetime(start_date, is_end=False)
        end_dt = parse_boundary_datetime(end_date, is_end=True)
        if start_dt and end_dt and start_dt > end_dt:
            raise ValueError(f"start_date({start_date})가 end_date({end_date})보다 늦습니다.")

        start_d = start_dt.date() if start_dt else date(1970, 1, 1)
        cur_end_d = end_dt.date() if end_dt else date.today()
        end_d_limit = end_dt.date() if end_dt else None

        all_records: list[dict[str, Any]] = []
        seen_dates: set[date] = set()
        pages_fetched = 0
        reached_server_limit = False
        last_meta: dict[str, Any] = {}
        global_earliest_d: date | None = None
        global_latest_d: date | None = None

        while pages_fetched < max_pages and cur_end_d >= start_d:
            params = {
                "FID_COND_MRKT_DIV_CODE": market_div_code,
                "FID_INPUT_ISCD": symbol,
                "FID_INPUT_DATE_1": start_d.strftime("%Y%m%d"),
                "FID_INPUT_DATE_2": cur_end_d.strftime("%Y%m%d"),
                "FID_PERIOD_DIV_CODE": period_div_code,
            }
            data = self._request_get(
                OVERSEAS_INDEX_DAILY_ENDPOINT,
                TR_ID_OVERSEAS_INDEX_DAILY,
                params,
            )
            pages_fetched += 1

            output1 = data.get("output1") or {}
            if isinstance(output1, dict):
                last_meta = output1
            output2 = data.get("output2") or []
            if isinstance(output2, dict):
                output2 = [output2]

            page_earliest_d: date | None = None
            new_rows = 0

            for row in output2:
                if not isinstance(row, dict):
                    continue
                date_str = _first_non_empty(row, ("stck_bsop_date",))
                bar_d = _parse_yyyymmdd(date_str)
                if bar_d is None:
                    continue

                if page_earliest_d is None or bar_d < page_earliest_d:
                    page_earliest_d = bar_d
                if global_earliest_d is None or bar_d < global_earliest_d:
                    global_earliest_d = bar_d
                if global_latest_d is None or bar_d > global_latest_d:
                    global_latest_d = bar_d

                if bar_d in seen_dates:
                    continue
                seen_dates.add(bar_d)
                new_rows += 1

                all_records.append(
                    {
                        "symbol": symbol,
                        "date": bar_d.isoformat(),
                        "open": _to_float(_first_non_empty(row, ("ovrs_nmix_oprc",))),
                        "high": _to_float(_first_non_empty(row, ("ovrs_nmix_hgpr",))),
                        "low": _to_float(_first_non_empty(row, ("ovrs_nmix_lwpr",))),
                        "close": _to_float(_first_non_empty(row, ("ovrs_nmix_prpr",))),
                        "volume": _to_float(_first_non_empty(row, ("acml_vol",))),
                        "mod_yn": _first_non_empty(row, ("mod_yn",)),
                    }
                )

            if page_earliest_d is None or new_rows == 0:
                reached_server_limit = True
                break

            if page_earliest_d <= start_d:
                break

            next_end_d = page_earliest_d - timedelta(days=1)
            if next_end_d >= cur_end_d:
                reached_server_limit = True
                break
            cur_end_d = next_end_d

        df = pd.DataFrame(all_records)
        raw_rows = len(df)
        if not df.empty:
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            if start_dt is not None:
                df = df[df["date"] >= start_dt.date().isoformat()]
            if end_d_limit is not None:
                df = df[df["date"] <= end_d_limit.isoformat()]
            df = df.reset_index(drop=True)

        truncated_before_start = bool(
            start_dt is not None
            and reached_server_limit
            and (global_earliest_d is None or global_earliest_d > start_dt.date() + timedelta(days=7))
        )

        return FetchResult(
            symbol=symbol,
            asset_type=asset_type,
            df=df,
            pages_fetched=pages_fetched,
            raw_rows=raw_rows,
            filtered_rows=len(df),
            earliest_local_dt=global_earliest_d.isoformat() if global_earliest_d else None,
            latest_local_dt=global_latest_d.isoformat() if global_latest_d else None,
            reached_server_limit=reached_server_limit,
            truncated_before_start=truncated_before_start,
            meta=last_meta,
        )

    # -------------------------------------------------------------------------
    # 2) 해외주식 / ETF 수정주가 일봉조회 (HHDFS76240000): QQQ, ONEQ, 개별종목
    # -------------------------------------------------------------------------
    def fetch_overseas_stock_daily_chart(
        self,
        symbol: str,
        *,
        exchange_code: str = "NAS",
        start_date: str | None = None,
        end_date: str | None = None,
        adjusted: bool = True,
        max_pages: int = 500,
        asset_type: str = "stock",
    ) -> FetchResult:
        """해외주식/ETF 기간별 일봉(HHDFS76240000)을 BYMD 슬라이딩 연속조회로 수집합니다.

        - adjusted=True 시 MODP="1"(수정주가 반영)으로 조회합니다.
        - 1회 호출당 최대 100거래일을 반환하며, start_date 이전까지 자동 연속조회합니다.
        """
        start_dt = parse_boundary_datetime(start_date, is_end=False)
        end_dt = parse_boundary_datetime(end_date, is_end=True)
        if start_dt and end_dt and start_dt > end_dt:
            raise ValueError(f"start_date({start_date})가 end_date({end_date})보다 늦습니다.")

        start_d = start_dt.date() if start_dt else None
        cur_bymd_d = end_dt.date() if end_dt else date.today()
        end_d_limit = end_dt.date() if end_dt else None
        modp = "1" if adjusted else "0"

        all_records: list[dict[str, Any]] = []
        seen_dates: set[date] = set()
        pages_fetched = 0
        reached_server_limit = False
        last_meta: dict[str, Any] = {}
        global_earliest_d: date | None = None
        global_latest_d: date | None = None

        while pages_fetched < max_pages:
            if start_d is not None and cur_bymd_d < start_d:
                break

            params = {
                "AUTH": "",
                "EXCD": exchange_code,
                "SYMB": symbol,
                "GUBN": "0",  # 0: 일봉, 1: 주봉, 2: 월봉
                "BYMD": cur_bymd_d.strftime("%Y%m%d"),
                "MODP": modp,
            }
            data = self._request_get(
                OVERSEAS_STOCK_DAILY_ENDPOINT,
                TR_ID_OVERSEAS_STOCK_DAILY,
                params,
            )
            pages_fetched += 1

            output1 = data.get("output1") or {}
            if isinstance(output1, dict):
                last_meta = output1
            output2 = data.get("output2") or []
            if isinstance(output2, dict):
                output2 = [output2]

            page_earliest_d: date | None = None
            new_rows = 0

            for row in output2:
                if not isinstance(row, dict):
                    continue
                date_str = _first_non_empty(row, ("xymd",))
                bar_d = _parse_yyyymmdd(date_str)
                if bar_d is None:
                    continue

                if page_earliest_d is None or bar_d < page_earliest_d:
                    page_earliest_d = bar_d
                if global_earliest_d is None or bar_d < global_earliest_d:
                    global_earliest_d = bar_d
                if global_latest_d is None or bar_d > global_latest_d:
                    global_latest_d = bar_d

                if bar_d in seen_dates:
                    continue
                seen_dates.add(bar_d)
                new_rows += 1

                all_records.append(
                    {
                        "symbol": symbol,
                        "exchange": exchange_code,
                        "date": bar_d.isoformat(),
                        "open": _to_float(_first_non_empty(row, ("open",))),
                        "high": _to_float(_first_non_empty(row, ("high",))),
                        "low": _to_float(_first_non_empty(row, ("low",))),
                        "close": _to_float(_first_non_empty(row, ("clos", "last"))),
                        "volume": _to_float(_first_non_empty(row, ("tvol",))),
                        "amount": _to_float(_first_non_empty(row, ("tamt",))),
                        "diff": _to_float(_first_non_empty(row, ("diff",))),
                        "rate": _to_float(_first_non_empty(row, ("rate",))),
                        "adjusted": adjusted,
                    }
                )

            if page_earliest_d is None or new_rows == 0:
                reached_server_limit = True
                break

            if start_d is not None and page_earliest_d <= start_d:
                break

            next_bymd_d = page_earliest_d - timedelta(days=1)
            if next_bymd_d >= cur_bymd_d:
                reached_server_limit = True
                break
            cur_bymd_d = next_bymd_d

        df = pd.DataFrame(all_records)
        raw_rows = len(df)
        if not df.empty:
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            if start_d is not None:
                df = df[df["date"] >= start_d.isoformat()]
            if end_d_limit is not None:
                df = df[df["date"] <= end_d_limit.isoformat()]
            df = df.reset_index(drop=True)

        truncated_before_start = bool(
            start_d is not None
            and reached_server_limit
            and (global_earliest_d is None or global_earliest_d > start_d + timedelta(days=7))
        )

        return FetchResult(
            symbol=symbol,
            asset_type=asset_type,
            df=df,
            pages_fetched=pages_fetched,
            raw_rows=raw_rows,
            filtered_rows=len(df),
            earliest_local_dt=global_earliest_d.isoformat() if global_earliest_d else None,
            latest_local_dt=global_latest_d.isoformat() if global_latest_d else None,
            reached_server_limit=reached_server_limit,
            truncated_before_start=truncated_before_start,
            meta=last_meta,
        )

    # -------------------------------------------------------------------------
    # 3) 해외지수분봉조회 (FHKST03030200): NDX, COMP 등 (최근 102건 단건)
    # -------------------------------------------------------------------------
    def fetch_overseas_index_minute_chart(
        self,
        index_code: str,
        *,
        market_div_code: str = "N",
        hour_cls_code: str = "0",
        include_past: bool = True,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> FetchResult:
        """해외지수분봉조회 API(FHKST03030200)를 호출합니다.

        주의: 1회 호출 시 최대 102건(최근 약 1시간 42분)만 반환하며 연속조회가 불가합니다.
        """
        start_dt = parse_boundary_datetime(start_date, is_end=False)
        end_dt = parse_boundary_datetime(end_date, is_end=True)
        if start_dt and end_dt and start_dt > end_dt:
            raise ValueError(f"start_date({start_date})가 end_date({end_date})보다 늦습니다.")

        params = {
            "FID_COND_MRKT_DIV_CODE": market_div_code,
            "FID_INPUT_ISCD": index_code,
            "FID_HOUR_CLS_CODE": hour_cls_code,
            "FID_PW_DATA_INCU_YN": "Y" if include_past else "N",
        }
        data = self._request_get(
            OVERSEAS_INDEX_MINUTE_ENDPOINT,
            TR_ID_OVERSEAS_INDEX_MINUTE,
            params,
        )

        output1 = data.get("output1") or {}
        output2 = data.get("output2") or []
        if isinstance(output2, dict):
            output2 = [output2]

        records: list[dict[str, Any]] = []
        for row in output2:
            if not isinstance(row, dict):
                continue
            date_str = _first_non_empty(row, ("stck_bsop_date", "xymd", "tymd"))
            time_str = _first_non_empty(row, ("stck_cntg_hour", "xhms", "khms"))
            dt = _parse_yyyymmdd_hhmmss(date_str, time_str)
            if dt is None:
                continue

            records.append(
                {
                    "symbol": index_code,
                    "local_datetime": dt,
                    "local_date": date_str,
                    "local_time": time_str,
                    "open": _to_float(_first_non_empty(row, ("optn_oprc", "ovrs_nmix_oprc", "open"))),
                    "high": _to_float(_first_non_empty(row, ("optn_hgpr", "ovrs_nmix_hgpr", "high"))),
                    "low": _to_float(_first_non_empty(row, ("optn_lwpr", "ovrs_nmix_lwpr", "low"))),
                    "close": _to_float(_first_non_empty(row, ("optn_prpr", "ovrs_nmix_prpr", "last"))),
                    "volume": _to_float(_first_non_empty(row, ("cntg_vol", "evol", "acml_vol"))),
                }
            )

        df = pd.DataFrame(records)
        raw_rows = len(df)
        earliest_dt: datetime | None = None
        latest_dt: datetime | None = None

        if not df.empty:
            df = (
                df.drop_duplicates(subset=["local_datetime"])
                .sort_values("local_datetime")
                .reset_index(drop=True)
            )
            earliest_dt = df["local_datetime"].iloc[0].to_pydatetime()
            latest_dt = df["local_datetime"].iloc[-1].to_pydatetime()

            if start_dt is not None:
                df = df[df["local_datetime"] >= start_dt]
            if end_dt is not None:
                df = df[df["local_datetime"] <= end_dt]
            df = df.reset_index(drop=True)

        truncated_before_start = bool(
            start_dt is not None and (earliest_dt is None or earliest_dt > start_dt)
        )

        return FetchResult(
            symbol=index_code,
            asset_type="index",
            df=df,
            pages_fetched=1,
            raw_rows=raw_rows,
            filtered_rows=len(df),
            earliest_local_dt=earliest_dt.isoformat(sep=" ") if earliest_dt else None,
            latest_local_dt=latest_dt.isoformat(sep=" ") if latest_dt else None,
            reached_server_limit=True,
            truncated_before_start=truncated_before_start,
            meta=output1 if isinstance(output1, dict) else {},
        )

    # -------------------------------------------------------------------------
    # 4) 해외주식분봉조회 (HHDFS76950200) + KEYB 연속조회 (최근 약 1개월)
    # -------------------------------------------------------------------------
    def fetch_overseas_stock_minute_chart(
        self,
        symbol: str,
        *,
        exchange_code: str = "NAS",
        interval_minutes: int = 1,
        start_date: str | None = None,
        end_date: str | None = None,
        include_prev_day: bool = True,
        records_per_call: int = 120,
        max_pages: int = 500,
        asset_type: str = "stock",
    ) -> FetchResult:
        """해외주식분봉조회 API(HHDFS76950200)를 KEYB 연속조회로 수집합니다."""
        start_dt = parse_boundary_datetime(start_date, is_end=False)
        end_dt = parse_boundary_datetime(end_date, is_end=True)
        if start_dt and end_dt and start_dt > end_dt:
            raise ValueError(f"start_date({start_date})가 end_date({end_date})보다 늦습니다.")

        nrec = str(min(max(1, int(records_per_call)), 120))
        nmin = str(max(1, int(interval_minutes)))
        pinc = "1" if include_prev_day else "0"

        all_records: list[dict[str, Any]] = []
        seen_timestamps: set[datetime] = set()
        pages_fetched = 0
        reached_server_limit = False
        last_meta: dict[str, Any] = {}

        next_flag = ""
        keyb = ""
        if end_dt is not None and end_dt < datetime.now():
            next_flag = "1"
            keyb = end_dt.strftime("%Y%m%d%H%M%S")

        prev_keyb: str | None = None
        global_earliest_dt: datetime | None = None
        global_latest_dt: datetime | None = None

        while pages_fetched < max_pages:
            params = {
                "AUTH": "",
                "EXCD": exchange_code,
                "SYMB": symbol,
                "NMIN": nmin,
                "PINC": pinc,
                "NEXT": next_flag,
                "NREC": nrec,
                "FILL": "",
                "KEYB": keyb,
            }
            data = self._request_get(
                OVERSEAS_STOCK_MINUTE_ENDPOINT,
                TR_ID_OVERSEAS_STOCK_MINUTE,
                params,
            )
            pages_fetched += 1

            output1 = data.get("output1") or {}
            if isinstance(output1, dict):
                last_meta = output1
            output2 = data.get("output2") or []
            if isinstance(output2, dict):
                output2 = [output2]

            if not output2:
                reached_server_limit = True
                break

            page_earliest_dt: datetime | None = None
            new_rows_in_page = 0

            for row in output2:
                if not isinstance(row, dict):
                    continue
                local_date = _first_non_empty(row, ("xymd", "tymd"))
                local_time = _first_non_empty(row, ("xhms",))
                local_dt = _parse_yyyymmdd_hhmmss(local_date, local_time)
                if local_dt is None:
                    continue

                if page_earliest_dt is None or local_dt < page_earliest_dt:
                    page_earliest_dt = local_dt
                if global_earliest_dt is None or local_dt < global_earliest_dt:
                    global_earliest_dt = local_dt
                if global_latest_dt is None or local_dt > global_latest_dt:
                    global_latest_dt = local_dt

                if local_dt in seen_timestamps:
                    continue
                seen_timestamps.add(local_dt)
                new_rows_in_page += 1

                korea_date = _first_non_empty(row, ("kymd",))
                korea_time = _first_non_empty(row, ("khms",))
                korea_dt = _parse_yyyymmdd_hhmmss(korea_date, korea_time)

                all_records.append(
                    {
                        "symbol": symbol,
                        "exchange": exchange_code,
                        "local_datetime": local_dt,
                        "local_date": local_date,
                        "local_time": local_time,
                        "korea_datetime": korea_dt,
                        "open": _to_float(_first_non_empty(row, ("open",))),
                        "high": _to_float(_first_non_empty(row, ("high",))),
                        "low": _to_float(_first_non_empty(row, ("low",))),
                        "close": _to_float(_first_non_empty(row, ("last",))),
                        "volume": _to_float(_first_non_empty(row, ("evol",))),
                        "amount": _to_float(_first_non_empty(row, ("eamt",))),
                    }
                )

            if start_dt is not None and page_earliest_dt is not None and page_earliest_dt <= start_dt:
                break

            has_next = str(last_meta.get("next", "")).strip() == "1"
            if not has_next or new_rows_in_page == 0 or page_earliest_dt is None:
                reached_server_limit = True
                break

            next_dt = page_earliest_dt - timedelta(minutes=interval_minutes)
            next_keyb = next_dt.strftime("%Y%m%d%H%M%S")
            if next_keyb == prev_keyb or next_keyb == keyb:
                reached_server_limit = True
                break

            prev_keyb = keyb
            keyb = next_keyb
            next_flag = "1"

        df = pd.DataFrame(all_records)
        raw_rows = len(df)
        if not df.empty:
            df = (
                df.drop_duplicates(subset=["local_datetime"])
                .sort_values("local_datetime")
                .reset_index(drop=True)
            )
            if start_dt is not None:
                df = df[df["local_datetime"] >= start_dt]
            if end_dt is not None:
                df = df[df["local_datetime"] <= end_dt]
            df = df.reset_index(drop=True)

        truncated_before_start = bool(
            start_dt is not None
            and reached_server_limit
            and (global_earliest_dt is None or global_earliest_dt > start_dt)
        )

        return FetchResult(
            symbol=symbol,
            asset_type=asset_type,
            df=df,
            pages_fetched=pages_fetched,
            raw_rows=raw_rows,
            filtered_rows=len(df),
            earliest_local_dt=global_earliest_dt.isoformat(sep=" ") if global_earliest_dt else None,
            latest_local_dt=global_latest_dt.isoformat(sep=" ") if global_latest_dt else None,
            reached_server_limit=reached_server_limit,
            truncated_before_start=truncated_before_start,
            meta=last_meta,
        )
