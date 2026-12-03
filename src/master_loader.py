"""나스닥/미국 거래소 종목 마스터 및 나스닥 100 현재/역사적(과거 편출 포함) 구성종목 로더."""

from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_SECURITY_TYPES,
    NASDAQ100_API_URL,
    NASDAQ100_HISTORY_YAML_URL_TEMPLATE,
    NASDAQ_MASTER_URL,
    US_EXCHANGE_MASTER_URLS,
)

logger = logging.getLogger(__name__)

# KIS 공식 해외종목코드 마스터 파일(nasmst/nysmst/amsmst.cod) 24개 컬럼 구조
MASTER_COLUMNS: list[str] = [
    "ncod",     # 국가코드
    "exid",     # 거래소ID
    "excd",     # 거래소코드 (NAS, NYS, AMS)
    "exnm",     # 거래소명
    "symb",     # 종목심볼 (Ticker)
    "rsym",     # 실시간심볼
    "knam",     # 한글종목명
    "enam",     # 영문종목명
    "stis",     # 증권구분 (1:지수, 2:주식, 3:ETP(ETF/ETN), 4:워런트)
    "curr",     # 통화 (USD)
    "zdiv",     # 소수점자리수
    "ztyp",     # 데이터타입
    "base",     # 기준가
    "bnit",     # 매수호가단위
    "anit",     # 매도호가단위
    "mstm",     # 장시작시간
    "metm",     # 장종료시간
    "isdr",     # DR여부
    "drcd",     # DR국가코드
    "icod",     # 업종분류코드
    "sjong",    # 지수구성종목존재여부
    "ttyp",     # 틱사이즈타입
    "etyp",     # ETP상세유형
    "ttyp_sb",  # 틱사이즈타입상세
]

# 과거 나스닥 100 티커 -> 현재 미국 거래소 상장 티커 (검증된 사명/티커 변경 매핑)
KNOWN_TICKER_RENAMES: dict[str, str] = {
    "HANS": "MNST",  # Hansen Natural -> Monster Beverage
    "FB": "META",    # Facebook -> Meta Platforms
    "PCLN": "BKNG",  # Priceline -> Booking Holdings
    "CTRP": "TCOM",  # Ctrip -> Trip.com
    "SYMC": "GEN",   # Symantec -> NortonLifeLock -> Gen Digital
    "NLOK": "GEN",   # NortonLifeLock -> Gen Digital
    "MYL": "VTRS",   # Mylan -> Viatris
    "WLTW": "WTW",   # Willis Towers Watson -> WTW
    "KFT": "MDLZ",   # Kraft Foods -> Mondelez International
    "RIMM": "BB",    # Research In Motion -> BlackBerry (NYSE)
    "VIP": "VEON",   # VimpelCom -> VEON (NAS)
    "MICC": "TIGO",  # Millicom International Cellular (2011 NAS MICC -> TIGO; 현 NYS MICC는 Magnum Ice Cream Co로 타사)
}

# 과거 회사가 인수/상장폐지된 뒤 완전히 다른 회사가 동일 티커를 재사용 중인 경우 (데이터 오염 방지)
REUSED_TICKERS_BLACKLIST: dict[str, str] = {
    "GOLD": "과거 Randgold Resources 합병/상폐 후 현재 GOLD.COM INC가 티커 재사용",
    "LIFE": "과거 Life Technologies(2014 Thermo Fisher 인수) 후 현재 ETHOS TECHNOLOGIES가 티커 재사용",
}


@dataclass
class HistoricalUniverseResult:
    """과거 편출 종목을 포함한 나스닥 100 역사적 구성종목 분석 결과."""

    membership_df: pd.DataFrame      # 시점별(opt_in ~ opt_out) 전체 멤버십 구간
    collectible_df: pd.DataFrame     # KIS API로 실제 수집 가능한 고유 (kis_symbol, exchange) 목록
    unavailable_df: pd.DataFrame     # 인수합병/상장폐지/티커재사용으로 KIS 미지원 종목 목록
    membership_path: Path
    universe_path: Path
    unavailable_path: Path


def download_exchange_master(
    exchange_code: str = "NAS",
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    *,
    force_refresh: bool = False,
    url: str | None = None,
    timeout_sec: float = 30.0,
) -> Path:
    """KIS 공식 서버에서 미국 거래소 마스터 파일(nasmst/nysmst/amsmst.cod.zip)을 다운로드합니다."""
    ex = exchange_code.upper()
    download_url = url or US_EXCHANGE_MASTER_URLS.get(ex)
    if not download_url:
        raise ValueError(f"지원하지 않는 거래소 코드입니다: {exchange_code}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cod_path = cache_dir / f"{ex.lower()}mst.cod"

    if cod_path.exists() and not force_refresh:
        logger.debug("캐시된 %s 마스터 파일을 사용합니다: %s", ex, cod_path)
        return cod_path

    logger.info("%s 마스터 파일 다운로드 중: %s", ex, download_url)
    resp = requests.get(download_url, timeout=timeout_sec)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        cod_members = [name for name in zf.namelist() if name.lower().endswith(".cod")]
        if not cod_members:
            raise RuntimeError(f"압축 파일 내 .cod 파일을 찾을 수 없습니다: {zf.namelist()}")
        cod_bytes = zf.read(cod_members[0])

    cod_path.write_bytes(cod_bytes)
    logger.info("%s 마스터 파일 저장 완료: %s (%d bytes)", ex, cod_path, len(cod_bytes))
    return cod_path


def download_nasdaq_master(
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    *,
    force_refresh: bool = False,
    url: str = NASDAQ_MASTER_URL,
    timeout_sec: float = 30.0,
) -> Path:
    """KIS 공식 서버에서 nasmst.cod.zip을 다운로드하고 압축을 해제합니다."""
    return download_exchange_master(
        "NAS",
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        url=url,
        timeout_sec=timeout_sec,
    )


def parse_nasdaq_master(
    cod_path: Path,
    *,
    security_types: tuple[str, ...] | None = DEFAULT_SECURITY_TYPES,
) -> pd.DataFrame:
    """KIS 해외종목 마스터(.cod) 탭 구분자 파일을 파싱하여 DataFrame으로 반환합니다."""
    rows: list[list[str]] = []
    with cod_path.open("r", encoding="cp949", errors="replace") as f:
        for line in f:
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            parts = raw.split("\t")
            if len(parts) < len(MASTER_COLUMNS):
                parts.extend([""] * (len(MASTER_COLUMNS) - len(parts)))
            rows.append(parts[: len(MASTER_COLUMNS)])

    df = pd.DataFrame(rows, columns=MASTER_COLUMNS)
    for col in ("excd", "symb", "knam", "enam", "stis", "curr"):
        df[col] = df[col].astype(str).str.strip()

    df = df[df["symb"] != ""].copy()

    if security_types:
        allowed = {str(x).strip() for x in security_types}
        df = df[df["stis"].isin(allowed)].copy()

    df = df.drop_duplicates(subset=["symb"]).reset_index(drop=True)
    return df


def load_nasdaq_symbols(
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    *,
    security_types: tuple[str, ...] | None = DEFAULT_SECURITY_TYPES,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """나스닥 마스터 파일을 다운로드(또는 캐시 로드)하고 필터링된 종목 테이블을 반환합니다."""
    cod_path = download_nasdaq_master(cache_dir=cache_dir, force_refresh=force_refresh)
    df = parse_nasdaq_master(cod_path, security_types=security_types)
    logger.info(
        "나스닥 마스터 종목 로드 완료: %d개 (security_types=%s)",
        len(df),
        security_types if security_types else "ALL",
    )
    return df


def load_us_stock_exchange_map(
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    *,
    force_refresh: bool = False,
) -> dict[str, dict[str, str]]:
    """KIS 미국 3대 거래소(NAS, NYS, AMS)에서 주식(stis='2') 심볼 -> 거래소/종목명 매핑을 구축합니다.

    ETF(stis='3')는 제외하여 상장폐지 주식 티커가 다른 ETF와 충돌(예: SHLD, FB, PCLN)하는
    데이터 오염을 원천 차단합니다.
    """
    sym_map: dict[str, dict[str, str]] = {}
    for ex_code in ("NAS", "NYS", "AMS"):
        cod_path = download_exchange_master(
            ex_code, cache_dir=cache_dir, force_refresh=force_refresh
        )
        df = parse_nasdaq_master(cod_path, security_types=("2",))
        for _, row in df.iterrows():
            sym = row["symb"].upper()
            if sym not in sym_map:
                sym_map[sym] = {
                    "exchange": ex_code,
                    "enam": row["enam"],
                    "knam": row["knam"],
                }
    logger.info("KIS 미국 3대 거래소 주식(stis=2) 마스터 로드 완료: %d개", len(sym_map))
    return sym_map


def load_nasdaq100_constituents(
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    *,
    force_refresh: bool = False,
    url: str = NASDAQ100_API_URL,
    timeout_sec: float = 20.0,
) -> pd.DataFrame:
    """Nasdaq 공식 API에서 현재 나스닥 100 구성종목 목록을 가져와 캐싱/반환합니다."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_csv = cache_dir / "nasdaq100_constituents.csv"

    if cache_csv.exists() and not force_refresh:
        df = pd.read_csv(cache_csv, dtype=str)
        if "symbol" in df.columns and not df.empty:
            df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
            df = df[df["symbol"] != ""].drop_duplicates(subset=["symbol"]).reset_index(drop=True)
            logger.info("캐시된 현재 나스닥 100 구성종목 로드 완료: %d개 (%s)", len(df), cache_csv)
            return df

    logger.info("Nasdaq 공식 API에서 현재 나스닥 100 구성종목 조회 중: %s", url)
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
        "Accept": "application/json, text/plain, */*",
    }
    resp = requests.get(url, headers=headers, timeout=timeout_sec)
    resp.raise_for_status()
    payload = resp.json()

    rows = (payload.get("data") or {}).get("data", {}).get("rows") or []
    if not rows:
        raise RuntimeError("Nasdaq 100 구성종목 응답에 rows 데이터가 비어 있습니다.")

    records: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol", "")).strip().upper()
        if not sym:
            continue
        records.append(
            {
                "symbol": sym,
                "company_name": str(row.get("companyName", "")).strip(),
                "market_cap": str(row.get("marketCap", "")).strip(),
            }
        )

    df = pd.DataFrame(records).drop_duplicates(subset=["symbol"]).sort_values("symbol").reset_index(drop=True)
    df.to_csv(cache_csv, index=False)
    logger.info("현재 나스닥 100 구성종목 저장 및 로드 완료: %d개 -> %s", len(df), cache_csv)
    return df


# -----------------------------------------------------------------------------
# 과거 편출 종목 포함 (Point-in-Time 나스닥 100 역사적 구성종목)
# -----------------------------------------------------------------------------
def _parse_n100_changes_yaml(text: str) -> dict[str, Any]:
    """외부 PyYAML 없이 jmccarrell/n100tickers 연도별 YAML 포맷을 파싱합니다."""
    tickers_jan1: list[str] = []
    changes: dict[str, dict[str, list[str]]] = {}

    section: str | None = None
    cur_date: str | None = None
    cur_op: str | None = None

    date_re = re.compile(r"^['\"]?(\d{4}-\d{2}-\d{2})['\"]?\s*:\s*$")
    item_re = re.compile(r"^-\s*['\"]?([A-Za-z0-9._-]+)['\"]?\s*$")

    for raw_line in text.splitlines():
        # 주석 제거
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or line.strip() == "---":
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0:
            if stripped.startswith("tickers_on_Jan_1"):
                section = "tickers_on_Jan_1"
                cur_date = None
                cur_op = None
            elif stripped.startswith("changes"):
                section = "changes"
                cur_date = None
                cur_op = None
            else:
                section = None
            continue

        if section == "tickers_on_Jan_1":
            m = item_re.match(stripped)
            if m:
                tickers_jan1.append(m.group(1).upper())
            continue

        if section == "changes":
            m_date = date_re.match(stripped)
            if m_date:
                cur_date = m_date.group(1)
                changes.setdefault(cur_date, {"union": [], "difference": []})
                cur_op = None
                continue

            if stripped.startswith("union:"):
                cur_op = "union"
                continue
            if stripped.startswith("difference:"):
                cur_op = "difference"
                continue

            if cur_date and cur_op:
                m_item = item_re.match(stripped)
                if m_item:
                    changes[cur_date][cur_op].append(m_item.group(1).upper())

    return {"tickers_on_Jan_1": tickers_jan1, "changes": changes}


def _fetch_n100_year_yaml(
    year: int,
    cache_dir: Path,
    *,
    force_refresh: bool = False,
    timeout_sec: float = 20.0,
) -> dict[str, Any] | None:
    hist_dir = cache_dir / "n100_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = hist_dir / f"n100-ticker-changes-{year}.yaml"

    if yaml_path.exists() and not force_refresh:
        return _parse_n100_changes_yaml(yaml_path.read_text(encoding="utf-8"))

    url = NASDAQ100_HISTORY_YAML_URL_TEMPLATE.format(year=year)
    resp = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
        timeout=timeout_sec,
    )
    if resp.status_code == 404:
        logger.warning("나스닥 100 변경이력 YAML 미존재 (year=%d): %s", year, url)
        return None
    resp.raise_for_status()
    yaml_path.write_text(resp.text, encoding="utf-8")
    return _parse_n100_changes_yaml(resp.text)


def _normalize_date_str(val: str | None, fallback: date) -> date:
    if not val:
        return fallback
    cleaned = re.sub(r"[^0-9]", "", val.strip())[:8]
    if len(cleaned) == 8:
        return datetime.strptime(cleaned, "%Y%m%d").date()
    return fallback


def load_nasdaq100_historical(
    start_date: str | None = "2011-01-01",
    end_date: str | None = "2026-11-30",
    *,
    cache_dir: Path = DEFAULT_DATA_DIR / "master",
    force_refresh: bool = False,
) -> HistoricalUniverseResult:
    """지정 기간 내 과거 편출 종목을 포함한 나스닥 100 역사적 구성종목 및 멤버십 구간을 구축합니다.

    동작:
      1. jmccarrell/n100tickers 연도별 YAML(start_year ~ end_year)을 로드하여
         각 종목의 정확한 편입일(opt_in) ~ 편출일(opt_out) 구간을 재구성합니다.
      2. 현재 Nasdaq 공식 API 구성종목과 교차 보강합니다.
      3. 사명/티커 변경 매핑(KNOWN_TICKER_RENAMES) 및 티커 재사용 차단(REUSED_TICKERS_BLACKLIST)을
         적용한 뒤, KIS 미국 3대 거래소 주식(stis='2') 마스터와 매칭하여
         각 종목의 정확한 KIS 심볼과 거래소(NAS/NYS)를 자동 결정합니다.
      4. 인수합병/상장폐지로 KIS API에서 조회 불가능한 종목은 unavailable 리포트에 투명하게 기록합니다.
    """
    start_d = _normalize_date_str(start_date, date(2011, 1, 1))
    end_d = _normalize_date_str(end_date, date.today())
    if start_d > end_d:
        raise ValueError(f"start_date({start_date})가 end_date({end_date})보다 늦습니다.")

    start_year = max(2003, start_d.year)
    end_year = min(date.today().year + 1, end_d.year)

    year_docs: dict[int, dict[str, Any]] = {}
    for yr in range(start_year, end_year + 1):
        doc = _fetch_n100_year_yaml(yr, cache_dir, force_refresh=force_refresh)
        if doc is not None:
            year_docs[yr] = doc

    if not year_docs:
        raise RuntimeError(f"기간({start_d} ~ {end_d})에 대한 나스닥 100 변경이력을 불러오지 못했습니다.")

    # 1) 시점별 멤버십 구간 (historical_symbol, opt_in, opt_out) 재구성
    first_yr = min(year_docs.keys())
    active: dict[str, str] = {}  # symbol -> opt_in date string
    intervals: list[dict[str, str]] = []

    # first_yr 1월 1일 시점 구성종목으로 초기화
    jan1_str = f"{first_yr}-01-01"
    for sym in year_docs[first_yr]["tickers_on_Jan_1"]:
        active[sym] = jan1_str

    # 전체 변경 이벤트를 날짜 오름차순으로 정렬하여 적용
    all_events: list[tuple[str, dict[str, list[str]]]] = []
    for yr in sorted(year_docs.keys()):
        for dt_str, chg in year_docs[yr]["changes"].items():
            all_events.append((dt_str, chg))
    all_events.sort(key=lambda x: x[0])

    start_iso = start_d.isoformat()
    end_iso = end_d.isoformat()

    for dt_str, chg in all_events:
        if dt_str > end_iso:
            break

        # 편출(difference) 처리
        for sym in chg.get("difference", []):
            if sym in active:
                opt_in = active.pop(sym)
                if dt_str >= start_iso:
                    intervals.append(
                        {
                            "historical_symbol": sym,
                            "opt_in": max(opt_in, start_iso) if opt_in < start_iso else opt_in,
                            "opt_in_raw": opt_in,
                            "opt_out": dt_str,
                        }
                    )

        # 편입(union) 처리
        for sym in chg.get("union", []):
            if sym not in active:
                active[sym] = dt_str

    # 종료일(end_d)까지 유지 중인 종목 마감
    for sym, opt_in in sorted(active.items()):
        intervals.append(
            {
                "historical_symbol": sym,
                "opt_in": max(opt_in, start_iso) if opt_in < start_iso else opt_in,
                "opt_in_raw": opt_in,
                "opt_out": "",
            }
        )

    # 현재 공식 Nasdaq API 구성종목도 로드(YAML 미반영 최신 편입분 보강 및 현재 편입 여부 태깅)
    try:
        current_df = load_nasdaq100_constituents(cache_dir=cache_dir, force_refresh=force_refresh)
        current_set = set(current_df["symbol"].tolist())
    except Exception as exc:  # noqa: BLE001
        logger.warning("현재 Nasdaq 100 공식 API 조회 실패(역사적 YAML 기준으로만 진행): %s", exc)
        current_set = set(active.keys())

    known_hist_syms = {row["historical_symbol"] for row in intervals}
    for sym in sorted(current_set - known_hist_syms):
        intervals.append(
            {
                "historical_symbol": sym,
                "opt_in": end_iso,
                "opt_in_raw": end_iso,
                "opt_out": "",
            }
        )

    # 2) KIS 미국 3대 거래소 주식(stis='2') 마스터와 매칭
    us_map = load_us_stock_exchange_map(cache_dir=cache_dir, force_refresh=force_refresh)

    membership_rows: list[dict[str, Any]] = []
    for row in intervals:
        h_sym = row["historical_symbol"]
        in_current = h_sym in current_set

        if h_sym in REUSED_TICKERS_BLACKLIST:
            kis_sym = ""
            exchange = ""
            enam = ""
            status = "delisted_reused_ticker"
            note = REUSED_TICKERS_BLACKLIST[h_sym]
        else:
            mapped_sym = KNOWN_TICKER_RENAMES.get(h_sym, h_sym)
            info = us_map.get(mapped_sym)
            if info:
                kis_sym = mapped_sym
                exchange = info["exchange"]
                enam = info["enam"]
                if in_current or (kis_sym in current_set):
                    status = "active"
                else:
                    status = "removed_collectible"
                note = f"renamed:{h_sym}->{kis_sym}" if mapped_sym != h_sym else ""
            else:
                kis_sym = ""
                exchange = ""
                enam = ""
                status = "delisted_unavailable"
                note = "인수합병/비공개화/상장폐지로 KIS 마스터 미존재"

        membership_rows.append(
            {
                "historical_symbol": h_sym,
                "kis_symbol": kis_sym,
                "exchange": exchange,
                "company_name": enam,
                "opt_in": row["opt_in"],
                "opt_out": row["opt_out"],
                "in_current_ndx100": in_current or (kis_sym in current_set),
                "status": status,
                "note": note,
            }
        )

    membership_df = (
        pd.DataFrame(membership_rows)
        .sort_values(["historical_symbol", "opt_in"])
        .reset_index(drop=True)
    )

    # 3) KIS 실제 수집 가능한 고유 (kis_symbol, exchange) 유니버스 정리
    collectible_src = membership_df[membership_df["kis_symbol"] != ""].copy()
    grouped_rows: list[dict[str, Any]] = []
    for kis_sym, grp in collectible_src.groupby("kis_symbol", sort=True):
        hist_syms = sorted(set(grp["historical_symbol"].tolist()))
        grouped_rows.append(
            {
                "symbol": kis_sym,
                "exchange": grp["exchange"].iloc[0],
                "company_name": grp["company_name"].iloc[0],
                "historical_symbols": ",".join(hist_syms),
                "in_current_ndx100": bool(grp["in_current_ndx100"].any()),
                "first_opt_in": grp["opt_in"].min(),
                "last_opt_out": "" if (grp["opt_out"] == "").any() else grp["opt_out"].max(),
            }
        )
    collectible_df = pd.DataFrame(grouped_rows).sort_values("symbol").reset_index(drop=True)

    # 4) KIS 미지원(상장폐지/인수합병/티커재사용) 리포트
    unavailable_df = (
        membership_df[membership_df["kis_symbol"] == ""][
            ["historical_symbol", "opt_in", "opt_out", "status", "note"]
        ]
        .drop_duplicates()
        .sort_values(["historical_symbol", "opt_in"])
        .reset_index(drop=True)
    )

    tag = f"{start_d.strftime('%Y%m%d')}_to_{end_d.strftime('%Y%m%d')}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    membership_path = cache_dir / f"nasdaq100_membership_{tag}.csv"
    universe_path = cache_dir / f"nasdaq100_historical_universe_{tag}.csv"
    unavailable_path = cache_dir / f"nasdaq100_historical_unavailable_{tag}.csv"

    membership_df.to_csv(membership_path, index=False)
    collectible_df.to_csv(universe_path, index=False)
    unavailable_df.to_csv(unavailable_path, index=False)

    logger.info(
        "나스닥 100 역사적 구성종목 구축 완료 (%s ~ %s): "
        "고유 역사 티커=%d개 -> KIS 수집 가능=%d개 (NAS=%d, NYS=%d), 상장폐지/미지원=%d개",
        start_iso,
        end_iso,
        membership_df["historical_symbol"].nunique(),
        len(collectible_df),
        int((collectible_df["exchange"] == "NAS").sum()),
        int((collectible_df["exchange"] == "NYS").sum()),
        unavailable_df["historical_symbol"].nunique(),
    )

    return HistoricalUniverseResult(
        membership_df=membership_df,
        collectible_df=collectible_df,
        unavailable_df=unavailable_df,
        membership_path=membership_path,
        universe_path=universe_path,
        unavailable_path=unavailable_path,
    )


def load_tickers_from_file(path: Path | str) -> list[str]:
    """사용자 지정 티커 파일(.txt 또는 .csv)에서 심볼 목록을 읽습니다."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"티커 파일을 찾을 수 없습니다: {file_path}")

    tickers: list[str] = []
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path, dtype=str)
        lower_map = {c.lower().strip(): c for c in df.columns}
        col = (
            lower_map.get("symbol")
            or lower_map.get("ticker")
            or lower_map.get("symb")
            or df.columns[0]
        )
        for val in df[col].dropna().tolist():
            sym = str(val).strip().upper()
            if sym and not sym.startswith("#"):
                tickers.append(sym)
    else:
        for line in file_path.read_text(encoding="utf-8").splitlines():
            clean = line.split("#", 1)[0].strip()
            if not clean:
                continue
            for token in clean.replace(",", " ").split():
                sym = token.strip().upper()
                if sym:
                    tickers.append(sym)

    return list(dict.fromkeys(tickers))
