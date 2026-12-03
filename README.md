# KIS Open API 나스닥 선물 · 지수 · ETF · 나스닥 100 구성종목 데이터 수집기

한국투자증권(KIS) Open API를 사용하여 **2011-01-01 ~ 2026-11-30** 기간의 나스닥 관련 6종 수정주가 일봉 데이터(및 최근 1개월 이내 분봉 데이터)를 자동 수집하는 파이썬 프로젝트입니다.

---

## 1. 수집 대상 및 KIS API 매핑 (일봉 기준 — 실측 완료)

| 카테고리 (`--target`) | 수집 대상 | 심볼 | 사용 KIS API (TR ID) | 수정주가 | 실측 보관 시작일 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `futures` | **나스닥 100 선물** (CME E-Mini 연속) | `ENXH` | `FHKST03030100` (`MRKT=N`) | - | **2008년~** |
| `indices` | **나스닥 100 지수** | `NDX` | `FHKST03030100` (`MRKT=N`) | - | **1985-10-01~** |
| `indices` | **나스닥 종합지수** | `COMP` | `FHKST03030100` (`MRKT=N`) | - | **2000-01-03~** |
| `etfs` | **나스닥 100 ETF** | `QQQ` | `HHDFS76240000` (`EXCD=NAS`) | `MODP=1` | **2007-08-20~** |
| `etfs` | **나스닥 종합지수 ETF** | `ONEQ` | `HHDFS76240000` (`EXCD=NAS`) | `MODP=1` | **2007-08-20~** |
| `nasdaq100` | **나스닥 100 구성종목 (과거 편출 포함 기본)** | `n100tickers` 이력 + Nasdaq API + KIS 3대 거래소 마스터 자동 매핑 | `HHDFS76240000` (`NAS`/`NYS` 자동 분기) | `MODP=1` | **2007-08-20~** (신규 상장 종목은 상장일부터) |

> **과거 편출 종목 포함 및 KIS API 한계 안내**
> - **기본 동작 (`include_removed=True`)**: `jmccarrell/n100tickers` 연도별 변경 이력(`2011~2026`)을 자동 로드해 `start_date ~ end_date` 사이에 단 하루라도 나스닥 100에 속했던 모든 종목과 **시점별 편입/편출 구간 테이블(`data/master/nasdaq100_membership_*.csv`)**을 함께 생성합니다.
> - **다중 거래소 및 티커 변경 자동 매핑**: 편출 후 NYSE로 이전한 종목(`ORCL`, `DELL`, `AZN`, `KHC`, `GRMN`, `EXPD`, `INFY`, `NCLH`, `PRGO`, `TEVA`, `QGEN` 등)은 `EXCD="NYS"`로 자동 조회하며, 사명/티커 변경 종목(`FB→META`, `PCLN→BKNG`, `HANS→MNST`, `SYMC/NLOK→GEN`, `MYL→VTRS`, `WLTW→WTW`, `KFT→MDLZ`, `CTRP→TCOM`, `RIMM→BB`, `VIP→VEON`, `MICC→TIGO`)도 자동 매핑합니다. 또한 상폐 후 타사/ETF로 재사용된 티커(`GOLD`, `LIFE`, `SHLD` 등)는 데이터 오염 방지를 위해 자동 차단합니다.
> - **인수합병·상장폐지 종목 한계**: `ATVI`, `SPLK`, `XLNX`, `SGEN`, `CERN`, `CTXS`, `CELG`, `WBA` 등 완전 상장폐지된 종목은 KIS API 서버에서 제공하지 않아 수집이 불가하며, `data/master/nasdaq100_historical_unavailable_*.csv`에 편입/편출 기간과 사유가 자동 기록됩니다.
> - 현재 편입 종목(101개)만 수집하고 싶다면 `--current-only` 옵션을 사용하세요.
> - **분봉 모드 (`--freq minute`)**: 1분/5분/30분/1시간봉 모두 KIS 서버 정책상 **최근 약 1개월**까지만 보관됩니다.

---

## 2. 설치 및 API 키 설정

```bash
pip install -r requirements.txt
cp .env.example .env
# .env에 실전투자 KIS_APP_KEY, KIS_APP_SECRET 입력
```

---

## 3. 실행 방법 (기본값: `2011-01-01` ~ `2026-11-30` 수정주가 일봉)

### 전체 6종 한 번에 수집 (권장)
```bash
# 기본 설정(2011-01-01 ~ 2026-11-30, 수정주가 일봉, Parquet 저장)으로 전체 수집
# 예상 소요 시간: 약 12~15분 (초당 5회 호출 기준, 중단 후 재실행 시 자동 이어받기 지원)
python3 collect.py

# CSV 형식으로 저장 + 카테고리별 통합 파일(_merged_*.csv)까지 함께 생성
python3 collect.py --format csv --merge
```

### 카테고리별 개별 수집
```bash
# 1) 나스닥 100 선물 (ENXH)
python3 collect.py --target futures

# 2) 나스닥 100 지수 (NDX) + 나스닥 종합지수 (COMP)
python3 collect.py --target indices

# 3) 나스닥 100 ETF (QQQ) + 나스닥 종합지수 ETF (ONEQ)
python3 collect.py --target etfs

# 4) 나스닥 100 구성종목 전부 (101개)
python3 collect.py --target nasdaq100 --merge

# 테스트로 나스닥 100 구성종목 중 앞 5개만 먼저 실행
python3 collect.py --target nasdaq100 --limit 5 --format csv
```

### 기간 변경 및 기타 옵션
- [config.py](file:///Users/Kang/FOMC_Textmining/config.py)의 `DEFAULT_START_DATE`, `DEFAULT_END_DATE`를 수정하거나, 실행 시 `--start` / `--end` 옵션으로 즉시 지정할 수 있습니다.
```bash
# 기간 변경 예시
python3 collect.py --start 2015-01-01 --end 2025-12-31

# API 호출 없이 대상 종목 수/설정만 확인
python3 collect.py --dry-run

# 수정주가 미반영(원주가)으로 조회하고 싶을 때
python3 collect.py --unadjusted

# 분봉 수집 모드 (최근 약 1개월 범위 내)
python3 collect.py --freq minute --interval 1 --target etfs --start 2026-11-25 --end 2026-11-30
```

---

## 4. 저장 구조 및 컬럼

```text
data/
├── master/
│   ├── nasdaq100_constituents.csv                  # 나스닥 100 구성종목 101개 목록
│   └── nasmst.cod                                  # KIS 나스닥 전체 마스터 캐시
├── futures/daily_20110101_to_20261130/
│   ├── ENXH.parquet                                # 나스닥 100 선물
│   └── summary.json
├── indices/daily_20110101_to_20261130/
│   ├── NDX.parquet                                 # 나스닥 100 지수
│   ├── COMP.parquet                                # 나스닥 종합지수
│   └── summary.json
├── etfs/daily_adj_20110101_to_20261130/
│   ├── QQQ.parquet                                 # 나스닥 100 ETF (수정주가)
│   ├── ONEQ.parquet                                # 나스닥 종합지수 ETF (수정주가)
│   └── summary.json
└── nasdaq100/daily_adj_20110101_to_20261130/
    ├── AAPL.parquet ... (101개 구성종목, 수정주가)
    ├── _merged_nasdaq100.parquet                   # --merge 옵션 사용 시 생성
    ├── checkpoint.json                             # 중단 후 이어받기 상태
    └── summary.json                                # 종목별 시작일/종료일/건수/오류 리포트
```

### 주요 컬럼
- **선물 / 지수 일봉 (`FHKST03030100`)**: `symbol`, `date`, `open`, `high`, `low`, `close`, `volume`, `mod_yn`
- **ETF / 개별종목 수정주가 일봉 (`HHDFS76240000`)**: `symbol`, `exchange`, `date`, `open`, `high`, `low`, `close`, `volume`, `amount`, `diff`, `rate`, `adjusted`

---

## 5. FOMC 원문 파싱 & 이벤트 스터디 매핑 파이프라인 (`build_dataset.py`)

`FOMC Transcript/` 폴더의 PDF(기자회견 전문, 비기자회견 성명서 합본·개별 파일, 의사록 공개본)에서 텍스트를 추출하고, 수집된 나스닥 일봉 데이터와 **양측 2 · 5 · 10 · 20거래일(`tau = -20..+20`)** 및 **CAR(누적초과수익률)**를 자동 매핑합니다.

### 실행 방법
```bash
# 기본 실행 (PDF 전체 텍스트 추출 + 합본 Statement 18건 분할 + ±2/5/10/20 거래일 & CAR 산출)
python3 build_dataset.py

# PDF 텍스트 추출 없이 가격/CAR 매핑만 빠르게 재생성
python3 build_dataset.py --skip-text
```

### 생성 파일 (`data/processed/fomc_event_study/`)
| 파일 | 설명 |
| :--- | :--- |
| `fomc_events.parquet` | 이벤트 마스터 (`decision_day` / `minutes_release`, `effective_trading_date`, 비정례/주말 플래그, 인접 이벤트 거래일 거리 및 겹침 플래그, 시점별 나스닥 100 커버리지율) |
| `fomc_documents.parquet` | `event_id`별 정제된 전체 PDF 원문 텍스트 (`Statement(20110809~20151028).pdf` 18건 날짜별 분할 포함) |
| `event_window_benchmarks.parquet` | `ENXH`, `NDX`, `COMP`, `QQQ`, `ONEQ` 5종 벤치마크의 `tau = -20..+20` 일별 시계열 패널 (`daily_ret`, `gap_ret`, `intraday_ret`, `hl_range`, `cum_ret_from_m1`, `cum_ret_from_0`, `ar_mean_adj`, `car_mean_from_m1/0`, `ar_vs_comp`) |
| `event_summary_benchmarks.parquet` | 벤치마크별 사전 기조(`[-k,-1]`), 핵심 3일(`-1, 0, +1`), 양측(`[-k,+k]`), 사후 패턴(`[0,+k]`, `[+1,+k]`) 요약 (`k ∈ {2, 5, 10, 20}`) |
| `event_window_constituents.parquet` | 각 이벤트 시점(`opt_in <= t < opt_out`) 실제 나스닥 100 구성종목의 `tau = -20..+20` 일별 패널 (`ar_mkt_adj`, `ar_mm`, `car_mkt_from_m1/0`, `car_mm_from_m1/0`) |
| `event_summary_constituents.parquet` | 구성종목별 OLS 추정치(`mm_alpha`, `mm_beta`, `mm_r2`) 및 `k ∈ {2, 5, 10, 20}` 구간별 `CR`, `CAR(Market-Adjusted / Market Model)`, 변동성 요약 |
| `manifest.json` | 실행 파라미터(윈도우, 추정구간 `[-120, -21]`) 및 테이블별 행 수 요약 |

---

## 6. Databento ZQ 선물 수집 & CME FedWatch 역산 파이프라인 (`collect_fedwatch.py`)

Databento Historical API(`GLBX.MDP3`, `ZQ.FUT`, 2010-06-06~ 지원)에서 30일 연방기금금리 선물(`ZQ`) 공식 정산가(`statistics`)와 일봉(`ohlcv-1d`), 그리고 FRED 일별 실효연방기금금리(`DFF`) 및 기준금리 상·하단(`DFEDTARU`/`DFEDTARL`)을 수집해 **CME FedWatch 금리 인하/동결/인상 확률**과 **Kuttner(2001) 통화정책 서프라이즈**를 역산합니다.

### 실행 방법
```bash
# .env에 DATABENTO_API_KEY 설정 후, 다운로드 전 예상 과금(USD)부터 안전하게 확인
python3 collect_fedwatch.py --estimate-cost

# 2011-01-01 ~ 2026-11-30 ZQ 정산가/일봉 + FRED EFFR 수집 및 FedWatch 역산
python3 collect_fedwatch.py

# 로컬 캐시 ZQ Parquet로 FedWatch/Kuttner 서프라이즈만 재계산 (API 호출 없음)
python3 collect_fedwatch.py --recompute-only
```

### 생성 파일 (`data/processed/fedwatch/`)
- `fedwatch_daily_window.parquet`: FOMC 결정일 × `tau = -20..+20` 일별 FedWatch 확률(`prob_cut_75plus`, `prob_cut_50`, `prob_cut_25`, `prob_hold`, `prob_hike_25`, `prob_hike_50`, `prob_hike_75plus`, `uncertainty_entropy`)
- `fedwatch_event_summary.parquet`: 회의별 발표 직전(`tau = -1`) FedWatch 확률 스냅샷, 사전 컨센서스 이동(`consensus_shift_m2/5/10/20_to_m1_bps`), **Kuttner(2001) 서프라이즈(`kuttner_surprise_bps`)**, 실제 금리변동(`actual_move_bps`)

---

## 7. Reddit FOMC 연구 윈도우 여론 수집 파이프라인 (`collect_reddit.py`)

`fomc_events.parquet`와 미국 거래일 캘린더를 결합해 각 FOMC 이벤트의 `[t - pre_days, t + post_days]` 구간 게시글(및 선택적 상위 댓글)을 수집하고, 상대 거래일(`tau`)과 발표 시각(`14:00 ET`) 기준 **`session_phase`** (`pre_event` / `post_event_day0` / `post_event_followup`) 및 FOMC 키워드 매칭을 자동 태깅합니다.

> **백엔드 선택 안내**
> - **`--backend arctic_shift` (기본값, 권장)**: 공식 Reddit API는 목록 1,000건 제한 및 2011~2024 과거 날짜 구간 검색을 지원하지 않습니다. `arctic_shift` 백엔드는 API 키 없이 2011~2026 과거 FOMC 윈도우 전체를 정확한 UTC 구간으로 수집할 수 있습니다.
> - **`--backend reddit_official`**: `.env`에 `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`를 설정해 최근 36시간 이내 이벤트 수집이나 이미 수집된 글의 최신 추천수/댓글 수 보강(`--enrich-scores-official`)에 사용합니다.

### 실행 방법
```bash
# 1) API 호출 없이 수집 대상 이벤트·UTC 구간·요청 규모 확인
python3 collect_reddit.py --dry-run

# 2) 파일럿 테스트 (2024년 하반기 FOMC 결정일 ±5거래일)
python3 collect_reddit.py --event-type decision_day --start 2024-09-01 --end 2024-12-31 --pre-days 5 --post-days 5

# 3) 2011~2026 전체 FOMC 결정일 ±5거래일 수집 (체크포인트 자동 이어받기)
python3 collect_reddit.py --event-type decision_day --pre-days 5 --post-days 5

# 4) 양측 20거래일 + 상위 게시글 댓글까지 수집
python3 collect_reddit.py --event-type all --pre-days 20 --post-days 20 --include-comments

# 5) 공식 Reddit OAuth API로 수집된 게시글의 최신 스코어 보강
python3 collect_reddit.py --enrich-scores-official
```

### 생성 파일 (`data/reddit/fomc_windows/`)
- `posts_by_event/{event_id}.parquet`: 이벤트별 게시글 Parquet
- `_merged_reddit_posts.parquet`: 전체 이벤트 통합 게시글 (`tau`, `session_phase`, `is_fomc_related`, `matched_keywords`, `collected_at` 포함)
- `reddit_daily_activity.parquet`: `(event_id, tau, session_phase, subreddit)`별 일별 게시글 수 · FOMC 언급 비중 · 추천수/댓글 수 집계 (가격 패널·FedWatch와 바로 조인 가능)
- `_merged_reddit_comments.parquet`: `--include-comments` 사용 시 생성되는 상위 게시글 댓글 테이블

---

## 8. 연구 설계서 통합 파이프라인 (`run_research_pipeline.py`, Stage 0~4)

연구 설계서(FOMC 텍스트마이닝 기반 나스닥 이벤트 전략)의 **3층 사전기대·순차 직교화·룩어헤드 4층 방어·4대 전략(C/A/D/B)·통계 검정(Fama-MacBeth/DSR/블록 부트스트랩/중단 게이트)**이 기존 수집·이벤트 스터디 모듈과 유기적으로 통합되어 있습니다. 상세 매핑은 [docs/RESEARCH_ARCHITECTURE.md](docs/RESEARCH_ARCHITECTURE.md)를 참조하세요.

### 디렉토리 확장 구조
- `prompts/`: Git 버전관리 서술적 프롬프트 6종 (`l1_hawk_dove_v1.txt`, `l2_intensity_v1.txt`, `l3_attribution_v1.txt`, `channel_tagging_v1.txt`, `agent_dispersion_v1.txt`, `prior_expectation_v1.txt`)
- `src/ingest/`: 표준 `events` 스키마 브릿지 (`blackout_flag`, 기자회견 `opening`/`qa` 분리, 연설 확장 어댑터)
- `src/label/`: 문장/문단 분할 + 익명화 마스킹(`_raw`/`_masked`), 룩어헤드 0 베이스라인(Loughran-McDonald, Apel-Grimaldi, L4 수량 표현, 6채널), LLM 추출기(`temperature=0`, `agent_disp`, Cohen's κ)
- `src/expect/`: 3층 사전기대 통합(`mkt`/`red`/`txt`), `info_cutoff_ts < event_release_ts` 단정 검증, Walk-Forward 순차 직교화 및 층간 괴리(`Gap_t`)
- `src/sens/`: 롤링 36M `beta_uncond`/`beta_fomc` (Vasicek 수축), 과거 전용 Ridge 6채널 민감도, `data/panel/panel.parquet` 빌더
- `src/eval/`: 겹침 클러스터 Purged Walk-Forward CV(`embargo = max(n) + 1`), Fama-MacBeth 2단계, Deflated Sharpe Ratio(DSR), 블록 부트스트랩, `spec_registry` 자동 로거
- `src/strat/`: 전략 C(채널 횡단면 롱숏 주 엔진), 전략 A(발표일 베타 프리미엄), 전략 D(의사록 잔차 이견도), 전략 B(변동폭 스프레드 + 꼬리 리스크 의무 보고)

### 실행 방법
```bash
# 1) (선택) 연준 위원 연설(SPEECH) · 의회 증언(TESTIMONY) 수집 -> 1,000건+ 유니버스 자동 확장
python3 collect_fed_speeches.py --dry-run
python3 collect_fed_speeches.py

# 2) OHLC range 변동성(Parkinson/GK)·MFE/MAE 포함 이벤트 스터디 갱신
python3 build_dataset.py

# 3) 연구 설계서 Stage 0~4 통합 실행 (수집된 연설/FedWatch/Reddit 자동 합류)
python3 run_research_pipeline.py --stages 0,1,2,3,4
```
