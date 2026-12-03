# FOMC 텍스트마이닝 기반 나스닥 이벤트 전략 — 프로젝트 통합 아키텍처

이 문서는 **연구 설계서(15쪽 PDF)**의 모든 이론·데이터 구조·룩어헤드 4층 방어·전략 사양·실행 게이트가 현재 `FOMC_Textmining` 코드베이스와 어떻게 1:1로 유기적으로 연결되어 있는지를 정리합니다.

---

## 1. 연구 설계서 ↔ 기존/신규 코드 1:1 매핑

| 연구 설계서 영역 | 기존 자산 (`FOMC_Textmining`) | 통합·신규 모듈 | 생성 데이터 / 산출물 |
| :--- | :--- | :--- | :--- |
| **0단계: 이벤트·PIT·OHLC 변동성** | `build_dataset.py`, `src/fomc_parser.py`, `src/event_study.py`, `data/master/nasdaq100_membership_*.csv` | `src/event_study.py` (Parkinson/GK/MFE/MAE/`ret_fwd_1/5/10` 보강), `src/ingest/schema_bridge.py` (표준 `events`, `blackout_flag`, 기자회견 `opening`/`qa` 분리, 연설 확장 어댑터) | `data/features/events.parquet`, `data/interim/sections.parquet` |
| **라벨링 체계 & 마스킹 (`_raw`/`_masked`)** | `data/processed/fomc_event_study/fomc_documents.parquet` | `src/label/preprocess.py` (문장/문단 분할 + 익명화 마스킹), `src/label/baselines.py` (LM 사전·Apel-Grimaldi 사전·L4 수량 표현·6채널 베이스라인), `src/label/llm_runner.py` (L1/L2/L3/채널/`agent_disp`/Cohen's κ), `prompts/*_v1.txt` | `data/interim/sentences.parquet`, `data/interim/paragraphs.parquet`, `data/features/text_features.parquet` |
| **사전기대 3중 구조 & 순차 직교화** | `collect_fedwatch.py`, `src/fedwatch.py`, `collect_reddit.py`, `src/reddit_collector.py` | `src/fedwatch.py` (Gürkaynak 2005 `level`/`slope`, `uncertainty_var`, `info_cutoff_ts` 보강), `src/reddit_collector.py` (`collected_at`, `reddit_daily` 스키마 보강), `src/expect/expectations.py` (3층 통합·`assert_info_cutoff`·Walk-Forward 순차 직교화·`Gap_t`) | `data/features/expectations.parquet`, `data/features/event_wide.parquet` |
| **횡단면 민감도 & 패널 (`panel.parquet`)** | `data/nasdaq100_historical/`, `data/indices/` | `src/sens/sensitivity.py` (롤링 36M `beta_uncond`/`beta_fomc` + Vasicek 수축, 과거 전용 Ridge 6채널 민감도 `sens_*`, 사전 통제변수) | `data/panel/panel.parquet` |
| **룩어헤드 4층 방어 & 통계 검정** | `tests/` (18건) | `src/eval/purged_cv.py` (겹침 클러스터 배정·Purged Walk-Forward·`embargo=max(n)+1`·홀드아웃 분리), `src/eval/statistics.py` (Fama-MacBeth 2단계·DSR·블록 부트스트랩·증분 R²·익명화 델타·중단 게이트), `src/eval/spec_registry.py` | `reports/spec_registry/spec_registry.parquet`, `reports/stage1~4_*.json`, `reports/pipeline_summary.json` |
| **4대 전략 엔진 (C / A / D / B)** | — | `src/strat/strategy_c.py` (채널 횡단면 롱숏 주 엔진), `src/strat/strategy_a.py` (발표일 베타 프리미엄), `src/strat/strategy_d.py` (의사록 잔차 이견도), `src/strat/strategy_b.py` (변동폭 스프레드 + 꼬리 리스크 의무 보고) | `reports/stage3_strategy_c.json`, `reports/stage4_strategies_abd.json` |

---

## 2. 룩어헤드 4층 방어 구현 위치

1. **1층 — 정보집합 제한 (`info_cutoff_ts` & 서술적 프롬프트)**
   - `src/expect/expectations.py::assert_info_cutoff()`: 모든 사전기대 행에서 `info_cutoff_ts < event_release_ts`를 강제하고 위반 시 `LookAheadBiasError` 발생.
   - `src/label/llm_runner.py::PromptRegistry`: `prompts/` 파일 로드 시 수익률/주가/시장반응 예측 지시 혼입 여부를 정규식으로 자동 차단, `LLMRunConfig`에서 `temperature=0.0` 강제.
2. **2층 — 익명화 델타 (Glasserman & Lin 2023)**
   - `src/label/preprocess.py::mask_text()`: 연도·월명·분기·인물명(Bernanke/Yellen/Powell/Warsh·위원·기자)·사건 고유명사(COVID/SVB/지역은행/Operation Twist 등)·구체 수치 마스킹.
   - `text_features`와 Stage 2/3 리포트에서 `_raw`와 `_masked`를 항상 병렬 산출하고 `anonymization_delta = raw - masked`의 부호로 룩어헤드(+) vs distraction(-)을 해석.
3. **3층 — Purged Walk-Forward (`cluster_id` + `embargo`)**
   - `src/eval/purged_cv.py`: FOMC 회의 ↔ 의사록(약 15거래일 간격)처럼 `[t-n, t+n]` 창이 겹치는 이벤트 쌍을 동일 `cluster_id` 및 동일 `fold_id`에 배정. 학습-테스트 경계에 `embargo = max(n) + 1` 거래일과 purging 강제.
4. **4층 — 베이스라인 호스레이스 & 컷오프 홀드아웃**
   - `src/label/baselines.py`: 룩어헤드 0인 `lm_dict_v1`(하한선), `apel_grimaldi_v1`(정책 전용 사전)을 LLM `_masked`/`_raw`와 동일 스키마로 비교.
   - `split_holdout_events(..., llm_cutoff_date="2026-01-01")`: 컷오프 이후 구간은 `is_holdout=True`로 개발/튜닝에서 자동 격리.

---

## 3. 단계별 실행 워크플로우

```bash
# 0) 연준 위원 연설(SPEECH) · 의회 증언(TESTIMONY) 수집 (1,000건+ 이벤트 유니버스 확장)
python3 collect_fed_speeches.py --dry-run
python3 collect_fed_speeches.py

# 1) (선택) 1층 시장 기대(Databento ZQ -> FedWatch/Kuttner/Gürkaynak) 및 2층 소셜(Reddit) 수집
python3 collect_fedwatch.py --estimate-cost
python3 collect_fedwatch.py
python3 collect_reddit.py --event-type decision_day --pre-days 5 --post-days 5

# 2) 이벤트 스터디 원천 데이터셋 갱신 (Parkinson/GK 변동성, MFE/MAE, ret_fwd_1/5/10 포함)
python3 build_dataset.py

# 3) 연구 설계서 Stage 0~4 통합 파이프라인 실행 (연설·FedWatch·Reddit 존재 시 자동 합류)
python3 run_research_pipeline.py --stages 0,1,2,3,4

# 4) (LLM 추출 완료 후) data/features/llm_text_features.parquet 합류 및 재검증
python3 run_research_pipeline.py --stages 0,1,2,3,4 --model-version <fixed_llm_model_version>
```

---

## 4. 현재 남은 확장 과제 (0~5단계 로드맵 체크)
- **연설 이벤트 확장 (`SPEECH`, `TESTIMONY`, `BEIGEBOOK`)**: 현재 251건(성명/기자회견/의사록) → `src.ingest.append_external_events()`로 연준 위원 연설을 추가해 1,000건 이상 유니버스 달성 (Bauer & Swanson; OOS 표본 확충 필수 조건).
- **1층 FedWatch & 2층 Reddit 실데이터 실행**: `collect_fedwatch.py` (Databento ZQ)와 `collect_reddit.py` (Arctic Shift)를 실행하면 `run_research_pipeline.py`가 `data/processed/fedwatch/`와 `data/reddit/fomc_windows/`를 자동 감지해 3중 직교화 및 `Gap_t`를 즉시 활성화합니다. (실거래 가정은 Reddit 제외, 연구 상한선은 Reddit 포함 병렬 보고.)
- **LLM 추출 및 L3/L4 200문장 인간 주석**: `prompts/` + `src/label/llm_runner.py`로 `_raw`/`_masked` 이중 추출 및 `cohens_kappa` 보고 (Trillion Dollar Words는 CC BY-NC 4.0 비상업 전용 유의).
- **3단계 통과 후 옵션 데이터 연동**: CBOE DataShop / ORATS ATM 스트래들(`data/options/fomc_straddles.parquet`)을 연결하면 `strategy_b.py`가 이벤트 전용 분산 차분 및 꼬리 리스크 의무 보고를 자동 수행합니다.
