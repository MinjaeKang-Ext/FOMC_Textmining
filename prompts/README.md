# FOMC Textmining — Versioned Prompt Registry

연구 설계서(p.6, p.9, p.11)의 **룩어헤드 1층 방어 및 재현성 고정 조건**을 강제하기 위한 Git 추적 프롬프트 저장소입니다.

## 필수 운영 규칙 (고정 조건)
1. **서술적 질문 전용 (Descriptive-Only Rule)**: 모든 프롬프트는 텍스트의 통화정책 기조·채널·주장자 귀속만 서술적으로 판독하며, 어떤 형태로도 **수익률·주가·시장 반응·미래 결과 예측**을 묻지 않습니다.
2. **추론 파라미터 고정**: `temperature = 0.0`, `model_version` 해시/버전 ID 고정, `seed_n = 3~5` 평균.
3. **버전 변경 시 전 표본 재추출**: 프롬프트나 모델 버전이 바뀌면 부분 재추출을 금지하고 전체 표본을 재추출해 점수 드리프트를 방지합니다.
4. **이중 보존**: 모든 피처는 `_raw`와 `_masked`(연도·월명·인물명·사건 고유명사·구체 수치 마스킹) 두 변종을 끝까지 보존합니다.
5. **라이선스 유의**: 공개 골드라벨(Trillion Dollar Words, ACL 2023)은 `CC BY-NC 4.0`(비상업 연구 전용)이며, 상용 전환 시 자체 주석 구축이 필요합니다.

## 프롬프트 목록
- `l1_hawk_dove_v1.txt`: L1 3-class (0=Dovish, 1=Hawkish, 2=Neutral) — Shah·Paturi·Chava (ACL 2023)
- `l2_intensity_v1.txt`: L2 5점 연속 (-1, -0.5, 0, +0.5, +1) — Hansen·Kazinnik (2023), Peskoff et al. (EMNLP 2023)
- `l3_attribution_v1.txt`: L3 주장자 귀속 + 스탠스 (의사록 전용) — Op-Fed (2025)
- `channel_tagging_v1.txt`: 6채널 다중라벨 (`rate_path`, `growth`, `inflation`, `liquidity`, `dollar`, `fin_stability`)
- `agent_dispersion_v1.txt`: 다중 해석 성향 에이전트 합성 이견도 (`agent_disp`) — Interpreting the Interpreter (2025)
- `agent_dispersion_panel_v1.txt`: 단일 호출 다중 해석 성향 패널 합성 이견도 (`agent_disp`, 로컬 Ollama prefill 최적화용)
- `ollama_chunk_extract_v1.txt`: 로컬 Ollama 통합 청크 추출기 (L1/L2/6채널/L3/L4 1회 JSON 동시 산출)
- `prior_expectation_v1.txt`: 3층 문서조건부 사전기대 (`exp_hawk_txt`, `exp_unc_txt`) — Fernández-Fuertes (2025)
