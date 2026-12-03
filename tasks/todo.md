# LLM 데이터 처리 구조 및 관련 논문 설명

- [x] 코드와 산출물을 확인하여 실제 구현과 설계 목표를 구분한다.
- [x] 데이터 수집 → 전처리 → LLM 라벨 → 기대·서프라이즈 → 검증 흐름을 정리한다.
- [x] 아이디어별 원 논문을 확인하고 프로젝트와의 연결 및 차이를 설명한다.
- [x] 근거 파일과 논문 링크를 대조하고 한국어 답변을 작성한다.

## 검토 결과

코드·프롬프트·리포트 및 실제 Parquet 메타데이터를 대조했다. 이벤트 1,431건, 피처 6,492행이며 모델은 apel_grimaldi_v1/lm_dict_v1 두 종류뿐이다. llm_text_features.parquet는 없고 저장 리포트의 FedWatch/Reddit/LLM 합류 플래그도 모두 false다.

LLM API 호출·에이전트 분산·집계 함수는 있으나 코퍼스 전체 추출/응답 스키마 변환/저장 루프는 CLI와 연결되지 않았다. 사전 문서 기대의 LLM 프롬프트와 입력 인터페이스는 있으나 CLI에서는 직전 공개 문서 점수로 대체한다. 현재 agent_disp 및 disagree_l3는 사전/규칙 기반 대리변수이므로 LLM 실험 결과로 해석하지 않는다.

Shah et al. (2023), Hansen & Kazinnik (2023), Peskoff et al. (2023), Kanganis & Keith (2025; Op-Fed), Collodel (2025, 2026 수정본), Fernández-Fuertes (2025), Glasserman & Lin (2023), Kuttner (2001), Gürkaynak et al. (2005), Jarociński & Karadi (2020), Loughran & McDonald (2011), Bailey & López de Prado (2014)의 원 논문/학회·기관·저자 출처를 확인했다. 프로젝트 고유의 6채널/수량어 가중치와 원 논문의 방법을 구분했다. 연구 코드·데이터 수정이나 유료 LLM 호출은 하지 않았다.
