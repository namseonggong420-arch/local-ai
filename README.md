




<img width="613" height="982" alt="image" src="https://github.com/user-attachments/assets/d30c9981-87a8-4f66-a606-11fc12433f7c" />
# Local AI Chat Web UI (RTX 5060)

외부 클라우드 API 없이 로컬 환경(`Ollama`)에서 직접 구동되는 보안형 AI 채팅 웹 인터페이스입니다.

## 하드웨어 및 개발 환경
- **GPU:** NVIDIA GeForce RTX 5060 (8GB VRAM)
- **CPU / RAM:** Intel Core Ultra 5 225F / 16GB DDR5
- **OS / Runtime:** Windows 11 WSL2 (Ubuntu 24.04), Ollama (`qwen2.5-coder:7b`)
- **Tech Stack:** HTML5, CSS3, Vanilla JavaScript (Fetch Stream API)

## 주요 구현 기능
1. **완전 오프라인 로컬 통신:** `localhost:11434` REST API를 통해 데이터 외부 유출 없이 추론 수행
2. **실시간 스트리밍 출력:** `ReadableStream` 및 `TextDecoder`를 활용해 토큰 생성 즉시 화면에 렌더링
3. **하드웨어 추론 성능 측정기:** Ollama 응답 메타데이터(`eval_count`, `eval_duration`)를 파싱하여 초당 토큰 생성 속도(`tok/s`) 실시간 표시
4. **역할(System Prompt) 전환 & 코드 보안 처리:** 모드별 프롬프트 스위칭 및 HTML 이스케이프(`escapeHtml`) 적용

## 트러블슈팅 기록
- **브라우저 CORS 차단 문제 해결:** 로컬 HTML 파일에서 Ollama 서버 접근 시 발생하는 CORS 정책 차단을 `OLLAMA_ORIGINS=*` 환경 변수 설정으로 해결

---

# Phase 2: 보안형 로컬 PDF 문서 분석 비서 (Local RAG)
<img width="631" height="979" alt="스크린샷 2026-11-18 183337" src="https://github.com/user-attachments/assets/06f4b1b4-eda0-4c23-8880-ecdb9aaa7153" />

사내 데이터시트 및 공정 매뉴얼의 외부 유출을 원천 차단하기 위해, 로컬 환경에서 PDF 문서를 벡터화하고 출처(페이지 번호) 기반으로 답변하는 RAG 시스템입니다.

## 주요 구현 및 성능 최적화
1. **Batch Embedding 병렬화 (`/api/embed`):** 기존 1:1 순차 요청 방식의 HTTP 병목을 개선하여 64개 문단 단위 배치 처리 적용 (대용량 데이터시트 색인 시간 대폭 단축)
2. **코사인 유사도 기반 정밀 검색:** `nomic-embed-text` 임베딩 벡터와 NumPy 행렬 내적(`np.dot`)을 활용해 Top-3 핵심 문단 실시간 추출
3. **할루시네이션 억제 및 근거 검증 UI:** 제공된 문서 내 근거로만 답변하도록 프롬프트를 제어하고, 답변 하단에 인용 페이지 및 원문 유사도 점수(`Expander`) 제공

---

# Phase 3: ChromaDB 영구 저장 및 다중 PDF 비교 시스템 (Local RAG v3)

매 실행 시 문서를 재학습해야 하는 메모리 휘발성 한계를 극복하고, 여러 개의 반도체 데이터시트(예: STM32 vs ESP32)를 동시에 대조·비교할 수 있도록 고도화한 버전입니다.

## 주요 고도화 내역
1. **영구 벡터 DB 구축 (`ChromaDB PersistentClient`):** 임베딩 벡터를 로컬 디스크(`./chroma_db`)에 영구 저장하여 재실행 시 재학습 비용 제거 및 문서별 삭제·관리 UI 구현
2. **문서별 균형 검색 (Balanced Multi-Doc Retrieval):** 다중 문서 비교 시 특정 문서로 검색 결과가 쏠리는 현상을 방지하기 위해 선택된 문서마다 Top-K 청크를 균등 추출 후 통합 정렬
3. **비교 분석 프롬프트 및 출처 고도화:** 파일명과 페이지 번호(`[파일명 - Page N]`)를 함께 명시하고, 다중 스펙 대조 시 표(Table) 형식으로 요약 출력


# Phase 4: 도메인 특화 로컬 LLM 파인튜닝 및 하이브리드 튜터 구축 (QLoRA)
<img width="1919" height="983" alt="스크린샷 2026-12-13 185030" src="https://github.com/user-attachments/assets/04541faa-16df-4811-a63d-285852e635b2" />

기성 범용 모델을 그대로 사용하는 단계를 넘어, 제한된 로컬 하드웨어 환경(NVIDIA RTX 5060 8GB VRAM)에서 반도체 학습 특화 모델(`semi-tutor-v2`)을 직접 파인튜닝 및 양자화하여 로컬 추론 엔진에 배포한 프로젝트입니다.

## 아키텍처 및 주요 구현 내역 (`phase4_finetuning/`)

1. **팩트 기반 합성 데이터셋 구축 (`make_dataset_v2.py`)**
   * 경량 모델 파인튜닝 시 발생하는 환각(Hallucination)과 문체 과적합(Overfitting)을 방지하기 위해, 검증된 반도체 공학 핵심 팩트를 프롬프트에 명시적으로 주입하여 학습 데이터를 생성하였습니다.
   * 총 20개의 핵심 공정 및 소자 주제와 5가지 학습 유형(개념 비유, 핵심 요약, 객관식 문항 생성, 오개념 교정, 실생활 응용)을 조합하여 100건의 고품질 Instruction 데이터셋(`semi_dataset_v2.jsonl`)을 구축하였습니다.

2. **8GB VRAM 최적화 QLoRA 파인튜닝 (`train_semi_v2.py`)**
   * 초기 `Qwen2.5-3B` 프로토타입의 추론 및 개념 정밀도 한계를 보완하기 위해 기반 모델을 `Qwen2.5-7B-Instruct (4-bit)`로 상향 조정하였습니다.
   * `Unsloth` 프레임워크와 `adamw_8bit` 옵티마이저, 그래디언트 누적(`gradient_accumulation_steps=4`)을 적용하여 8GB VRAM 환경에서 메모리 초과 없이 LoRA 어댑터(`r=16`, `lora_dropout=0.05`) 학습을 완료하였습니다.

3. **저메모리 GGUF 양자화 및 로컬 배포 (`Modelfile_v2`)**
   * 학습 완료 후 16-bit로 병합된 가중치를 `llama.cpp` 변환 파이프라인을 통해 `Q4_K_M` 포맷으로 양자화하고, ChatML 템플릿을 적용하여 `Ollama` 커스텀 모델(`semi-tutor-v2`)로 등록하였습니다.
   * RTX 5060 환경 기준 초당 63.4 토큰(`63.4 tok/s`)의 로컬 추론 성능을 확보하였습니다.

4. **파인튜닝-RAG 하이브리드 웹 인터페이스 (`semi_tutor_app.py`)**
   * 학습된 모델의 설명 스타일과 Phase 3에서 구축한 `ChromaDB` 영구 벡터 DB 검색 기능을 결합하여, 개념 학습 모드 전환 및 데이터시트 원문 근거 조회가 가능한 웹 애플리케이션을 구현하였습니다.

## 트러블슈팅 기록

* **WSL2 환경 C 컴파일러 누락 해결:** `Triton` GPU 커널 빌드 및 `llama.cpp` 컴파일 과정에서 발생한 `gcc` 부재 오류를 `build-essential` 및 `cmake` 패키지 설치로 해결하였습니다.
* **데이터 생성 타임아웃 및 중단 복구 구현:** 로컬 모델의 장문 생성 시 발생하는 `ReadTimeout` 예외에 대응하기 위해 요청 제한 시간을 300초로 상향하고, 기존 출력 파일(`jsonl`)의 라인 수를 감지하여 중단 지점부터 재개(Resume)하는 로직을 적용하였습니다.
* **7B 모델 GGUF 변환 시 시스템 메모리 초과(OOM) 우회:** 14GB 규모의 `bf16` 중간 파일 생성 과정에서 WSL2 메모리 한도로 프로세스가 강제 종료(`Killed`)되는 현상을 해결하기 위해, `q8_0` 포맷으로 1차 변환 후 `llama-quantize --allow-requantize` 옵션을 사용하여 `Q4_K_M`으로 직접 압축하는 파이프라인으로 전환하였습니다.
