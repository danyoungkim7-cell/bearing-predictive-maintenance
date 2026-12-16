# Bearing Predictive Maintenance System

> 진동 센서 기반 설비 상태 모니터링, 이상 경보 및
> 잔여수명(RUL) 예측 시스템

FEMTO-ST 베어링 진동 데이터를 활용한 제조 AI 예지보전 프로젝트입니다.

수명 전체를 예측하는 기존 접근법의 한계를 분석하고,
이상 경보 이후에 잔여수명을 예측하는 조건부 추론 구조를 설계했습니다.

데이터 전처리, 모델 개발 및 검증부터
실시간 추론 엔진, FastAPI 백엔드,
Streamlit 산업용 모니터링 대시보드까지 구현했습니다.

## 1. Project Overview

| 항목 | 내용 |
|---|---|
| 데이터 | FEMTO-ST / IEEE PHM 2012 |
| 대상 설비 | 베어링 17개, 운전 조건 3종 |
| 원본 데이터 | 진동 측정 파일 24,889개 |
| 샘플링 주파수 | 25.6 kHz |
| 측정 간격 | 10초 |
| 상태 모니터링 | SAE 기반 Health Indicator |
| 이상 탐지 | 지속 조건 기반 RMS 경보 |
| 잔여수명 예측 | Histogram Gradient Boosting |
| 검증 방식 | Leave-One-Bearing-Out |
| 서비스 | FastAPI + Streamlit + Plotly |
| 자동화 테스트 | 65/65 Passed |

## 2. System Architecture

```mermaid
flowchart TD
    A[Raw Vibration CSV] --> B[Sensor Replay Simulator]
    B --> C[Signal Preprocessing]
    C --> D[Histogram and FFT]
    D --> E[SAE Health Indicator]
    D --> F[13 Vibration Features]
    F --> G[Baseline Normalization]
    G --> H[RMS Alarm Monitor]
    H --> I{Alarm Detected}
    I -->|No| J[Monitoring - RUL Unavailable]
    I -->|Yes| K[40-dimensional Features]
    K --> L[GBM RUL Prediction]
    E --> M[FastAPI]
    J --> M
    L --> M
    M --> N[Streamlit Dashboard]
```

과거 센서 데이터를 시간 순서대로 공급하는 재생형
프로토타입입니다. 실제 제조 설비와 연결된 서비스는 아닙니다.

## 3. Key Results

### 3.1 이상 경보 성능

| 지표 | 결과 |
|---|---:|
| 경보 탐지 | 12/17 (70.6%) |
| 기록 종료 10분 이상 전 경보 | 5/17 |
| 경보 선행 시간 중앙값 | 5.2분 |
| 미탐지 | 5/17 |

미탐지 베어링 5개는 모두 운전 조건 2에 해당합니다.

### 3.2 경보 이후 RUL 예측

경보가 발생한 동일한 12개 베어링의 경보 이후 구간을
대상으로 비교했습니다.

주 지표는 12개 베어링의 경보 이후 2,132개 시점 전체에 대한
평균 절대오차(Micro MAE)입니다. 경보가 발생하지 않은 5개 베어링은
RUL을 예측하지 않으므로 포함되지 않습니다.

| 모델 | 12개 Micro MAE | 10분 초과 과대예측 시점 비율 | 12개 Macro MAE (참고) |
|---|---:|---:|---:|
| 기존 수명 전체 예측 방식 | 29.9분 | 48.5% | 51.3분 |
| Alarm-age 기준선 | 41.4분 | 0% | 16.0분 |
| 항상 0 출력 | 41.5분 | 0% | 14.7분 |
| **최종 GBM** | **27.3분** | **3.2%** | 13.8분 |

- 최종 GBM은 Alarm-age 기준선 대비 Micro MAE를 33.9%, 기존 방식 대비 8.7% 줄였습니다.
- Alarm-age 기준선: 학습 베어링의 경보 후 수명 중앙값 − 경보 후 경과 시간 (진동 미사용)
- 기존 수명 전체 예측 방식: 수명 전체에 선형 RUL 정답, 운전 조건 혼합 정규화, 같은 경보 후 구간에서 재채점
- 12개 Macro MAE는 경보 후 2분 미만인 베어링 5개의 영향이 커서 "항상 0"과도 차이가 작으므로 주 지표로 쓰지 않습니다.
- 세부 분석: 경보 후 기록이 10분 이상 남은 5개 베어링에서는 Macro MAE가
  최종 GBM 24.2분, Alarm-age 33.5분, 기존 방식 35.5분이었습니다.
  이 집단은 실제 종료 시점을 알아야 고를 수 있으므로 사후 분석으로만 봅니다.
- 경보 후 구간이 긴 베어링에서 GBM은 남은 시간을 크게 짧게 예측하는 경향이 있습니다.
  과소예측도 지나치면 불필요한 설비 정지와 이른 교체 비용으로 이어집니다.

Macro MAE는 베어링별 MAE의 평균,
Micro MAE는 전체 측정 샘플의 MAE입니다.

경보 규칙 선정과 모델 개발 과정에서 17개 베어링의
결과를 참고했으므로 독립된 최종 테스트 결과는 아닙니다.

### 3.3 PHM 2012 Score

공식 학습 베어링 6개와 잘린 테스트 베어링 11개의
평가 구조를 적용했습니다.

| 모델 | 공식 RUL 기준 Score |
|---|---:|
| 경보 + GBM | 0.048 |
| Age-only | 0.043 |

11개 테스트 베어링 중 잘린 시점까지 경보가 발생한
베어링은 2개뿐이었습니다.

나머지는 평가를 위해 별도로 정의한 기본값을 사용했습니다.
최종 서비스에서는 경보 이전 RUL을 출력하지 않습니다.

Bearing1_4의 공식 RUL과 파일 수 기반 RUL 간 차이는
14번 노트북에서 별도로 비교했습니다.

## 4. Engineering Challenges

### Challenge 01. 학습하지 않은 설비에서의 일반화 실패

CNN, LSTM, CNN-LSTM 및 DANN을 적용했지만,
새로운 베어링의 수명 예측 성능이 안정적으로 개선되지 않았습니다.

정상 구간의 진동 특징이 유사하더라도 실제 기록 수명은
베어링마다 크게 다르다는 문제를 확인했습니다.

이를 바탕으로 전체 수명 예측에서
이상 경보 이후의 조건부 RUL 예측으로 문제를 재정의했습니다.

### Challenge 02. 운전 조건별 정상 진동 수준 차이

서로 다른 회전속도와 하중에서 측정된 진동 특징을
통합 정규화하면 설비별 정상 상태 차이가
열화 신호로 해석될 수 있습니다.

각 베어링의 초기 측정 인덱스 10~109를
정상 추정 기준으로 사용하도록 변경했습니다.

추론 시 미래 측정값을 사용하지 않습니다.

### Challenge 03. 이상 경보와 상태 지표의 역할 분리

SAE, BOCPD, SPA 기반 열화 구간 분석 및
이상 경보 방식을 실험했습니다.

SAE 기반 경보는 일부 베어링에서
RMS보다 약 23~82분 빠르게 발생했지만,
사전에 설정한 초기 구간 경보율 기준을 충족하지 못했습니다.

최종적으로 SAE는 보조 상태 지표로 활용하고,
RMS 기반 지속 조건을 실제 경보 규칙으로 채택했습니다.

### Challenge 04. 추가 정보와 모델 복잡도의 효과 검증

수평축과 수직축을 모두 사용하는 28개 특징 및
과거 베어링 수명 기반 사전 추정을 실험했습니다.

| 방식 | Macro MAE | Micro MAE |
|---|---:|---:|
| 기존 단축 특징 GBM | 13.8분 | 27.3분 |
| 양축 특징 GBM | 12.7분 | 29.4분 |
| 수명 사전 추정 | 108.7분 | 62.3분 |
| 사전 추정 + GBM 잔차 학습 | 41.6분 | 53.6분 |

양축 특징은 일부 지표를 개선했지만
전체 샘플 기준 오차가 증가했습니다.

수명 사전 추정은 경보 이후 구간에서
체계적인 과대예측을 발생시켰습니다.

모델 복잡도 증가가 안정적인 성능 향상으로 이어지지 않아
기존 GBM을 최종 배포 모델로 선정했습니다.

### Challenge 05. Training-Serving Skew 해결

배치 학습 환경과 실시간 추론 환경에서
동일한 특징을 사용했음에도 RUL 예측값이
일부 측정 시점에서 일치하지 않는 문제를 발견했습니다.

- 불일치: 660개 예측 중 48개
- 최대 예측 차이: 약 49.6초

입력 특징을 비교하여 이동평균 계산 과정에서 발생한
미세한 부동소수점 차이를 원인으로 확인했습니다.

실시간 추론의 이동평균 계산을
학습 환경과 동일한 pandas rolling 방식으로 통일했습니다.

수정 후 배치 및 실시간 추론 결과의 일치를 검증했습니다.

## 5. Final Inference Pipeline

### Signal Preprocessing

- 수평축 진동 신호 2,560개
- +/-20g clipping 및 200-bin histogram
- FFT 및 샘플별 스펙트럼 정규화

### Feature Engineering

- RMS, Kurtosis, Peak, Crest Factor
- Spectral Centroid
- 8개 주파수 대역 비율
- 총 13개 특징

최종 RMS는 원본 신호의 직접 계산값이 아니라
히스토그램 기반 근사값입니다.

### Health Monitoring

Stacked Autoencoder로 정상 추정 패턴을 학습하고,
히스토그램 복원 오차를 Health Indicator로 사용합니다.

HI는 보조 상태 지표이며 고장 확률이나
보정된 위험도를 의미하지 않습니다.

### Alarm Detection

초기 RMS 중앙값을 기준으로 정규화하고,
10개 측정값의 이동 중앙값이 임계값 2.0을
10회 연속 초과하면 경보를 발생시킵니다.

### RUL Prediction

경보 이후에만 40차원 특징으로 GBM 추론을 수행합니다.

- 현재 특징: 13개
- 최근 이동평균: 13개
- 최근 변화량: 13개
- 경보 이후 경과 시간: 1개

학습 타깃에는 log1p 변환을 적용했습니다.
잔여수명은 데이터 기록 종료까지 남은 시간으로 정의합니다.

## 6. Monitoring Dashboard

산업용 설비 모니터링을 고려한 다크 테마 대시보드입니다.

- 17개 설비 선택 및 독립적인 추론 세션 관리
- RPM 및 하중 정보 표시
- 진동 RMS, RMS Ratio, SAE HI(정상 구간 대비 배율) 실시간 시각화
- 경보 발생 시 RUL 예측 활성화, 재생 데이터 기준 실제 RUL을 함께 표시
- **RUL 모델 선택**: 검증 모드(시연 설비를 학습에서 뺀 LOBO 모델, 기본값) / 배포 모델
- **급등 감지(표시 전용)**: 순간 RMS가 정상의 4배 이상을 2회 연속 기록하면 주의 상태 표시
- 센서 데이터 자동 재생, 일시정지, 초기화
- FPT 및 주요 이벤트 이력 표시
- 경보 미발생 상태의 RUL 미출력
- 경보 없이 기록 종료 시 주의 메시지 표시

경보가 발생하지 않았다는 사실을
설비가 정상이라는 의미로 표시하지 않습니다.

급등 감지는 지속 조건 경보가 놓치는 급격한 고장(Bearing2_7 등)을
화면에서 "정상"처럼 보이지 않게 하려는 규칙입니다. 경보 확정·RUL 활성화·평가에는 쓰지 않습니다.
17개 베어링을 본 뒤 정한 탐색적 기준이며, 정상 구간 오탐 0건, 경보 미탐지 5개 중 4개를
기록 종료 0~1.2분 전에 표시합니다(정비 시간을 확보하는 조기 경보는 아님).

배포 모델은 시연 베어링을 학습에 사용했으므로, 기본 시연은 해당 베어링을 뺀
LOBO 모델로 추론합니다(`scripts/train_lobo_models.py`).
SAE HI는 보조 지표이며 LOBO 대상이 아닙니다.

## 7. Software Validation

### Automated Test Results

**65 passed, 0 failed, 0 skipped**

| 검증 항목 | 테스트 수 |
|---|---:|
| RMS 경보 규칙 및 배치/온라인 일치 | 20 |
| 급등 감지 규칙 및 배치/온라인 일치 | 19 |
| 원본 CSV 및 전처리 일치 | 17 |
| API 기본 기능 · 잘못된 모델 모드 거부 | 2 |
| 추론 세션 독립성 | 1 |
| End-to-End 추론 (배포 모델) | 2 |
| End-to-End 추론 (LOBO 검증 모드) | 1 |
| PHM 평가 지표 | 3 |
| 합계 | 65 |

- 17개 베어링에서 총 51개 원본 측정값의
  전처리 결과 일치 확인
- Bearing1_1 및 Bearing2_7의 전체 3,033개
  측정 시점에 대한 배치/실시간 추론 일치 확인
  (RMS·RUL 허용 오차 1e-8 이하, HI 상대 오차 1e-4 이하)
- LOBO 검증 모드의 실시간 RUL이 배치 LOBO 예측과 일치하는지 확인
- 경보 발생 및 미발생 시나리오 검증
- API 세션 생성, 삭제 및 독립성 검증

테스트 환경: Windows, Python 3.11.9, pytest 9.2.0

실행 시간: 344.76초

Starlette 테스트 클라이언트 관련 deprecation warning이
1건 발생했으나 테스트는 모두 통과했습니다.

테스트 통과는 소프트웨어 동작의 검증이며,
예측 정확도 또는 실제 산업 현장 신뢰성을 보장하지 않습니다.

## 8. Repository Structure

```text
bearing_rul/
├── 01~07_*.ipynb
├── 10~15_*.ipynb
├── 16_deployment_preparation.ipynb
├── src/
│   ├── config.py
│   ├── features.py
│   ├── alarm.py
│   ├── rul.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── simulator.py
│   └── api.py
├── scripts/
│   └── train_lobo_models.py
├── tests/
│   ├── test_alarm.py
│   ├── test_metrics.py
│   └── test_integration.py
├── dashboard.py
├── requirements.txt
└── README.md
```

### Notebook Roadmap

| 번호 | 내용 |
|---|---|
| 01 | 데이터 탐색 및 RMS 분석 |
| 02 | 통계 기반 FPT 탐지 |
| 03~04 | 다중 특징 추출 및 열화 추세 분석 |
| 05 | FPT 기반 CNN-LSTM |
| 06 | Histogram 및 FFT 전처리 |
| 07 | SAE, BOCPD, SPA 열화 분석 |
| 10 | 열화 단계 분류 |
| 11 | RMS CNN-LSTM |
| 12 | 조건부 RUL 문제 재정의 및 GBM |
| 13 | SAE 기반 경보 검증 |
| 14 | PHM 2012 Score |
| 15 | 양축 특징 및 과거 수명 결합 실험 |
| 16 | 최종 모델 저장, 실시간 추론 및 서비스 구현 |

## 9. Getting Started

### Environment

Python 3.11 / Windows 기준

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Dataset and Model Preparation

원본 FEMTO-ST 데이터는 `data/FEMTOBearingDataSet/`에
배치합니다. 상세 데이터 경로는 `src/config.py`를 따릅니다.

1. 06번 노트북에서 학습용 Histogram 및 FFT 데이터 생성
2. 12번 노트북에서 최종 RUL 구조 및 평가 결과 확인
3. 16번 노트북의 최종 GBM 및 SAE 학습 셀 실행
4. 대시보드 검증 모드용 LOBO 모델 생성: `python -m scripts.train_lobo_models`

배포 모델 파일:

```text
checkpoints/final/
├── final_rul_gbm.joblib
├── lobo_rul_gbm.joblib   # 선택: 없으면 대시보드는 배포 모델만 표시
└── final_sae.pt
```

원본 데이터, 학습된 모델, 이전 실험 백업 파일은
Git 저장소에 포함되지 않습니다.

16번 노트북 후반에는 구현 및 파일 정리 작업도 포함되어
있으므로 전체 셀을 일괄 실행하지 않습니다.

### Run FastAPI

첫 번째 터미널:

```cmd
.venv\Scripts\activate
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

API Documentation: http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | 모델 상태 확인 |
| GET | /bearings | 설비 목록 |
| POST | /sessions | 추론 세션 생성 |
| POST | /sessions/{id}/step | 순차 추론 |
| DELETE | /sessions/{id} | 세션 삭제 |

### Run Dashboard

두 번째 터미널:

```cmd
.venv\Scripts\activate
python -m streamlit run dashboard.py --theme.base dark --theme.primaryColor "#38BDF8" --theme.backgroundColor "#0B1120" --theme.secondaryBackgroundColor "#111827" --theme.textColor "#E2E8F0"
```

Dashboard: http://localhost:8501

### Run Tests

```cmd
python -m pytest tests -v -rs
```

데이터 및 모델이 없는 환경에서는 일부 테스트가
건너뛰어질 수 있습니다.

## 10. Limitations and Future Work

- 외부 데이터셋을 활용한 독립적인 일반화 검증이 필요합니다.
- 17개 중 5개 베어링에서 RMS 경보가 발생하지 않았습니다.
- 탐지된 12개 중 7개는 기록 종료 10분 이내에 경보가 발생했습니다.
- 경보 후 구간이 긴 베어링에서 RUL을 크게 짧게 예측하고 감소가 정체되는 문제가 남아 있습니다.
- 일부 베어링은 기록 종료가 실제 물리적 고장인지 불분명합니다.
- 최종 모델은 수평축 히스토그램 및 정규화 FFT를 사용합니다.
- 추론 세션은 메모리에 저장되며 영구 저장 구조는 없습니다.
- 실시간 추론의 이력 기반 이동평균 연산 최적화가 필요합니다.
- 실제 센서 연동, Docker 배포 및 운영 환경 검증은 후속 과제입니다.

본 프로젝트는 제조 AI 예지보전의 연구 및
서비스 구현을 위한 프로토타입이며,
실제 산업 설비의 정비 판단에 사용할 수준으로
검증된 시스템은 아닙니다.

## 11. Tech Stack

- Language: Python
- Data Processing: NumPy, pandas, SciPy
- Machine Learning: scikit-learn
- Deep Learning: PyTorch, TensorFlow/Keras
- Backend: FastAPI, Uvicorn
- Dashboard: Streamlit, Plotly
- Testing: pytest
- Development: Jupyter, Git, GitHub
