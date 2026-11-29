# 🚗 모빌리티 탑승자 심박수(HR) 예측

차량 주행 데이터로 탑승자의 심박수를 예측하는 회귀 프로젝트입니다. → [노트북 보기](mobility_hr_prediction.ipynb)

- **배경**: 주행 상태와 심박수의 관계를 알면 불안한 주행(심박수 과다)이나 졸음운전(심박수 저하)을 감지하는 시스템에 활용할 수 있음
- **데이터**: 교육 과정 제공 데이터 (train 100,000 / test 49,980, 12개 Feature). 비공개 데이터라 저장소에 포함하지 않음
- **평가 지표**: MAE
- **모델**: LinearRegression, DecisionTree, RandomForest, HistGradientBoosting → HistGradientBoosting + RandomizedSearchCV

## 결과

| 모델 | Validation MAE |
|---|---|
| LinearRegression | _노트북 실행 후 기입_ |
| DecisionTree | _노트북 실행 후 기입_ |
| RandomForest | _노트북 실행 후 기입_ |
| HistGradientBoosting (튜닝) | _노트북 실행 후 기입_ |

## 분석 포인트

- **train/test 분포 비교**: `Elevation`은 train 범위가 약 7.5~10.2인데 test는 최대 약 288까지 분포 → 분포 이동(distribution shift) 발견
  - 선형 모델은 범위 밖의 값을 외삽해 예측이 크게 틀어질 수 있음 → 트리 계열 모델 선택
  - Elevation을 뺀 모델과 성능을 비교해 이 피처에 대한 의존도 확인
- **전처리**: Target 결측 1행 제거, `MC`는 중앙값, `Inhibit`은 최빈값 대체, `Inhibit`·`E_Status` One-Hot Encoding (test 컬럼은 train 기준으로 맞춤)
- **튜닝**: 10만 건이라 빠른 HistGradientBoosting + RandomizedSearchCV (`neg_mean_absolute_error`: 0에 가까울수록 좋음)
- **해석**: Permutation Importance로 MAE에 영향을 크게 주는 Feature 확인
