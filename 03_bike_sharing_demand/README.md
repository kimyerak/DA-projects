# 🚲 Bike Sharing 수요 예측

날짜·시간과 날씨 정보로 시간당 자전거 대여 수를 예측하는 회귀 프로젝트입니다. → [노트북 보기](bike_sharing_demand.ipynb)

- **데이터**: [Kaggle Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand/data)를 교육용으로 나눈 버전 (train 7,620 / test 3,266)
- **평가 지표**: RMSLE
- **모델**: LinearRegression, RandomForest, HistGradientBoosting (원래 타깃 vs `log1p` 타깃) → HistGradientBoosting + RandomizedSearchCV

## 결과

| 모델 | RMSLE (`count`) | RMSLE (`log1p(count)`) |
|---|---|---|
| LinearRegression | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |
| RandomForest | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |
| HistGradientBoosting | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |

## 분석 포인트

- **datetime 파생 변수**: `year`, `month`, `hour`, `dayofweek` → 근무일 출퇴근 피크, 연도별 성장 반영
- **train/test 동일 전처리**: 처음에 `test`에 파생 변수를 빠뜨려 `KeyError`가 발생함 → 전처리를 함수로 묶어 두 데이터에 똑같이 적용
- **이상값 처리**: `weather=4`(몇 건뿐)는 3으로 합침, `humidity=0`(측정 오류)은 같은 달 중앙값으로 대체 (train 기준)
- **데이터 누수 제거**: `casual + registered = count`이고 test에 없는 값이라 Feature에서 제외
- **RMSLE 최적화**: 오차를 "몇 개 차이"가 아니라 "몇 배 차이"로 재는 지표 → 타깃을 `log1p(count)`로 바꿔 학습하고 `expm1`로 복원, 음수 예측은 0으로 자름
