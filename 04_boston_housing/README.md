# 🏠 Boston 집값 예측

주택 특성으로 보스턴 지역 주택 가격 중앙값을 예측하는 회귀 프로젝트입니다. → [노트북 보기](boston_housing.ipynb)

- **데이터**: Boston Housing (Harrison & Rubinfeld, 1978) — 506건, 13개 Feature
- **평가 지표**: RMSE, R²
- **모델**: LinearRegression, Ridge, Lasso, DecisionTree, RandomForest, GradientBoosting → RandomForest + GridSearchCV

## 결과

| 모델 | Test RMSE | Test R² |
|---|---|---|
| LinearRegression | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |
| GradientBoosting | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |
| RandomForest (튜닝) | _노트북 실행 후 기입_ | _노트북 실행 후 기입_ |

## 분석 포인트

- **EDA**: `RM`(방 개수)은 강한 양의 상관, `LSTAT`(저소득층 비율)은 강한 음의 상관이면서 곡선 관계
- **선형 vs 트리**: 트리 앙상블은 곡선 관계를 잘 잡고, 선형 모델은 표준화 계수로 각 Feature의 영향을 설명할 수 있음
- **규제**: Ridge(L2)와 Lasso(L1)로 다중공선성(`RAD`–`TAX`) 영향과 변수 선택 효과 확인
- **데이터 윤리**: `B` 컬럼은 인종 비율로 만든 변수라 제외 (scikit-learn 1.2에서도 이 데이터셋이 제거됨)
- **한계**: `PRICE=50`은 원본 데이터의 상한값이라 고가 주택 구간에서 오차가 커질 수 있음
