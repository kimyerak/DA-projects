# 🧠 02. 모델 설계 & 튜닝

> ✅ 수업에서 다룬 내용 · ➕ 추가로 정리한 내용

## 0. 모델 한눈에 보기

대부분의 알고리즘은 분류(`~Classifier`)와 회귀(`~Regressor`) 버전이 모두 있다.

| 구분 | 모델 | 분류 | 회귀 |
|---|---|---|---|
| 단일 | ✅ 선형 모델 | `LogisticRegression` | `LinearRegression` |
| 단일 | ✅ 규제 선형 모델 | `LogisticRegression(penalty=...)` | `Ridge`, `Lasso`, ➕ `ElasticNet` |
| 단일 | ✅ KNN | `KNeighborsClassifier` | `KNeighborsRegressor` |
| 단일 | ✅ 결정트리 | `DecisionTreeClassifier` | `DecisionTreeRegressor` |
| 단일 | ➕ SVM | `SVC` | `SVR` |
| 단일 | ➕ Naive Bayes | `GaussianNB` | – |
| 앙상블 · 보팅 | ✅ Voting | `VotingClassifier` | `VotingRegressor` |
| 앙상블 · 배깅 | ✅ Random Forest | `RandomForestClassifier` | `RandomForestRegressor` |
| 앙상블 · 배깅 | ✅ Extra Trees | `ExtraTreesClassifier` | `ExtraTreesRegressor` |
| 앙상블 · 부스팅 | ➕ AdaBoost | `AdaBoostClassifier` | `AdaBoostRegressor` |
| 앙상블 · 부스팅 | ✅ GBM | `GradientBoostingClassifier` | `GradientBoostingRegressor` |
| 앙상블 · 부스팅 | ➕ HistGradientBoosting | `HistGradientBoostingClassifier` | `HistGradientBoostingRegressor` |
| 앙상블 · 부스팅 | ✅ XGBoost | `XGBClassifier` | `XGBRegressor` |
| 앙상블 · 부스팅 | ✅ LightGBM | `LGBMClassifier` | `LGBMRegressor` |
| 앙상블 · 부스팅 | ➕ CatBoost | `CatBoostClassifier` | `CatBoostRegressor` |
| 앙상블 · 스태킹 | ➕ Stacking | `StackingClassifier` | `StackingRegressor` |

- **스케일링**: KNN·SVM은 **필수**, 규제 선형 모델은 필요, **트리 기반 모델(결정트리, 배깅, 부스팅)은 불필요** → 자세한 내용은 [01. 전처리](01_preprocessing.md#5-스케일링-양적-변수의-범위-맞추기)
- XGBoost, LightGBM, CatBoost는 scikit-learn이 아닌 별도 라이브러리이지만 사용법(`fit` / `predict`)은 같다.

## 1. scikit-learn 학습 흐름 ✅

```python
from sklearn.ensemble import RandomForestClassifier   # 1) 알고리즘 import

model = RandomForestClassifier(random_state=42)        # 2) 객체(estimator) 생성 + 하이퍼파라미터 설정
model.fit(X_train, y_train)                            # 3) 학습
pred = model.predict(X_val)                            # 4) 예측 (분류 확률은 predict_proba)
```

- `random_state` 고정: 무작위 요소(분할 후보 변수 검사 순서, 샘플링 등)를 고정해 **같은 결과를 재현**

## 2. 단일 모델

### 선형 모델 ✅
- **선형회귀**: y = w₁x₁ + w₂x₂ + … + b, 오차 제곱합이 최소가 되는 계수 학습
- **로지스틱 회귀**: 선형식 결과를 시그모이드로 0~1 확률로 바꿔 분류 (이름은 회귀지만 **분류 모델**)
- 장점: 빠르고, **계수로 영향 방향·크기를 설명**할 수 있음 / 단점: 곡선 관계, 상호작용을 직접 표현하지 못함

### 규제 선형 모델 ✅
학습 데이터에만 지나치게 맞춰지는 **과적합**을 줄이려고 계수가 너무 커지지 않게 **벌점(규제)** 을 준다.

| 모델 | 규제 | 효과 |
|---|---|---|
| **Ridge** | L2 (계수 제곱합) | 모든 계수를 조금씩 줄임 → 한 피처에 크게 휘둘리지 않음, 다중공선성에 강함 |
| **Lasso** | L1 (계수 절댓값 합) | 중요하지 않은 피처의 계수를 **0으로** → 피처 선택 효과 |
| ➕ **ElasticNet** | L1 + L2 | 둘의 절충 (`l1_ratio`로 비율 조절) |

- `alpha`가 클수록 규제가 강해짐 (LogisticRegression은 반대로 `C`가 **작을수록** 강함)

### KNN (K-Nearest Neighbors) ✅
- 가장 가까운 K개 이웃을 보고 **다수결(분류) / 평균(회귀)** 으로 예측
- 학습이 사실상 없고 예측할 때 거리를 계산 → 데이터가 많으면 예측이 느림
- **K 선택이 중요**: K가 작으면 과적합, 크면 과소적합 / 거리 기반이라 **스케일링 필수**

### 결정트리 (Decision Tree) ✅
- "기온 > 20?" 같은 질문으로 데이터를 반복해서 나눔 (분류: 지니·엔트로피, 회귀: MSE를 가장 줄이는 분할)
- 장점: 해석이 쉬움, 스케일링 불필요, 비선형 관계 표현 / 단점: **혼자서는 과적합이 심함** → 앙상블의 재료
- 트리 규제: `max_depth`, `min_samples_split`, `min_samples_leaf`

### ➕ SVM (Support Vector Machine)
- 클래스 사이의 **마진(여유 폭)을 최대화**하는 경계를 찾음, 커널(`rbf` 등)로 비선형 경계도 가능
- 중소규모 데이터에서 강하지만 데이터가 많으면 매우 느림, **스케일링 필수**

### ➕ Naive Bayes
- 피처들이 서로 독립이라고 가정하고 베이즈 정리로 확률 계산
- 매우 빠르고 텍스트 분류(스팸 필터)의 기본 모델

## 3. 앙상블 모델 ✅

여러 모델을 합쳐 성능을 높이는 방법 (집단지성). **서로 다르게 틀리는 모델**을 합쳐야 효과가 있다.

```
Voting   : 서로 다른 모델 여러 개 ──→ 투표(분류) / 평균(회귀)
Bagging  : 같은 트리 여러 개를 다른 샘플로 병렬 학습 ──→ 투표 / 평균
Boosting : 트리를 하나씩 순차적으로 추가, 앞 트리의 오차를 다음 트리가 보완
Stacking : 여러 모델의 예측값을 다시 입력으로 받는 메타 모델 ➕
```

### Voting ✅
- 예: 로지스틱 회귀 + KNN, ExtraTrees : KNN = 4 : 1 가중 평균 (`weights=[4, 1]`)
- `voting='hard'`(다수결) / `'soft'`(확률 평균, 보통 더 좋음)
- 한계: 사람이 서로 다른 모델을 직접 골라야 하고, 잘 만든 모델끼리는 예측이 비슷해 이득이 작음, 모델마다 따로 튜닝 필요

### Bagging (Bootstrap Aggregation) ✅
- **Bootstrap**(중복 허용 무작위 추출)으로 만든 서로 다른 샘플로 트리를 각각 학습 → 결과를 **집계(Aggregation)**
- 트리 여러 개의 평균이라 **분산(과적합)이 줄어듦**

| | Random Forest | Extra Trees |
|---|---|---|
| 학습 데이터 | 부트스트랩 샘플 (`bootstrap=True`) | 원본 전체 (`bootstrap=False`) |
| 분할 기준 | 무작위로 고른 피처 중 **최적 분할** | 분할 기준값도 **무작위** (Extremely Randomized) |
| 특징 | 대표적 배깅 모델, 안정적 | 더 무작위라 분산이 더 작고 **학습이 빠름** |

### Boosting ✅
- 앞 단계까지의 **예측 오차를 다음 트리가 보완**하도록 순차적으로(직렬) 트리를 더함
- 정형(표) 데이터에서 보통 가장 성능이 좋음 / 대신 하이퍼파라미터에 민감하고 과적합 주의

| 모델 | 특징 |
|---|---|
| ➕ AdaBoost | 틀린 샘플에 가중치를 높여 다음 모델이 집중하게 함 (초기 부스팅) |
| ✅ GBM | 잔차(오차)의 기울기 방향으로 트리를 추가, 정확하지만 느림 |
| ➕ HistGradientBoosting | 값을 구간(히스토그램)으로 묶어 빠르게 학습, **결측치를 자체 처리** (scikit-learn 내장) |
| ✅ XGBoost | 규제·병렬 처리를 더한 GBM, 성능과 자원 효율이 좋아 많이 사용 |
| ✅ LightGBM | 잎 중심(leaf-wise) 성장으로 **XGBoost보다 빠름**, 대용량 데이터에 유리 |
| ➕ CatBoost | **범주형 변수를 자체 처리**, 기본값으로도 성능이 좋음 |

### ➕ Stacking
- 여러 모델(1단계)의 예측값을 입력으로 받는 **메타 모델**(2단계, 보통 로지스틱/선형 회귀)을 학습
- 1단계 예측은 교차검증 방식(out-of-fold)으로 만들어야 누수가 없음 → `StackingClassifier`가 자동 처리

## 4. 핵심 하이퍼파라미터

| 모델 | 파라미터 | 의미 | 과적합 ↓ 방향 |
|---|---|---|---|
| Ridge / Lasso | `alpha` | 규제 강도 | ↑ 크게 |
| LogisticRegression | `C` | 규제의 역수 | ↓ 작게 |
| KNN | `n_neighbors` | 이웃 수 K | ↑ 크게 |
| 결정트리 계열 | `max_depth` | 트리 최대 깊이 | ↓ 얕게 |
| | `min_samples_split` | 분할에 필요한 최소 샘플 수 | ↑ 크게 |
| | `min_samples_leaf` | 잎 노드의 최소 샘플 수 | ↑ 크게 |
| RF / ExtraTrees | `n_estimators` | 트리 개수 | 많을수록 안정 (과적합과 무관, 시간만 증가) |
| | `max_features` | 분할마다 고려할 피처 비율 | ↓ 작게 (트리끼리 더 다양해짐) |
| 부스팅 계열 | `learning_rate` | 트리 하나의 반영 비율 | ↓ 작게 (대신 `n_estimators` ↑) |
| | `n_estimators` / `max_iter` | 트리 개수 | 너무 많으면 과적합 → early stopping |
| | `subsample`, `colsample_bytree` | 행·열 샘플링 비율 | ↓ 작게 |
| | `reg_alpha`, `reg_lambda` / `l2_regularization` | L1·L2 규제 | ↑ 크게 |
| LightGBM | `num_leaves` | 잎 개수 (트리 복잡도) | ↓ 작게 |

## 5. 모델 선택 가이드

| 상황 | 추천 |
|---|---|
| 먼저 기준선이 필요할 때 | 선형·로지스틱 회귀, 결정트리 |
| 결과를 **설명**해야 할 때 | 선형 모델(계수), 얕은 결정트리 |
| 정형 데이터에서 **최고 성능** | XGBoost, LightGBM, CatBoost, HistGradientBoosting |
| 튜닝 없이 안정적인 성능 | Random Forest, Extra Trees |
| 데이터가 매우 많을 때 (수십만 건 이상) | LightGBM, HistGradientBoosting (KNN, SVM은 피하기) |
| 범주형 변수가 많을 때 | CatBoost, 또는 One-Hot 후 트리 모델 |
| test에 학습 범위 밖의 값이 있을 때 | 트리 계열 (선형 모델은 외삽 위험) — [HR](../02_mobility_hr_prediction) `Elevation` |
| 모델들의 성능이 비슷하고 예측 패턴이 다를 때 | Voting, Stacking |

**실전 순서** (SOH·Titanic·HR에서 사용한 방식)
1. 기준선 모델(로지스틱/선형, 결정트리)로 시작
2. KNN, 배깅(RF, ExtraTrees), 부스팅(XGBoost, LightGBM)까지 **같은 검증 방식으로 비교**
3. 성능 좋은 1~2개 모델을 하이퍼파라미터 튜닝
4. 최종 모델을 **전체 train으로 다시 학습**한 뒤 test 예측

## 6. 하이퍼파라미터 튜닝

| 방법 | 내용 | 언제 쓰나 |
|---|---|---|
| ✅ **GridSearchCV** | 지정한 모든 조합을 교차검증 | 데이터가 작고 조합이 적을 때 (Titanic, Boston) |
| ✅ **RandomizedSearchCV** | 조합 중 `n_iter`개만 무작위로 시도 | 데이터가 크거나 조합이 많을 때 (HR, Bike) |
| ➕ **Early Stopping** | 검증 점수가 더 나아지지 않으면 트리 추가를 멈춤 | 부스팅 모델의 `n_estimators` 정하기 |
| ➕ **Optuna** (베이지안 최적화) | 이전 결과를 보고 다음 시도할 조합을 똑똑하게 고름 | 탐색 공간이 넓을 때 |

```python
from sklearn.model_selection import GridSearchCV

param_grid = {'max_depth': [5, 7, 9], 'min_samples_leaf': [1, 2, 4]}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid,
                    cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)
best_model = grid.best_estimator_      # 최적 파라미터로 전체 train에 다시 학습된 모델
```

- 튜닝 점수(`best_score_`)는 여러 조합 중 가장 좋은 것을 고른 값이라 **약간 낙관적** → 따로 떼어 둔 검증·test 데이터로 최종 확인
- `scoring` 이름과 `neg_` 지표는 → [03. 모델 평가](03_model_evaluation.md)
