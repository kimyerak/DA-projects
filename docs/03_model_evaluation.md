# 📏 03. 모델 평가

> ✅ 수업에서 다룬 내용 · ➕ 추가로 정리한 내용

모델 평가는 **평가 지표**(점수를 무엇으로 재는가)와 **검증 방법**(점수를 어떻게 공정하게 재는가)으로 나눠 볼 수 있다.

## 1. 분류 평가 지표

| 지표 | 의미 | 언제 쓰나 |
|---|---|---|
| ✅ **Accuracy** (정확도) | 전체 중 맞힌 비율 | 클래스 비율이 비슷할 때 ([Titanic](../01_titanic_survival), SOH) |
| ✅ **Confusion Matrix** (오차 행렬) | TP·FP·FN·TN 개수표 | 어느 쪽으로 틀리는지 볼 때 |
| ✅ **Precision** (정밀도) | 양성으로 예측한 것 중 실제 양성 비율 = TP / (TP + FP) | 거짓 경보가 비쌀 때 (스팸 필터) |
| ✅ **Recall** (재현율) | 실제 양성 중 맞힌 비율 = TP / (TP + FN) | 놓치면 안 될 때 (질병, 불량 탐지) |
| ✅ **F1-score** | Precision과 Recall의 조화평균 | 클래스 불균형이 있을 때 |
| ✅ **ROC-AUC** | 임계값을 바꿔 가며 그린 ROC 곡선의 아래 면적 (0.5 = 무작위, 1 = 완벽) | 임계값과 무관하게 **순위를 잘 매기는지** 볼 때, 불균형 데이터 |

```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

print(confusion_matrix(y_val, pred))
print(classification_report(y_val, pred))              # ➕ 클래스별 precision·recall·f1 한 번에
roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])  # AUC는 예측 클래스가 아니라 '확률'로 계산
```

- **Precision ↔ Recall 트레이드오프**: 분류 임계값(기본 0.5)을 낮추면 Recall ↑, Precision ↓
- ➕ **다중 분류**(SOH Class 0~4): `f1_score(..., average='macro')`(클래스별 평균) / `'weighted'`(건수 가중), `roc_auc_score(..., multi_class='ovr')`
- **Accuracy의 함정**: 생존률 38%인 Titanic에서 "전원 사망"이라고만 찍어도 62%, SOH에서 가장 많은 Class만 찍어도 약 26% → 항상 **기준선(baseline)과 비교**

## 2. 회귀 평가 지표

| 지표 | 식 (직관) | 특징 | 프로젝트 |
|---|---|---|---|
| ✅ **MAE** | 평균 \|실제 − 예측\| | 타깃과 같은 단위로 해석 가능 ("평균 2.5 bpm 틀림"), 이상치에 덜 민감 | [HR](../02_mobility_hr_prediction) |
| ✅ **MSE** | 평균 (실제 − 예측)² | 큰 오차에 벌점이 큼, 단위가 제곱이라 해석은 어려움 | – |
| ✅ **RMSE** | √MSE | MSE를 원래 단위로 되돌린 값, 큰 오차에 민감 | [Boston](../04_boston_housing) |
| ✅ **MSLE / RMSLE** | log1p 값 기준 MSE / RMSE | "몇 배 틀렸나"를 잼, 과소 예측에 벌점이 더 큼 | [Bike](../03_bike_sharing_demand) |
| ✅ **R²** (결정계수) | 1 − (모델 오차 / 평균으로 찍었을 때 오차) | 1에 가까울수록 좋음, 0이면 평균으로 찍은 수준, 음수면 그보다도 나쁨 | [Boston](../04_boston_housing) |

```python
from sklearn.metrics import (mean_absolute_error, mean_squared_error, root_mean_squared_error,
                             root_mean_squared_log_error, r2_score)   # root_* 함수는 sklearn 1.4 이상
```

- **지표에 맞춰 학습하기**: 평가 지표가 RMSLE라면 타깃을 `np.log1p(y)`로 바꿔 RMSE로 학습 → RMSLE를 직접 최적화하는 셈, 예측 후 `np.expm1`로 복원
- **MAE vs RMSE**: 큰 오차 몇 개가 특히 치명적이면 RMSE, 모든 오차를 같은 무게로 보려면 MAE

## 3. 검증 방법

| 방법 | 내용 | 프로젝트 |
|---|---|---|
| ✅ **Train / Validation 분할** | `train_test_split`으로 일부를 떼어 평가 | HR (10만 건이라 1회 분할로 충분), Bike |
| ✅ **K-Fold 교차검증** | 데이터를 K개로 나눠 K번 학습·평가한 뒤 평균 | Boston (506건이라 분할 운의 영향이 큼) |
| ✅ **Stratified K-Fold** | 각 fold의 클래스 비율을 원본과 같게 유지 | Titanic (분류) |
| ➕ **TimeSeriesSplit** | 과거로 학습하고 미래로 검증 (순서 유지) | 시계열 데이터 (미래 정보 누수 방지) |
| ➕ **GroupKFold** | 같은 그룹(사람, 가족 등)이 학습·검증에 나뉘지 않게 분할 | 같은 대상의 데이터가 여러 행일 때 |

하이퍼파라미터 튜닝(GridSearchCV, RandomizedSearchCV)은 → [02. 모델 설계 & 튜닝](02_model_design.md#6-하이퍼파라미터-튜닝)

- **`neg_` 지표**: sklearn은 "클수록 좋다"로 통일하려고 오차 지표에 음수를 붙인다 → `neg_mean_absolute_error`는 **0에 가까울수록 좋음**, 실제 오차는 `-search.best_score_`
- 자주 쓰는 `scoring`: `'accuracy'`, `'f1'`, `'f1_macro'`, `'roc_auc'`, `'r2'`, `'neg_mean_absolute_error'`, `'neg_root_mean_squared_error'`
- **CV 점수는 평균과 표준편차를 함께 본다**: 표준편차가 크면 결과가 데이터 분할에 따라 불안정하다는 뜻

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
print(scores.mean(), scores.std())
```

## 4. 평가를 망치는 함정

| 함정 | 예시 | 대응 |
|---|---|---|
| **데이터 누수** | Bike의 `casual + registered = count` | 정답을 담은 피처는 제거 |
| **전처리 누수** | 결측 대체값·스케일링 기준에 test 값 사용 | 대체값은 train에서만 계산, 스케일러는 `Pipeline` 안에 넣기 → [01. 전처리](01_preprocessing.md#0-핵심-원칙-fit은-train에만) |
| **샘플링 누수** | 오버샘플링 후 분할 → 같은 행이 학습·검증 양쪽에 | 분할한 뒤 학습 데이터에만 샘플링 |
| **타깃 기반 피처의 낙관적 CV** | Titanic `WomenChild_GroupSurvRate` | CV 점수가 조금 부풀 수 있음을 인지, 실제 성능은 제출 점수로 확인 |
| **분포 이동** | HR test의 `Elevation`이 train 범위를 벗어남 | 검증 점수가 test 성능을 보장하지 않음 → train/test 분포 비교, 피처 제외 실험 |
| **과적합** | train 점수만 높고 검증 점수는 낮음 | train·검증 점수 비교, `max_depth`·`min_samples_leaf` 등으로 규제 |

## 5. 모델 해석

| 방법 | 내용 | 프로젝트 |
|---|---|---|
| ✅ **Feature Importance** | 트리 모델에서 분할에 많이 쓰인 피처 (`feature_importances_`) | Titanic, Boston |
| ➕ **Permutation Importance** | 피처를 섞었을 때 점수가 얼마나 나빠지는지 (모델 종류와 무관) | HR |
| ✅ **회귀 계수** | 선형 모델에서 영향의 방향(+/−)과 크기, 표준화하면 피처끼리 비교 가능 / Lasso는 계수를 0으로 만들어 변수 선택 | Boston |
| ➕ **SHAP** | 예측 하나하나에 각 피처가 얼마나 기여했는지 분해 | – |
| ✅ **잔차·예측 그래프** | 실제 vs 예측 산점도, 시간대별 예측 비교로 어디서 틀리는지 확인 | HR, Bike, Boston |
