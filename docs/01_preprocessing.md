# 🧹 01. 전처리 & 피처 엔지니어링

> ✅ 수업에서 다룬 내용 · ➕ 추가로 정리한 내용

모델은 숫자만 이해하고, 결측치가 있으면 대부분 학습할 수 없다. 전처리는 **데이터를 모델이 학습할 수 있는 형태로 바꾸면서, 정보는 최대한 살리는 과정**이다.

## 0. 핵심 원칙: fit은 train에만

| 원칙 | 설명 |
|---|---|
| **기준값은 train에서만 계산** | 평균·중앙값·최빈값, 스케일러의 평균·최솟값 등은 train으로만 구한다 → test 정보가 학습에 새면(누수) 점수가 부풀려짐 |
| **train/test에 같은 처리** | 같은 함수나 `Pipeline`으로 묶어서 빠뜨리지 않기 ([Bike](../03_bike_sharing_demand)에서 test에 파생 변수를 빠뜨려 `KeyError` 발생) |
| **행 삭제는 train에서만** | 중복·이상치 행 제거는 train에서만, test는 모든 행을 예측해야 함 |

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)   # train : 기준(최솟값·최댓값) 설정 + 변환
X_test_scaled = scaler.transform(X_test)         # test  : train 기준으로 변환만
# scaler.fit_transform(X_test) ❌ → train과 test가 서로 다른 기준으로 변환됨
```

## 1. 중복값 ✅

- `df.duplicated().sum()`으로 확인 → `df.drop_duplicates()`로 제거 (**train만**)
- 같은 행이 여러 번 있으면 모델이 그 패턴을 과하게 학습함

## 2. 결측치

| 방법 | 코드 | 언제 쓰나 | 예시 |
|---|---|---|---|
| ✅ 확인 | `df.isna().sum()` | 항상 먼저 | – |
| ✅ 행 삭제 | `df.dropna(subset=[...])` | 결측이 극히 적거나 **Target이 결측**일 때 | [HR](../02_mobility_hr_prediction) Target 결측 1행 |
| ✅ 대표값 대체 | `fillna(median / mean / mode()[0])` | 결측이 적고 분포가 단순할 때 (치우친 분포는 중앙값) | HR `MC` 중앙값, Titanic `Embarked` 최빈값 |
| ✅ 그룹별 대체 | `groupby(...).transform('median')` | 다른 변수로 값을 추정할 수 있을 때 | Titanic Title별 `Age`, Pclass+Embarked별 `Fare` |
| ✅ 정보로 변환 | `notna().astype(int)` | 결측 비율이 높아 값 자체를 쓰기 어려울 때 | Titanic `Cabin` → `HasCabin`, `Deck` |
| ✅ 결측 플래그 | `df['X_missing'] = df['X'].isna().astype(int)` | "결측이었다"는 사실 자체가 정보일 때 | Titanic `Age_missing` |
| ➕ 보간 | `interpolate(method='linear' / 'time')`, `ffill()`, `bfill()` | **시계열·순서가 있는 데이터** (센서, 주가 등) | 앞뒤 시점 값으로 채움 |
| ➕ sklearn Imputer | `SimpleImputer`, `KNNImputer` | `Pipeline`에 넣어 CV fold마다 train 기준으로 대체할 때 | – |

- **잘못된 값도 결측으로 취급**: 현실적으로 불가능한 값은 `NaN`으로 바꾼 뒤 대체 (Bike `humidity=0` → 같은 달 중앙값)
- **보간 주의**: 행 순서가 시간 순서일 때만 의미 있음 → 무작위로 섞인 데이터에는 쓰지 않음

## 3. 이상치

**탐지**
- ✅ 시각화: `boxplot`, `histplot`으로 분포 확인
- ✅ IQR: Q1 − 1.5×IQR 미만 또는 Q3 + 1.5×IQR 초과
- ➕ Z-score: 평균에서 표준편차 3배 이상 떨어진 값

**처리** (통계적 이상치 ≠ 잘못된 값)

| 판단 | 처리 | 예시 |
|---|---|---|
| 실제로 가능한 값 | **유지** | Titanic `Age`, `SibSp`, `Parch` |
| 의미가 다르게 기록된 값 | **변환** | Titanic `Fare`(티켓 총액) → `FarePerPerson` |
| 분포가 한쪽으로 치우침 | **로그 변환** `np.log1p` | Bike `count` |
| 극단값이 모델을 흔듦 | ➕ **클리핑** `clip(lower, upper)` | 상·하위 1% 값으로 자르기 |
| 측정 오류 | **결측 처리 후 대체** | Bike `humidity=0` |
| 데이터가 많고 명백한 오류 | train에서 **행 제거** | – |

- 이상치를 기계적으로 지우지 않기: test에도 비슷한 값이 있다면 학습에서 빼는 게 오히려 손해
- 데이터 의미를 알 수 없을 때(SOH의 `V0~V7`)는 분포 모양만 보고 지우지 않음

## 4. 인코딩 (범주형 → 숫자)

| 방법 | 코드 | 특징 | 언제 쓰나 |
|---|---|---|---|
| ✅ One-Hot | `pd.get_dummies(df, columns=[...])` | 범주마다 0/1 컬럼 생성, 크기 의미 없음 | **순서 없는 범주** (Sex, Embarked, Inhibit) |
| ✅ 이진 매핑 | `map({'male': 0, 'female': 1})` | 범주가 2개면 컬럼 하나로 충분 | 성별, 예/아니오 |
| ✅ Label Encoding | `LabelEncoder` | 범주를 0, 1, 2…로 → **크기 의미가 생김** | 선형 모델에는 쓰지 않기, 트리 모델은 비교적 괜찮음 |
| ➕ Ordinal Encoding | `map({'S': 0, 'M': 1, 'L': 2})`, `OrdinalEncoder` | 순서를 직접 지정 | **순서 있는 범주** (등급, 사이즈) |
| ➕ sklearn OneHotEncoder | `OneHotEncoder(handle_unknown='ignore')` | test에만 있는 범주를 자동 처리, Pipeline 사용 가능 | 실무 파이프라인 |
| ➕ Target Encoding | 범주별 Target 평균 | 범주가 매우 많을 때 | **누수 위험** → fold 안에서만 계산 |

- **컬럼 맞추기**: `get_dummies`를 train/test 따로 하면 컬럼이 달라질 수 있음 → `X_test.reindex(columns=X_train.columns, fill_value=0)` (HR)
- **희귀 범주 합치기**: 몇 건뿐인 범주는 학습이 어려움 → 비슷한 범주로 합침 (Titanic Title → `Rare`, Bike `weather 4 → 3`)
- **숫자처럼 보이는 범주**: `E_Status`(엔진 상태 0~4)처럼 숫자 코드지만 크기 의미가 없으면 One-Hot 고려

## 5. 스케일링 (양적 변수의 범위 맞추기)

| 방법 | 변환 | 특징 |
|---|---|---|
| ✅ StandardScaler | (x − 평균) / 표준편차 → 평균 0, 분산 1 | 가장 많이 씀 |
| ✅ MinMaxScaler | (x − 최솟값) / (최댓값 − 최솟값) → 0~1 | 범위가 정해진 데이터, 이상치에 민감 |
| ➕ RobustScaler | (x − 중앙값) / IQR | **이상치가 많을 때** |

**스케일링이 필요한 모델 vs 필요 없는 모델** — 데이터 분포보다 **알고리즘 특성**이 더 중요

| 필요함 | 이유 | 필요 없음 | 이유 |
|---|---|---|---|
| KNN | 거리 계산 → 범위가 큰 변수가 지배 | Decision Tree | 변수별 분할 기준만 사용 |
| SVM | 거리·마진 기반 | RandomForest, ExtraTrees | 트리 기반 |
| Ridge, Lasso, Logistic(규제) | 규제가 계수 크기에 걸림 | XGBoost, LightGBM, GBM | 트리 기반 |
| PCA | 분산 기반 | – | – |

- test에 train 범위 밖의 값이 있으면 MinMax 결과가 0~1을 벗어남 (정상 동작이지만, 분포 이동 신호일 수 있음)

## 6. 피처 엔지니어링

| 기법 | 예시 |
|---|---|
| ✅ 날짜·시간 분해 | `datetime` → `year`, `month`, `hour`, `dayofweek` (Bike) |
| ✅ 문자열에서 추출 | `Name` → `Title`, `Cabin` → `Deck` (Titanic) |
| ✅ 변수 조합 | `FamilySize = SibSp + Parch + 1` |
| ✅ 비율·단위 보정 | `FarePerPerson = Fare / TicketCnt` |
| ✅ 그룹 통계 | `TicketCnt`(같은 티켓 인원), `WomenChild_GroupSurvRate`(그룹 생존률) |
| ✅ 타깃 변환 | `np.log1p(count)` → 예측 후 `np.expm1` (Bike) |
| ➕ 차원 축소 | PCA: 상관 높은 변수들을 소수의 주성분으로 압축 (스케일링 먼저) |
| ➕ 다항 피처 | `PolynomialFeatures`: 선형 모델에 곡선·상호작용 추가 (Boston `LSTAT²`) |
| ➕ 피처 선택 | Lasso 계수, Feature Importance, `SelectKBest`로 불필요한 변수 제거 |
| ✅ 누수 피처 제거 | 정답을 담은 변수 제외 (Bike `casual`, `registered`) |

## 7. 클래스 불균형 (분류)

| 방법 | 내용 |
|---|---|
| ✅ 오버샘플링 | 적은 클래스를 중복 추출해 늘림 (`groupby('Class').sample(n, replace=True)`) |
| ➕ 언더샘플링 | 많은 클래스를 줄임 (정보 손실 주의) |
| ➕ SMOTE | 적은 클래스 샘플 사이를 보간해 새 샘플 생성 (`imblearn`) |
| ➕ `class_weight='balanced'` | 데이터는 그대로, 적은 클래스의 오차에 가중치 |

- **샘플링은 분할한 후 학습 데이터에만**: 먼저 오버샘플링하고 나누면 같은 행이 학습과 검증 양쪽에 들어가 검증 점수가 부풀려짐
- 불균형이 크면 Accuracy 대신 F1, ROC-AUC로 평가 → [03. 모델 평가](03_model_evaluation.md)

## 8. Pipeline으로 묶기 ➕

전처리와 모델을 하나로 묶으면 **CV fold마다 train 기준으로 전처리**되어 누수가 자동으로 막힌다.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

num_cols = ['Age', 'FarePerPerson', 'FamilySize']
cat_cols = ['Sex', 'Embarked', 'Title']

preprocess = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), num_cols),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_cols),
])
model = Pipeline([('prep', preprocess), ('clf', LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)   # cross_val_score(model, ...)에 그대로 넣어도 누수 없음
```
