# 📚 머신러닝 정리 노트

Data Analyst 양성과정에서 배운 머신러닝 내용을 **분석 순서대로** 정리했습니다.
각 문서의 ✅는 수업에서 다룬 내용, ➕는 추가로 공부해 정리한 내용입니다.

```
 데이터 로드 & EDA
        │   분포·결측·이상치 확인, train/test 비교
        ▼
 01. 전처리 & 피처 엔지니어링
        │   결측치·이상치, 인코딩, 스케일링, 파생 변수, 불균형, Pipeline
        ▼
 02. 모델 설계 & 튜닝
        │   선형·KNN·트리 → 배깅·부스팅·보팅, 하이퍼파라미터, Grid/Randomized Search
        ▼
 03. 모델 평가
        │   분류·회귀 지표, 교차검증, 누수·과적합 함정, 모델 해석
        ▼
 최종 학습 & 예측
```

| 문서 | 내용 |
|---|---|
| [01. 전처리 & 피처 엔지니어링](01_preprocessing.md) | fit은 train에만, 중복·결측(대체·보간)·이상치, One-Hot·Label 인코딩, Standard·MinMax·Robust 스케일링, 파생 변수, 클래스 불균형, Pipeline |
| [02. 모델 설계 & 튜닝](02_model_design.md) | 선형·규제 회귀, KNN, 결정트리, SVM, Voting, Random Forest·Extra Trees, GBM·XGBoost·LightGBM·CatBoost, Stacking, 하이퍼파라미터 표, 모델 선택 가이드, GridSearchCV·RandomizedSearchCV |
| [03. 모델 평가](03_model_evaluation.md) | Accuracy·Precision·Recall·F1·ROC-AUC, MAE·RMSE·RMSLE·R², K-Fold·Stratified, `neg_` 지표, 누수·분포 이동 함정, Feature·Permutation Importance |

각 개념이 실제로 쓰인 예시는 프로젝트 노트북에서 볼 수 있습니다:
[Titanic](../01_titanic_survival) · [모빌리티 HR](../02_mobility_hr_prediction) · [Bike](../03_bike_sharing_demand) · [Boston](../04_boston_housing)
