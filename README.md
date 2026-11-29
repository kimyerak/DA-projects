# 📊 Data Analyst 양성과정 프로젝트

Data Analyst 양성과정(2026.11)에서 배운 데이터 분석·머신러닝 내용을 실제 데이터에 적용한 프로젝트 모음입니다.
각 프로젝트는 **EDA → 전처리·피처 엔지니어링 → 모델 비교 → 하이퍼파라미터 튜닝 → 예측** 순서로 진행했습니다.

## 프로젝트

| # | 프로젝트 | 유형 | 평가 지표 | 핵심 내용 |
|---|---|---|---|---|
| 01 | [Titanic 생존자 예측](01_titanic_survival) | 분류 | Accuracy | 파생 변수 9개, 여성·아이 그룹 생존 피처, train 기준 결측 대체 |
| 02 | [모빌리티 탑승자 심박수 예측](02_mobility_hr_prediction) | 회귀 | MAE | 주행 데이터 10만 건, train/test 분포 이동 탐지, HistGradientBoosting 튜닝 |
| 03 | [Bike Sharing 수요 예측](03_bike_sharing_demand) | 회귀 | RMSLE | datetime 파생 변수, 데이터 누수 제거, `log1p` 타깃으로 RMSLE 최적화 |
| 04 | [Boston 집값 예측](04_boston_housing) | 회귀 | RMSE, R² | 선형·규제·트리 앙상블 비교, 회귀 계수 해석 |

## 배운 내용

- **데이터 처리**: NumPy(ndarray, 인덱싱, Boolean Indexing), Pandas(DataFrame 조회, `loc`/`iloc`, 결측치·중복 처리)
- **시각화**: Matplotlib, Seaborn (분포, 박스플롯, 산점도, 히트맵, subplots)
- **머신러닝**: scikit-learn 분류·회귀 모델, Scaling, One-Hot Encoding, K-Fold 교차검증, GridSearchCV / RandomizedSearchCV
- **생성형 AI 활용**: 프롬프트 작성, AI와 함께 하는 분석·오류 해결

📚 머신러닝 정리 노트 → [docs](docs)
[01. 전처리 & 피처 엔지니어링](docs/01_preprocessing.md) · [02. 모델 설계 & 튜닝](docs/02_model_design.md) · [03. 모델 평가](docs/03_model_evaluation.md)

## 기술 스택

`Python` `NumPy` `Pandas` `Matplotlib` `Seaborn` `scikit-learn` `Jupyter`

## 실행 방법

```bash
pip install -r requirements.txt
```

1. 각 프로젝트 폴더의 `data/README.md`를 보고 데이터를 `data/` 폴더에 넣습니다. (원본 데이터는 저장소에 포함하지 않았습니다.)
2. 프로젝트 폴더에서 노트북을 실행합니다. 제출 파일은 `output/` 폴더에 저장됩니다.

## 폴더 구조

```
├── 01_titanic_survival/
│   ├── README.md
│   ├── titanic_survival.ipynb
│   └── data/README.md        # 데이터 출처 (CSV는 미포함)
├── 02_mobility_hr_prediction/
├── 03_bike_sharing_demand/
├── 04_boston_housing/
├── docs/                     # 머신러닝 정리 노트
│   ├── README.md
│   ├── 01_preprocessing.md
│   ├── 02_model_design.md
│   └── 03_model_evaluation.md
└── requirements.txt
```
