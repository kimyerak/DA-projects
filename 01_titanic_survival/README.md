# 🚢 Titanic 생존자 예측

승객 정보로 생존 여부를 예측하는 이진 분류 프로젝트입니다. → [노트북 보기](titanic_survival.ipynb)

- **데이터**: [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data) (train 891 / test 418)
- **평가 지표**: Accuracy
- **모델**: LogisticRegression, DecisionTree, RandomForest, GradientBoosting → RandomForest + GridSearchCV

## 결과

| 피처 조합 (RandomForest) | 5-Fold CV Accuracy |
|---|---|
| 기본 파생 변수 14개 | _노트북 실행 후 기입_ |
| + `Family_Survival` (처음 시도) | _노트북 실행 후 기입_ |
| + `WomenChild_GroupSurvRate` (최종) | _노트북 실행 후 기입_ |

## 피처 엔지니어링

원본 변수에서 예측에 유용한 정보를 추출하거나 조합해 **파생 변수 9개**를 만들고, 불필요한 원본 컬럼은 제거했습니다.

### 1. 파생 변수

| 파생 변수 | 원본 | 생성 방법 | 목적 |
|---|---|---|---|
| `Title` | Name | 이름에서 호칭 추출 (Mr, Mrs, Miss, Master, 그 외는 Rare) | 성별·나이·사회적 지위 정보를 함께 반영 |
| `Age_missing` | Age | Age 결측 여부 (1 = 결측) | 결측 대체 후에도 "결측이었다"는 정보 보존 |
| `HasCabin` | Cabin | 객실 번호 기록 유무 (1 = 있음) | Cabin 결측 77% → 값 대신 유무를 활용, 상위 등급과 연관 |
| `Deck` | Cabin | 객실 번호 첫 글자 (A~G, 없으면 U) | 객실 위치(층) 정보 |
| `FamilySize` | SibSp, Parch | SibSp + Parch + 1 (본인 포함) | 동반 가족 규모 (혼자 / 소가족 / 대가족 생존률 차이) |
| `TicketCnt` | Ticket | 같은 티켓 번호를 공유하는 인원 (train+test 기준) | 가족 외 일행까지 포함한 그룹 크기 |
| `FarePerPerson` | Fare, TicketCnt | Fare ÷ TicketCnt | Fare는 티켓 총액이 일행 모두에게 기록됨 → 1인당 금액으로 보정 |
| `IsWomanOrChild` | Sex, Title | 여성이거나 남자아이(Master)면 1 | "여성과 아이 먼저" 구조 반영 (성인 남성과 구분) |
| `WomenChild_GroupSurvRate` | Name, Ticket, Pclass, Fare, Embarked, Survived | 같은 여성·아이 그룹에서 **본인을 제외한 train 그룹원**의 생존률 (정보 없으면 0.5) | 생존한 남자아이, 사망한 여성처럼 성별만으로 구분하기 어려운 경우 보완 |

### 2. 여성·아이 그룹 생존 피처

- **아이디어**: 가족·일행은 함께 살거나 함께 사망하는 경향이 강함. 가족이 train/test에 나뉘어 있으므로, train에 공개된 가족의 생존 정보로 test 승객의 생존을 추정할 수 있음
- **그룹 정의**: 성 + 등급 + 티켓(마지막 자리 제외) + 운임 + 항구가 같은 **여성·아이**를 한 그룹으로 묶음 (성이 다르더라도 같은 티켓이면 합류)
- **성인 남성 제외 이유**: 성인 남성은 가족의 생존과 관계없이 대부분 사망 → 그룹에 포함하면 신호가 흐려짐
- **처음 시도한 방식과 비교**: 처음에는 성인 남성까지 포함한 `Family_Survival`을 썼지만, 위의 이유로 잡음이 많아 이 피처로 교체
- **누수 방지**: 본인의 생존 여부와 test 승객의 정답은 사용하지 않음

### 3. 결측치 처리

| 변수 | 결측 | 처리 |
|---|---|---|
| Age | train 177 / test 86 | Title별 중앙값으로 대체 (train 기준) |
| Embarked | train 2 | 최빈값 `S`로 대체 |
| Fare | test 1 | Pclass + Embarked 그룹 중앙값으로 대체 (train 기준) |
| Cabin | train 687 / test 327 | 직접 대체하지 않고 `HasCabin`, `Deck`으로 변환 |

※ 대체값은 모두 **train에서만 계산**해 test에 적용 (데이터 누수 방지)

### 4. 이상치 처리
- **Age, SibSp, Parch**: 통계적 이상치(IQR)이지만 실제 값이므로 유지
- **Fare**: 최댓값 512는 4인 공유 티켓의 총액 → `FarePerPerson`으로 변환해 완화 (1인당 약 128)
- 데이터가 적고(891행) test에도 비슷한 극단값이 있어 **행 제거는 하지 않음**

### 5. 제거한 컬럼
- `PassengerId`: 식별자 (제출용으로 별도 보관)
- `Name`, `Ticket`, `Cabin`: 필요한 정보를 파생 변수로 추출한 후 제거
- `Fare`: `FarePerPerson`으로 대체

### 6. 최종 Feature (15개)
`Pclass`, `Sex`, `Age`, `Age_missing`, `SibSp`, `Parch`, `FamilySize`, `FarePerPerson`, `TicketCnt`, `Embarked`, `Title`, `HasCabin`, `Deck`, `IsWomanOrChild`, `WomenChild_GroupSurvRate`
