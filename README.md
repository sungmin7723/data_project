# 일반음식점 3년 내 폐업 예측

개업 시점에 알 수 있는 정보만으로 일반음식점이 3년 안에 폐업할지 예측하고, 폐업 위험을 키우는 요인을 찾은 프로젝트입니다. 전국을 주 분석으로 하고, 서울만 따로 분석한 결과와 비교했습니다.

> 데이터분석 기말 프로젝트 (2026-2학기) · 개별 프로젝트

## 결과 요약

- 분석 대상: 2010~2023년 전국에서 개업한 일반음식점 **780,589곳** (임시 영업 제외). 이 중 **27.9%**가 3년 안에 폐업
- 최고 모델: **LightGBM, ROC-AUC 0.623** (폐업 클래스 Recall은 로지스틱 회귀가 0.604로 최고)
- **1순위 요인은 면적(중요도 0.497)**: 33㎡ 이하 가게의 3년 내 폐업률은 39.1%로, 116㎡ 초과(21.0%)의 약 1.9배
- **최근 개업일수록, 직전 3년간 주변 폐업이 많은 곳일수록 위험.** 주변 음식점 수 자체는 다른 조건이 같다면 위험을 낮춤
- **역 접근성은 서울에서만 유효**: 서울은 역에 가장 가까운 25%의 폐업률이 29.0%, 가장 먼 25%가 34.8%였지만 전국에서는 방향이 없었음
- **2025년 개업 가게 예측 시연**: 위험 등급 최상위 20%는 최하위 20%보다 지금까지 3.2배 많이 폐업
- **폐업 판정 기간을 1·2·3·5년으로 바꿔도 면적 1위와 영향 방향은 같음.** 면적 효과는 1년 기준에서 가장 큼(작은 가게 폐업률이 큰 가게의 2.8배)
- **2024·2025년 개업 약 10만 곳 중 3만 2천~3만 4천 곳(31~34%)이 3년 내 폐업할 것으로 예측**
- **수요 변수 추가 실험(서울)**: 개업 직전 분기 행정동 음식점 매출을 더해도 ROC-AUC는 0.650 → 0.654로 소폭 상승에 그침

![변수 중요도](results/national/figures/12_feature_importance.png)

### 4가지 경우 비교

| 항목 | 전국 (주 분석) | 전국·임시 영업 포함 | 서울 | 서울·임시 영업 포함 |
|---|---|---|---|---|
| 분석 대상 | 780,589 | 803,500 | 161,091 | 166,199 |
| 3년 내 폐업률 | 27.9% | 29.5% | 32.2% | 33.3% |
| 최고 ROC-AUC (LightGBM) | 0.623 | 0.638 | 0.627 | 0.635 |
| 중요도 1위 | 면적 | 면적 | 면적 | 면적 |
| 최근접 역 거리 순위 | 7위 | 7위 | 4위 | 4위 |

![경우별 변수 중요도](results/comparison/c2_feature_importance_heatmap.png)

## 데이터

| 데이터 | 출처 | 규모 | 수집 방법 |
|---|---|---|---|
| 일반음식점 인허가 | 공공데이터포털 [「행정안전부_식품_일반음식점」](https://www.data.go.kr/data/15045016/fileData.do) | 전국 2,314,247건 | 전체 CSV 파일 + REST API |
| 전철·도시철도역 | 위키백과 [「수도권 전철역 목록」](https://ko.wikipedia.org/wiki/%EC%88%98%EB%8F%84%EA%B6%8C_%EC%A0%84%EC%B2%A0%EC%97%AD_%EB%AA%A9%EB%A1%9D)과 부산·대구·광주·대전 노선 문서 11개 | 역 911개 | 웹 크롤링 (requests + BeautifulSoup) |

- API(1회 100행)로 서울 8개 구 125,601건을 받아 수집 코드를 검증했고, 같은 데이터의 전체 CSV와 구별 건수가 일치해 분석에는 CSV를 썼습니다.
- 원본 CSV(약 700MB)와 DB는 저장소에 없습니다. 위 링크에서 받아 `data/raw/식품_일반음식점.csv`로 저장하세요.

## 분석 방법

- **타깃:** 인허가일로부터 3년(1,095일) 안에 폐업하면 1. 아직 3년이 지나지 않은 가게는 제외
- **임시 영업 제외:** 면적 10㎡ 이하이거나 30일 안에 폐업한 신고(축제 부스·팝업 등). 따라서 모델은 "첫 한 달을 넘긴 가게"의 3년 내 폐업을 예측합니다.
- **변수:** 모두 개업일 당시 알 수 있는 정보만 사용(데이터 누수 방지)

| 변수 | 설명 |
|---|---|
| 업태, 면적, 지역(시도 또는 자치구), 개업 연·월 | 인허가 정보 |
| 500m 내 전체 음식점 수 · 같은 업태 수 · 비율 | 개업일에 영업 중이던 가게만 셈 (BallTree, haversine) |
| 500m 내 직전 3년 폐업 수 | 개업 전 3년 동안 주변에서 폐업한 가게 수 |
| 최근접 역 거리, 500m 내 역 수, 역세권 여부 | 개업일에 이미 개통된 역만 사용 |

- **모델:** 결정트리, 로지스틱 회귀, 랜덤포레스트, XGBoost, LightGBM, Soft Voting
- **검증:** 층화 80:20 분할, 클래스 불균형 보정, GridSearchCV, 5-fold 교차검증, 시간 기반 검증(2020년까지 학습 → 2021~2023년 테스트)

## 폴더 구조

```
├── src/
│   ├── common.py              공통 설정 (경로, 그림, 변수 이름, 모델 입력 행렬)
│   ├── 01_collect.py          API 수집 (서울 구별, 이어받기)
│   ├── 01b_crawl_station.py   위키백과 역 크롤링 + 음식점에 역 변수 결합
│   ├── 01c_load_csv.py        전체 CSV → SQLite
│   ├── 02_preprocess.py       정제 → 좌표 변환 → 타깃 → 경쟁 밀도 변수
│   ├── 03_modeling.py         EDA → K-means → 모델 비교 → 변수 중요도 → 검증
│   ├── 04_predict_2025.py     2025년 개업 가게 예측 시연
│   ├── 05_compare_cases.py    4가지 경우 비교
│   ├── 06_seoul_sales.py      보조 분석: 서울 행정동 매출(수요 변수) 추가 실험
│   ├── 07_forecast_2024_2025.py  2024·2025년 개업 가게 3년 내 폐업 수 예측
│   └── 08_horizon_sensitivity.py 폐업 판정 기간(1·2·3·5년)별 분석
├── data/
│   ├── station.csv            수도권 역 좌표·개업일
│   └── station_regional.csv   지방 도시철도 역 좌표·개업일
├── results/
│   ├── national/              전국 (주 분석)
│   ├── national_with_temp/    전국, 임시 영업 포함
│   ├── seoul/                 서울
│   ├── seoul_with_temp/       서울, 임시 영업 포함
│   ├── comparison/            4가지 경우 비교
│   ├── seoul_sales/           행정동 매출 추가 실험
│   ├── forecast/              2024·2025년 개업 가게 폐업 예측
│   └── horizon/               폐업 판정 기간별 분석
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt

python src/01c_load_csv.py              # 원본 CSV → SQLite
python src/02_preprocess.py             # 정제, 파생 변수 (임시 영업 제외)
python src/01b_crawl_station.py         # 역 크롤링(저장된 CSV가 있으면 재사용) + 역 변수 결합
python src/03_modeling.py               # 전국 분석 → results/national
python src/03_modeling.py --sido 서울특별시 --out seoul
python src/04_predict_2025.py           # 2025년 개업 가게 예측 시연

# 임시 영업 포함 분석
python src/02_preprocess.py --include-temp
python src/01b_crawl_station.py --table restaurant_features_with_temp
python src/03_modeling.py --table restaurant_features_with_temp --out national_with_temp
python src/03_modeling.py --table restaurant_features_with_temp --sido 서울특별시 --out seoul_with_temp

python src/05_compare_cases.py          # 4가지 경우 비교
python src/06_seoul_sales.py            # 행정동 매출 추가 실험 (아래 데이터 필요)
python src/07_forecast_2024_2025.py     # 2024·2025년 개업 가게 폐업 수 예측
python src/08_horizon_sensitivity.py    # 폐업 판정 기간(1·2·3·5년)별 분석
```

`06_seoul_sales.py`는 서울 열린데이터광장의 [서울시 상권분석서비스(추정매출-행정동)](https://data.seoul.go.kr) 2021~2025년 CSV를 `data/raw/seoul_sales/`에, [행정동 경계 GeoJSON](https://github.com/vuski/admdongkor)(ver20230701)을 `data/raw/geo/`에 넣은 뒤 실행합니다.

API로 직접 수집하려면 [공공데이터포털](https://www.data.go.kr)에서 인증키를 받아 프로젝트 폴더의 `.env`에 `DATA_GO_KR_KEY=인증키`를 적고 `python src/01_collect.py`를 실행하세요. Google Colab에서는 한글 폰트를 위해 먼저 `!apt-get -qq install fonts-nanum`을 실행하세요.

> 참고: `results/seoul_with_temp/`는 초기 버전 코드로 만든 결과로, 주변 가게를 셀 때 서울 가게만 셌습니다. 위 명령으로 다시 만들면 서울 경계 근처의 경기도 가게까지 포함되어 수치가 약간 다를 수 있습니다.

## 한계

- ROC-AUC 0.62~0.64로, 개별 가게의 폐업을 확정적으로 판단하기에는 예측력이 부족합니다.
- 임대료, 매출, 유동 인구, 창업자 경력 같은 핵심 요인이 없습니다(원본의 보증액·월세액 항목은 사실상 비어 있음).
- 인허가상 폐업에는 양도·이전에 따른 폐업도 섞여 있고, 결과는 인과가 아닌 연관 관계입니다.
- 도시철도가 없는 중소도시는 모두 "역에서 3km 이상"으로 처리되어, 전국 분석에서 역 변수는 대도시 여부와 섞입니다.

## 생성형 AI 활용

Claude(Anthropic)의 Claude Code를 다음 작업에 활용했습니다.
- 수집, 크롤링, 전처리, 모델링 코드 작성과 디버깅, 리팩토링
- 보고서와 발표자료의 초안 구성

분석 결과 수치는 직접 실행한 코드 출력으로 확인했습니다.
