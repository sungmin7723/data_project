"""프로젝트 공통 설정: 경로, 그림 설정, 변수 이름, 모델 입력 행렬."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "식품_일반음식점.csv"
DB_PATH = DATA_DIR / "restaurant.db"
RESULTS_DIR = ROOT / "results"

SEED = 42
CAPITAL = ["서울특별시", "경기도", "인천광역시"]

# 서울 25개 구 개방자치단체코드
SEOUL_GU = {
    "3000000": "종로구", "3010000": "중구", "3020000": "용산구", "3030000": "성동구",
    "3040000": "광진구", "3050000": "동대문구", "3060000": "중랑구", "3070000": "성북구",
    "3080000": "강북구", "3090000": "도봉구", "3100000": "노원구", "3110000": "은평구",
    "3120000": "서대문구", "3130000": "마포구", "3140000": "양천구", "3150000": "강서구",
    "3160000": "구로구", "3170000": "금천구", "3180000": "영등포구", "3190000": "동작구",
    "3200000": "관악구", "3210000": "서초구", "3220000": "강남구", "3230000": "송파구",
    "3240000": "강동구",
}

NUM_COLS = ["area", "open_year", "open_month", "n_same_500m", "n_all_500m",
            "n_closed_before_500m", "same_ratio_500m", "dist_station_m", "n_station_500m", "station_area"]

KOR = {"area": "면적", "open_year": "개업연도", "open_month": "개업월",
       "n_same_500m": "500m 내 같은 업태 수", "n_all_500m": "500m 내 전체 음식점 수",
       "n_closed_before_500m": "500m 내 직전 3년 폐업 수", "same_ratio_500m": "같은 업태 비율",
       "dist_station_m": "최근접 역 거리", "n_station_500m": "500m 내 역 수",
       "station_area": "역세권 여부", "closed_3y": "3년 내 폐업", "biz_type": "업태",
       "sigungu": "자치구", "sido": "시도", "market_type": "상권 유형"}

C_OPEN, C_CLOSE = "#4C72B0", "#DD5555"   # 생존 / 폐업


def setup_plot():
    """한글 폰트(나눔고딕 → 맑은 고딕 → AppleGothic)와 기본 스타일."""
    for path in fm.findSystemFonts():
        if "Nanum" in path:
            fm.fontManager.addfont(path)
    names = {f.name for f in fm.fontManager.ttflist}
    for name in ("NanumGothic", "Malgun Gothic", "AppleGothic"):
        if name in names:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
                         "axes.spines.top": False, "axes.spines.right": False})


def build_features(df, top_biz, region_col, columns=None):
    """숫자 변수 + 업태(상위 업태 외는 '기타') 더미 + 지역 더미.

    columns를 주면 그 열 순서에 맞추고 없는 더미는 0으로 채운다(새 데이터 예측용).
    """
    biz = df["biz_type"].where(df["biz_type"].isin(top_biz), "기타")
    X = pd.concat([df[NUM_COLS],
                   pd.get_dummies(biz, prefix="biz", dtype=int),
                   pd.get_dummies(df[region_col], prefix="rg", dtype=int)], axis=1)
    # LightGBM은 열 이름의 JSON 특수문자를 거부한다 (예: '외국음식전문점(인도,태국등)')
    X.columns = [re.sub(r'[":\[\]{}\\]', "", str(c)).replace(",", "·") for c in X.columns]
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X
