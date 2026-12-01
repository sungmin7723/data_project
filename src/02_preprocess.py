# -*- coding: utf-8 -*-
"""
02_preprocess.py  —  SQL 추출 → 정제 → 타깃 생성 → 파생 변수(경쟁 밀도) → 분석용 테이블 저장

★ 실행 전에 할 일
  01_collect.py의 TEST_MODE 출력에서 실제 컬럼명을 확인하고 아래 COL 딕셔너리를 맞춰 주세요.
  (API 응답은 영문 코드형 컬럼명일 수 있습니다. 예: LCPMT_YMD = 인허가일자)
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# ---------------------------------------------------------------- 설정
# 프로젝트 폴더 기준 경로 (어디서 실행해도 같은 위치를 씀)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "restaurant.db"
RAW_TABLE = "restaurant_raw_csv"   # CSV 전체본(01c). API 수집분으로 하려면 "restaurant_raw"
OUT_TABLE = "restaurant_features"

# 실제 컬럼명으로 바꾸기 (왼쪽 이름은 코드에서 쓰는 이름이니 그대로 두세요)
COL = {   # 2026-12-01 실제 API 응답으로 확인 완료
    "mng_no": "MNG_NO",            # 관리번호 (고유키)
    "open_date": "LCPMT_YMD",      # 인허가일자 (형식: 2026-11-27)
    "close_date": "CLSBIZ_YMD",    # 폐업일자 (영업 중이면 빈 값)
    "status": "SALS_STTS_NM",      # 영업상태명 (영업/정상, 폐업, 휴업 등)
    "biz_type": "BZSTAT_SE_NM",    # 업태구분명 (한식/중식/호프 등)
    "area": "LCTN_AREA",           # 소재지면적
    "x": "CRD_INFO_X",             # 좌표 X (EPSG:5174)
    "y": "CRD_INFO_Y",             # 좌표 Y (EPSG:5174)
    "address": "ROAD_NM_ADDR",     # 도로명주소
    "lot_address": "LOTNO_ADDR",   # 지번주소 (도로명주소 없는 옛 기록 보완)
    "gu": "gu",                    # 01_collect.py에서 붙인 구 이름
}

DATA_DATE = pd.Timestamp("2026-12-01")   # 데이터 기준일(수집일)
HORIZON_DAYS = 365 * 3                   # 3년 내 폐업 여부
MIN_OPEN = pd.Timestamp("2010-01-01")    # 너무 오래된 기록은 제외
RADIUS_M = 500                           # 경쟁 밀도 반경
EARTH_R = 6_371_000                      # 지구 반지름(m)

REGION_FILTER = None   # 예: "서울특별시" → 처음엔 서울만으로 빠르게 시험해 보기


# ---------------------------------------------------------------- 1. 추출
def load_raw():
    conn = sqlite3.connect(DB_PATH)
    cols = ", ".join(f'"{v}" AS {k}' for k, v in COL.items())
    df = pd.read_sql(f"SELECT {cols} FROM {RAW_TABLE}", conn)
    conn.close()
    return df


# ---------------------------------------------------------------- 2. 정제
def clean(df):
    log = {"원본": len(df)}

    df = df.drop_duplicates(subset=["mng_no"])
    log["중복 제거(관리번호)"] = len(df)

    def to_date(s):   # '2026-11-27', '20261127', '', 'None' 모두 처리
        s = s.astype(str).str.replace("-", "", regex=False).str[:8]
        return pd.to_datetime(s, format="%Y%m%d", errors="coerce")

    df["open_date"] = to_date(df["open_date"])
    df["close_date"] = to_date(df["close_date"])
    df = df.dropna(subset=["open_date"])
    log["인허가일자 결측 제거"] = len(df)

    # 폐업일이 개업일보다 앞서는 오류 제거
    bad = df["close_date"].notna() & (df["close_date"] < df["open_date"])
    df = df[~bad]
    log["날짜 오류 제거"] = len(df)

    # 상태는 폐업인데 폐업일자가 없으면 타깃을 정할 수 없음 → 제거
    no_date = df["status"].astype(str).str.contains("폐업") & df["close_date"].isna()
    df = df[~no_date]
    log["폐업일자 없는 폐업 제거"] = len(df)

    # 주소 → 시도, 시군구 (도로명주소가 없으면 지번주소 사용)
    full = df["address"].replace({"": None, "None": None}).fillna(df["lot_address"]).fillna("")
    addr = full.str.split()
    df["sido"] = addr.str[0]
    df["sigungu"] = df["gu"].where(df["gu"].notna(), addr.str[1])
    if REGION_FILTER:
        df = df[df["sido"] == REGION_FILTER]
        log[f"{REGION_FILTER}만 선택"] = len(df)

    # 면적: 숫자로 변환, 0 이하와 극단값(상위 0.5%) 제거
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df = df[df["area"] > 0]
    df = df[df["area"] <= df["area"].quantile(0.995)]
    log["면적 이상치 제거"] = len(df)

    # 좌표: 숫자로 변환, 결측 제거
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["x", "y"])
    log["좌표 결측 제거"] = len(df)

    df["biz_type"] = df["biz_type"].fillna("기타")
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------- 3. 좌표 변환
def to_latlon(df):
    """EPSG:5174(중부원점TM) → 위경도(EPSG:4326). Colab에는 pyproj가 기본 설치돼 있음."""
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:5174", "EPSG:4326", always_xy=True)
    lon, lat = tf.transform(df["x"].values, df["y"].values)
    df["lat"], df["lon"] = lat, lon
    # 서울 경계 상자를 벗어나면 좌표 오류로 보고 제거 (서울 가게인데 제주 좌표 등, 실제 5건)
    ok = df["lat"].between(37.41, 37.72) & df["lon"].between(126.76, 127.19)
    return df[ok].reset_index(drop=True)


# ---------------------------------------------------------------- 4. 타깃
def make_target(df):
    # 결과를 아직 모르는 최근 개업분 제외 (관측 기간 3년 확보)
    cutoff = DATA_DATE - pd.Timedelta(days=HORIZON_DAYS)
    df = df[(df["open_date"] >= MIN_OPEN) & (df["open_date"] <= cutoff)].copy()

    days = (df["close_date"] - df["open_date"]).dt.days
    df["closed_3y"] = (days.notna() & (days <= HORIZON_DAYS)).astype(int)
    df["open_year"] = df["open_date"].dt.year
    df["open_month"] = df["open_date"].dt.month
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 5. 경쟁 밀도 (데이터 누수 없이)
def add_competition(df, all_df):
    """각 가게가 '개업한 날' 기준으로 반경 500m 안에
       - 영업 중이던 같은 업태 가게 수
       - 영업 중이던 전체 음식점 수
       - 개업 전 3년 동안 폐업한 주변 가게 수
       를 계산. 개업 이후의 정보는 쓰지 않음(누수 방지).
       all_df: 관측 기간과 무관하게 정제된 전체 가게 (최근 개업분 포함, 주변 환경 계산용)"""
    ref_xy = np.radians(all_df[["lat", "lon"]].values)
    tree = BallTree(ref_xy, metric="haversine")

    q_xy = np.radians(df[["lat", "lon"]].values)
    q_open = df["open_date"].values
    q_type = df["biz_type"].values

    ref_open = all_df["open_date"].values
    ref_close = all_df["close_date"].values
    ref_type = all_df["biz_type"].values
    no_close = pd.isna(ref_close)

    same, total, closed_before = [], [], []
    step = 20_000     # 서울 도심은 반경 500m 안에 수천 곳 → 한 번에 하면 메모리 부족, 나눠서 계산
    for start in range(0, len(df), step):
        neigh = tree.query_radius(q_xy[start:start + step], r=RADIUS_M / EARTH_R)
        for j, idx in enumerate(neigh):
            i = start + j
            t = q_open[i]
            t3 = t - np.timedelta64(HORIZON_DAYS, "D")
            o, c, nc = ref_open[idx], ref_close[idx], no_close[idx]

            alive = (o < t) & (nc | (c > t))                     # 개업일에 영업 중
            recent_closed = (~nc) & (c <= t) & (c > t3)           # 개업 전 3년 내 폐업
            same.append(int((alive & (ref_type[idx] == q_type[i])).sum()))
            total.append(int(alive.sum()))
            closed_before.append(int(recent_closed.sum()))
        print(f"  경쟁 밀도 계산 {min(start + step, len(df)):,}/{len(df):,}")

    df["n_same_500m"] = same
    df["n_all_500m"] = total
    df["n_closed_before_500m"] = closed_before
    df["same_ratio_500m"] = df["n_same_500m"] / df["n_all_500m"].replace(0, np.nan)
    df["same_ratio_500m"] = df["same_ratio_500m"].fillna(0)
    return df


# ---------------------------------------------------------------- 실행
if __name__ == "__main__":
    raw = load_raw()
    clean_df, log = clean(raw)
    clean_df = to_latlon(clean_df)
    log["좌표 변환 후"] = len(clean_df)

    model_df = make_target(clean_df)
    log["분석 대상(2010~관측 3년 확보)"] = len(model_df)

    model_df = add_competition(model_df, clean_df)

    print("단계별 행 수 (보고서 2.1에 그대로 사용)")
    for k, v in log.items():
        print(f"  {k:>28}: {v:,}")
    print("\n3년 내 폐업 비율:", round(model_df["closed_3y"].mean(), 3))

    conn = sqlite3.connect(DB_PATH)
    model_df.to_sql(OUT_TABLE, conn, if_exists="replace", index=False)
    conn.close()
    print(f"\n{OUT_TABLE} 저장 완료: {len(model_df):,}행")
