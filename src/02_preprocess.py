"""정제 → 좌표 변환 → 타깃(3년 내 폐업) 생성 → 경쟁 밀도 변수 → 분석용 테이블 저장.

모든 파생 변수는 각 가게의 개업일 기준으로 계산한다(개업 이후 정보 사용 금지).
기본은 임시 영업(10㎡ 이하 또는 30일 내 폐업)을 제외하며, --include-temp로 포함할 수 있다.

사용법: python src/02_preprocess.py [--include-temp]
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from common import DB_PATH

RAW_TABLE = "restaurant_raw_csv"
COL = {   # 코드에서 쓰는 이름: 원본 컬럼명
    "mng_no": "MNG_NO", "open_date": "LCPMT_YMD", "close_date": "CLSBIZ_YMD",
    "status": "SALS_STTS_NM", "biz_type": "BZSTAT_SE_NM", "area": "LCTN_AREA",
    "x": "CRD_INFO_X", "y": "CRD_INFO_Y", "sido": "sido", "gu": "gu",
}

DATA_DATE = pd.Timestamp("2026-12-01")
HORIZON_DAYS = 365 * 3
MIN_OPEN = pd.Timestamp("2010-01-01")
RADIUS_M = 500
EARTH_R = 6_371_000
TEMP_MAX_AREA = 10       # ㎡ 이하는 임시 영업
TEMP_MAX_DAYS = 30       # 개업 후 이 일수 안에 폐업하면 임시 영업


def load_raw():
    cols = ", ".join(f'"{v}" AS {k}' for k, v in COL.items())
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql(f"SELECT {cols} FROM {RAW_TABLE}", conn)


def to_date(s):
    """'2026-11-27', '20261127', '', 'None'을 모두 날짜(또는 NaT)로."""
    return pd.to_datetime(s.astype(str).str.replace("-", "", regex=False).str[:8],
                          format="%Y%m%d", errors="coerce")


def clean(df, exclude_temp=True):
    log = {"원본": len(df)}
    df = df.drop_duplicates(subset=["mng_no"])
    log["중복 제거(관리번호)"] = len(df)

    df["open_date"], df["close_date"] = to_date(df["open_date"]), to_date(df["close_date"])
    df = df.dropna(subset=["open_date"])
    df = df[~(df["close_date"] < df["open_date"])]
    df = df[~(df["status"].astype(str).str.contains("폐업") & df["close_date"].isna())]
    log["날짜 정제"] = len(df)

    df["sigungu"] = df["sido"] + " " + df["gu"].fillna("")   # 중구·서구 등은 여러 시도에 있음

    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df = df[(df["area"] > 0) & (df["area"] <= df["area"].quantile(0.995))]
    log["면적 정제"] = len(df)

    if exclude_temp:
        days_open = (df["close_date"] - df["open_date"]).dt.days
        df = df[~((df["area"] <= TEMP_MAX_AREA) | (days_open <= TEMP_MAX_DAYS))]
        log["임시 영업 제외"] = len(df)

    df["x"], df["y"] = pd.to_numeric(df["x"], errors="coerce"), pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["x", "y"])
    log["좌표 결측 제거"] = len(df)

    df["biz_type"] = df["biz_type"].fillna("기타")
    return df.reset_index(drop=True), log


def to_latlon(df):
    """EPSG:5174(중부원점TM) → 위경도. 한국 밖이거나 주소의 시도 중심에서 100km 넘는 좌표는 오류로 제외."""
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:5174", "EPSG:4326", always_xy=True)
    df["lon"], df["lat"] = tf.transform(df["x"].values, df["y"].values)
    ok = df["lat"].between(33, 39) & df["lon"].between(124, 132)
    med = df[ok].groupby("sido")[["lat", "lon"]].transform("median")
    km = np.hypot((df["lat"] - med["lat"]) * 111, (df["lon"] - med["lon"]) * 88)
    return df[ok & (km <= 100)].reset_index(drop=True)


def make_target(df):
    """3년 관측이 가능한 2010년 이후 개업분만 남기고 closed_3y를 만든다."""
    cutoff = DATA_DATE - pd.Timedelta(days=HORIZON_DAYS)
    df = df[(df["open_date"] >= MIN_OPEN) & (df["open_date"] <= cutoff)].copy()
    days = (df["close_date"] - df["open_date"]).dt.days
    df["closed_3y"] = (days <= HORIZON_DAYS).astype(int)      # 영업 중(NaN)은 0
    df["open_year"] = df["open_date"].dt.year
    df["open_month"] = df["open_date"].dt.month
    return df.reset_index(drop=True)


def add_competition(df, all_df, step=20_000):
    """개업일 기준 반경 500m의 영업 중 가게 수·같은 업태 수와, 개업 전 3년간 폐업 수.

    all_df는 주변 환경 계산용 전체 가게(분석 기간 밖 개업분 포함).
    도심은 반경 안 가게가 수천 곳이라 step개씩 나눠 계산한다.
    """
    tree = BallTree(np.radians(all_df[["lat", "lon"]].values), metric="haversine")
    ref_open, ref_close = all_df["open_date"].values, all_df["close_date"].values
    ref_type, no_close = all_df["biz_type"].values, pd.isna(all_df["close_date"].values)
    q_xy = np.radians(df[["lat", "lon"]].values)
    q_open, q_type = df["open_date"].values, df["biz_type"].values

    same, total, closed_before = [], [], []
    for start in range(0, len(df), step):
        for j, idx in enumerate(tree.query_radius(q_xy[start:start + step], r=RADIUS_M / EARTH_R)):
            t = q_open[start + j]
            o, c, nc = ref_open[idx], ref_close[idx], no_close[idx]
            alive = (o < t) & (nc | (c > t))
            recent = ~nc & (c <= t) & (c > t - np.timedelta64(HORIZON_DAYS, "D"))
            same.append(int((alive & (ref_type[idx] == q_type[start + j])).sum()))
            total.append(int(alive.sum()))
            closed_before.append(int(recent.sum()))
        print(f"  경쟁 밀도 {min(start + step, len(df)):,}/{len(df):,}")

    df["n_same_500m"], df["n_all_500m"], df["n_closed_before_500m"] = same, total, closed_before
    df["same_ratio_500m"] = (df["n_same_500m"] / df["n_all_500m"].replace(0, np.nan)).fillna(0)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-temp", action="store_true", help="임시 영업을 제외하지 않음")
    args = ap.parse_args()
    out_table = "restaurant_features_with_temp" if args.include_temp else "restaurant_features"

    clean_df, log = clean(load_raw(), exclude_temp=not args.include_temp)
    clean_df = to_latlon(clean_df)
    log["좌표 오류 제거"] = len(clean_df)
    model_df = add_competition(make_target(clean_df), clean_df)
    log["분석 대상(2010~관측 3년 확보)"] = len(model_df)

    for k, v in log.items():
        print(f"  {k:>24}: {v:,}")
    print(f"3년 내 폐업률: {model_df['closed_3y'].mean():.3f}")
    with sqlite3.connect(DB_PATH) as conn:
        model_df.to_sql(out_table, conn, if_exists="replace", index=False)
    print(f"{out_table} 저장: {len(model_df):,}행")


if __name__ == "__main__":
    main()
