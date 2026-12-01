"""서울 행정동 추정매출(수요 변수)을 붙이면 예측이 좋아지는지 확인하는 보조 분석.

- 매출: 서울시 상권분석서비스(추정매출-행정동), 2021년 1분기~, data/raw/seoul_sales/*.csv
- 행정동 경계: vuski/admdongkor (통계청 기준, 2023-07), data/raw/geo/*.geojson
- 대상: 2021년 2분기 이후 개업한 서울 가게 (개업 직전 분기 매출을 붙일 수 있는 가게)
- 같은 가게들에서 기존 변수만 쓴 모델과 매출 변수를 더한 모델을 5-fold 교차검증으로 비교한다.

사용법: python src/06_seoul_sales.py   (02 → 01b 실행 후)
"""

import glob
import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib.path import Path as MplPath
from sklearn.model_selection import StratifiedKFold, cross_val_score

from common import C_CLOSE, C_OPEN, DATA_DIR, DB_PATH, RESULTS_DIR, SEED, build_features, setup_plot

GEOJSON = DATA_DIR / "raw" / "geo" / "HangJeongDong_ver20230701.geojson"
SALES_GLOB = str(DATA_DIR / "raw" / "seoul_sales" / "*.csv")
OUT = RESULTS_DIR / "seoul_sales"
FIRST_OPEN = "2021-04-01"            # 매출 자료가 2021년 1분기부터라 그 다음 분기 개업부터

FOOD = ["한식음식점", "중식음식점", "일식음식점", "양식음식점", "분식전문점", "치킨전문점",
        "호프-간이주점", "커피-음료", "패스트푸드점", "제과점"]
BIZ_TO_SERVICE = {   # 인허가 업태 → 상권분석서비스 업종
    "한식": "한식음식점", "중국식": "중식음식점", "일식": "일식음식점", "횟집": "일식음식점",
    "경양식": "양식음식점", "패밀리레스트랑": "양식음식점", "분식": "분식전문점", "김밥(도시락)": "분식전문점",
    "통닭(치킨)": "치킨전문점", "호프/통닭": "호프-간이주점", "정종/대포집/소주방": "호프-간이주점",
    "감성주점": "호프-간이주점", "까페": "커피-음료", "패스트푸드": "패스트푸드점",
}
SALES_COLS = ["dong_food_sales", "dong_same_sales", "dong_food_tx", "dong_weekend_share"]


def assign_dong(df):
    """가게 좌표가 속한 행정동 코드(8자리). 경계 밖이면 NaN."""
    feats = [f for f in json.load(open(GEOJSON, encoding="utf-8"))["features"]
             if f["properties"]["sidonm"] == "서울특별시"]
    pts = df[["lon", "lat"]].values
    code = np.full(len(df), None, dtype=object)
    for f in feats:
        polys = f["geometry"]["coordinates"]
        if f["geometry"]["type"] == "Polygon":
            polys = [polys]
        for poly in polys:
            ring = np.asarray(poly[0])
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            cand = np.where((pts >= lo).all(axis=1) & (pts <= hi).all(axis=1) & (code == None))[0]  # noqa: E711
            if len(cand):
                inside = MplPath(ring).contains_points(pts[cand])
                code[cand[inside]] = f["properties"]["adm_cd2"][:8]
    return code


def load_sales():
    s = pd.concat([pd.read_csv(f, encoding="cp949", dtype={"기준_년분기_코드": int, "행정동_코드": str})
                   for f in glob.glob(SALES_GLOB)])
    s = s[s["서비스_업종_코드_명"].isin(FOOD)]
    food = s.groupby(["기준_년분기_코드", "행정동_코드"]).agg(
        dong_food_sales=("당월_매출_금액", "sum"), dong_food_tx=("당월_매출_건수", "sum"),
        weekend=("주말_매출_금액", "sum")).reset_index()
    food["dong_weekend_share"] = food["weekend"] / food["dong_food_sales"]
    same = s.rename(columns={"당월_매출_금액": "dong_same_sales"})[
        ["기준_년분기_코드", "행정동_코드", "서비스_업종_코드_명", "dong_same_sales"]]
    return food.drop(columns="weekend"), same


def prev_quarter(d):
    q = (d.dt.month - 1) // 3 + 1
    return np.where(q == 1, (d.dt.year - 1) * 10 + 4, d.dt.year * 10 + q - 1)


def main():
    setup_plot()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM restaurant_features WHERE sido='서울특별시'", conn,
                         parse_dates=["open_date"])
    df = df[df["open_date"] >= FIRST_OPEN].reset_index(drop=True)
    df["dong"] = assign_dong(df)
    df["quarter"] = prev_quarter(df["open_date"])
    df["service"] = df["biz_type"].map(BIZ_TO_SERVICE)

    food, same = load_sales()
    df = df.merge(food, left_on=["quarter", "dong"], right_on=["기준_년분기_코드", "행정동_코드"], how="left")
    df = df.merge(same, left_on=["quarter", "dong", "service"],
                  right_on=["기준_년분기_코드", "행정동_코드", "서비스_업종_코드_명"], how="left", suffixes=("", "_s"))
    for c in ["dong_food_sales", "dong_same_sales", "dong_food_tx"]:
        df[c] = np.log1p(df[c])
    matched = df["dong_food_sales"].notna()
    print(f"대상 {len(df):,}곳 / 행정동 판정 {df['dong'].notna().mean():.1%} / 매출 연결 {matched.mean():.1%} "
          f"/ 같은 업종 매출 연결 {df['dong_same_sales'].notna().mean():.1%} / 3년 내 폐업률 {df['closed_3y'].mean():.1%}")
    df = df[matched].reset_index(drop=True)

    top_biz = df["biz_type"].value_counts().index[:10]
    X_base = build_features(df, top_biz, "sigungu")
    X_sales = pd.concat([X_base, df[SALES_COLS]], axis=1)
    y = df["closed_3y"].astype(int)
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, importance_type="gain",
                           scale_pos_weight=(y == 0).sum() / (y == 1).sum(), verbose=-1, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    rows = []
    for name, X in [("기존 변수", X_base), ("기존 + 행정동 매출", X_sales)]:
        auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({"모델": name, "변수 수": X.shape[1], "ROC-AUC 평균": auc.mean(), "표준편차": auc.std(),
                     "fold별": " / ".join(f"{a:.3f}" for a in auc)})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "tables" / "s1_auc_comparison.csv", index=False, encoding="utf-8-sig")
    print(res.round(4).to_string(index=False))

    imp = pd.Series(model.fit(X_sales, y).feature_importances_, index=X_sales.columns)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    imp.to_csv(OUT / "tables" / "s2_importance_with_sales.csv", encoding="utf-8-sig", header=["importance"])
    print("\n중요도 상위 10\n", imp.head(10).round(3))

    q = df.groupby(pd.qcut(df["dong_food_sales"], 4, labels=["하위 25%", "25~50%", "50~75%", "상위 25%"]),
                   observed=True)["closed_3y"].mean()
    q.to_csv(OUT / "tables" / "s3_closure_by_dong_sales.csv", encoding="utf-8-sig")
    print("\n행정동 음식점 매출 사분위별 3년 내 폐업률\n", q.round(3))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(res["모델"], res["ROC-AUC 평균"], yerr=res["표준편차"], color=[C_OPEN, C_CLOSE], capsize=6)
    axes[0].set_ylim(0.5, max(res["ROC-AUC 평균"]) + 0.05); axes[0].set_title("5-fold ROC-AUC (같은 가게)")
    for i, v in enumerate(res["ROC-AUC 평균"]):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")
    axes[1].bar(q.index.astype(str), q.values * 100, color=C_CLOSE)
    axes[1].set_ylabel("3년 내 폐업률(%)"); axes[1].set_title("개업 직전 분기 행정동 음식점 매출별 폐업률")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "s1_seoul_sales.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
