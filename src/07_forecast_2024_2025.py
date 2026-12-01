"""2024·2025년 개업 가게가 3년 안에 몇 곳이나 폐업할지 예측한다.

- 순위용(04)과 달리 확률 자체가 필요하므로 불균형 보정 없이 LightGBM을 학습한다.
- 예상 폐업 수 = 가게별 폐업 확률의 합.
- 사전 점검: 2020년까지 개업분으로 학습해 2021~2023년 개업분의 폐업률을 맞혀 보고 실제와 비교한다.

사용법: python src/07_forecast_2024_2025.py   (01c → 02 → 01b 실행 후)
"""

import importlib.util
import sqlite3
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier

from common import DB_PATH, RESULTS_DIR, SEED, build_features

YEARS = [2024, 2025]
OUT = RESULTS_DIR / "forecast"


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit(X, y):
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          verbose=-1, random_state=SEED, n_jobs=-1).fit(X, y)


def main():
    prep = load_script("prep", "02_preprocess.py")
    stn = load_script("stn", "01b_crawl_station.py")
    OUT.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        train = pd.read_sql("SELECT * FROM restaurant_features", conn)
    top_biz = train["biz_type"].value_counts().index[:10]
    X, y = build_features(train, top_biz, "sido"), train["closed_3y"]

    # 사전 점검: ~2020 학습 → 2021~2023 예측, 연도별 예측 폐업률 vs 실제
    past = train["open_year"] <= 2020
    p = fit(X[past], y[past]).predict_proba(X[~past])[:, 1]
    back = (pd.DataFrame({"개업연도": train.loc[~past, "open_year"], "예측": p, "실제": y[~past]})
            .groupby("개업연도").agg(가게수=("예측", "size"), 예측_폐업률=("예측", "mean"), 실제_폐업률=("실제", "mean")))
    back["차이(실제-예측)"] = back["실제_폐업률"] - back["예측_폐업률"]
    back.round(4).to_csv(OUT / "f1_backtest.csv", encoding="utf-8-sig")
    print("사전 점검 (~2020 학습 → 2021~2023 예측)\n", back.round(3).to_string())

    # 2024·2025년 개업 가게: 개업일 기준 변수 계산 후 예측
    clean_df, _ = prep.clean(prep.load_raw())
    clean_df = prep.to_latlon(clean_df)
    new = clean_df[clean_df["open_date"].dt.year.isin(YEARS)].reset_index(drop=True)
    new["open_year"], new["open_month"] = new["open_date"].dt.year, new["open_date"].dt.month
    new["closed_so_far"] = new["close_date"].notna().astype(int)
    new = prep.add_competition(new, clean_df)
    new = stn.add_station_features(new, stn.load_stations())

    model = fit(X, y)
    new["p"] = model.predict_proba(build_features(new, top_biz, "sido", X.columns))[:, 1]

    summary = new.groupby("open_year").agg(개업=("p", "size"), 예상_폐업률=("p", "mean"),
                                           예상_폐업수=("p", "sum"), 지금까지_폐업=("closed_so_far", "sum"))
    total = summary.sum(numeric_only=True)
    total["예상_폐업률"] = total["예상_폐업수"] / total["개업"]
    summary.loc["합계"] = total
    summary.round(4).to_csv(OUT / "f2_forecast_by_year.csv", encoding="utf-8-sig")
    print("\n2024·2025년 개업 가게 3년 내 폐업 예측\n", summary.round(3).to_string())

    # 교차 확인: 지금까지 폐업한 비율 ÷ (과거 코호트가 같은 기간에 채운 3년 치 폐업의 비율)
    days = (clean_df["close_date"] - clean_df["open_date"]).dt.days
    hist = days[clean_df["open_date"].dt.year.between(2021, 2023)].values
    curve = lambda d: (hist <= d).mean()                                       # noqa: E731
    rows = []
    for yr in YEARS:
        g = new[new["open_year"] == yr]
        observed = (pd.Timestamp("2026-11-30") - g["open_date"]).dt.days.clip(upper=1095)
        progress = observed.sample(min(len(g), 5000), random_state=SEED).map(curve).mean() / curve(1095)
        rows.append({"개업연도": yr, "지금까지_폐업률": g["closed_so_far"].mean(), "과거_같은기간_진행률": progress,
                     "추세기반_3년_폐업률": g["closed_so_far"].mean() / progress, "모델_예상_폐업률": g["p"].mean()})
    cross = pd.DataFrame(rows)
    cross.round(4).to_csv(OUT / "f5_cross_check.csv", index=False, encoding="utf-8-sig")
    print("\n교차 확인\n", cross.round(3).to_string(index=False))

    by_sido = new.groupby("sido").agg(개업=("p", "size"), 예상_폐업률=("p", "mean"), 예상_폐업수=("p", "sum"))
    by_sido = by_sido[by_sido["개업"] >= 500].sort_values("예상_폐업률", ascending=False)
    by_sido.round(4).to_csv(OUT / "f3_forecast_by_sido.csv", encoding="utf-8-sig")
    by_biz = new.groupby("biz_type").agg(개업=("p", "size"), 예상_폐업률=("p", "mean"), 예상_폐업수=("p", "sum"))
    by_biz = by_biz[by_biz["개업"] >= 500].sort_values("예상_폐업률", ascending=False)
    by_biz.round(4).to_csv(OUT / "f4_forecast_by_biz.csv", encoding="utf-8-sig")
    print("\n시도별\n", by_sido.round(3).to_string(), "\n\n업태별\n", by_biz.round(3).to_string())


if __name__ == "__main__":
    main()
