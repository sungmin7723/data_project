"""정답(3년 내 폐업)을 아직 모르는 2025년 개업 가게의 폐업 위험을 예측하는 시연.

2010~2023년 개업 가게 전체로 LightGBM을 학습해 2025년 개업 가게에 점수를 매기고,
데이터 기준일까지 이미 폐업한 비율로 위험 등급이 맞는 방향인지 중간 점검한다.
예시 가게는 상호 없이 지역·업태로만 표시한다.

사용법: python src/04_predict_2025.py   (01c → 02 → 01b 실행 후)
"""

import importlib.util
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from common import C_CLOSE, C_OPEN, DB_PATH, RESULTS_DIR, SEED, build_features, setup_plot

TARGET_YEAR = 2025
DATA_DATE = pd.Timestamp("2026-11-30")      # CSV 갱신일
OUT = RESULTS_DIR / "national"
GROUPS = ["1 매우 낮음", "2 낮음", "3 보통", "4 높음", "5 매우 높음"]


def load_script(name, file):
    """숫자로 시작하는 파일명이라 import 대신 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    prep = load_script("prep", "02_preprocess.py")
    stn = load_script("stn", "01b_crawl_station.py")

    clean_df, _ = prep.clean(prep.load_raw())
    clean_df = prep.to_latlon(clean_df)
    new = clean_df[clean_df["open_date"].dt.year == TARGET_YEAR].reset_index(drop=True)
    new["open_year"], new["open_month"] = new["open_date"].dt.year, new["open_date"].dt.month
    new["closed_so_far"] = new["close_date"].notna().astype(int)
    months = ((DATA_DATE - new["open_date"]).dt.days / 30.44).mean()
    new = prep.add_competition(new, clean_df)
    new = stn.add_station_features(new, stn.load_stations())
    print(f"{TARGET_YEAR}년 개업 {len(new):,}곳, 기준일까지 폐업 {new['closed_so_far'].mean():.1%}")

    with sqlite3.connect(DB_PATH) as conn:
        train = pd.read_sql("SELECT * FROM restaurant_features", conn)
    top_biz = train["biz_type"].value_counts().index[:10]
    X_train, y_train = build_features(train, top_biz, "sido"), train["closed_3y"]
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,   # 03의 튜닝 결과
                           scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
                           verbose=-1, random_state=SEED, n_jobs=-1).fit(X_train, y_train)

    new["score"] = model.predict_proba(build_features(new, top_biz, "sido", X_train.columns))[:, 1]
    new["risk_group"] = pd.qcut(new["score"], 5, labels=GROUPS)

    check = new.groupby("risk_group", observed=True).agg(
        가게수=("score", "size"), 평균점수=("score", "mean"), 기준일까지폐업률=("closed_so_far", "mean"),
        평균면적=("area", "mean"), 평균주변폐업수=("n_closed_before_500m", "mean"))
    auc = roc_auc_score(new["closed_so_far"], new["score"])
    print(check.round(3).to_string())
    print(f"점수 vs 기준일까지 폐업 ROC-AUC {auc:.3f} (평균 {months:.1f}개월 관찰)")

    examples = new.sort_values("score").iloc[[int(len(new) * q) for q in (0.02, 0.5, 0.98)]]
    examples = examples[["sigungu", "biz_type", "area", "n_all_500m", "n_closed_before_500m",
                         "dist_station_m", "score", "risk_group", "closed_so_far"]]
    examples.columns = ["지역", "업태", "면적(㎡)", "500m 음식점 수", "500m 직전3년 폐업",
                        "최근접 역(m)", "예측 점수", "위험 등급", "기준일까지 폐업"]
    print(examples.round(2).to_string(index=False))

    for sub in ("tables", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    check.round(4).to_csv(OUT / "tables" / "12_predict_2025_by_risk_group.csv", encoding="utf-8-sig")
    examples.round(2).to_csv(OUT / "tables" / "12_predict_2025_examples.csv", index=False, encoding="utf-8-sig")

    setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(new["score"], bins=40, color=C_OPEN, alpha=0.85)
    axes[0].set_xlabel("예측 점수 (높을수록 3년 내 폐업 위험)"); axes[0].set_ylabel("가게 수")
    axes[0].set_title(f"{TARGET_YEAR}년 개업 {len(new):,}곳의 예측 점수 분포")
    rates = check["기준일까지폐업률"] * 100
    axes[1].bar(range(5), rates, color=[C_OPEN, C_OPEN, "#9AA5B1", C_CLOSE, C_CLOSE])
    for i, v in enumerate(rates):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set_xticks(range(5)); axes[1].set_xticklabels(GROUPS, fontsize=9)
    axes[1].set_ylabel("기준일까지 실제 폐업률(%)")
    axes[1].set_title(f"예측 위험 등급별 실제 폐업률 (평균 {months:.0f}개월 관찰)")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "15_predict_2025.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
