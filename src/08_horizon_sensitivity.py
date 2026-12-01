"""폐업 판정 기간(1·2·3·5년)을 바꾸면 결과가 달라지는지 확인하는 민감도 분석.

변수는 모두 개업일 기준이라 기간과 무관하고, 타깃만 기간에 맞춰 다시 만든다.
공정한 비교를 위해 5년 결과까지 알 수 있는 가게(2010~2021-12 개업)만 쓴다.

사용법: python src/08_horizon_sensitivity.py
"""

import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from common import DB_PATH, KOR, NUM_COLS, RESULTS_DIR, SEED, build_features, setup_plot

DATA_DATE = pd.Timestamp("2026-12-01")
HORIZONS = [1, 2, 3, 5]
OUT = RESULTS_DIR / "horizon"


def plot_importance(imp):
    """기간별 변수 중요도 히트맵 (괄호는 순위). 역 수·역세권 여부처럼 0에 가까운 변수는 뺀다."""
    imp = imp[imp.max(axis=1) >= 0.01].sort_values("3년", ascending=False)
    rank = imp.rank(ascending=False, method="min").astype(int)
    setup_plot()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(imp.values, cmap="Blues", aspect="auto")
    # 열마다 "N년 안에 폐업했는가"를 맞히는 모델을 따로 학습한 결과
    ax.set_xticks(range(imp.shape[1])); ax.set_xticklabels([f"{c} 기준 모델" for c in imp.columns])
    ax.set_yticks(range(len(imp))); ax.set_yticklabels(imp.index)
    for i in range(len(imp)):
        for j in range(imp.shape[1]):
            v = imp.iat[i, j]
            ax.text(j, i, f"{v:.3f}\n({rank.iat[i, j]}위)", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.25 else "black")
    ax.set_title("폐업 판정 기간별 모델의 변수 중요도 (LightGBM, 괄호는 순위)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(OUT / "h3_importance_by_horizon.png", bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM restaurant_features", conn, parse_dates=["open_date", "close_date"])
    df = df[df["open_date"] <= DATA_DATE - pd.Timedelta(days=365 * max(HORIZONS))].reset_index(drop=True)
    print(f"비교 대상 {len(df):,}곳 (개업 {df['open_date'].min():%Y-%m} ~ {df['open_date'].max():%Y-%m})")

    days = (df["close_date"] - df["open_date"]).dt.days
    top_biz = df["biz_type"].value_counts().index[:10]
    X = build_features(df, top_biz, "sido")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, ranks = [], {}
    for h in HORIZONS:
        y = (days <= 365 * h).astype(int)
        model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, importance_type="gain",
                               scale_pos_weight=(y == 0).sum() / (y == 1).sum(), verbose=-1, random_state=SEED)
        auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        imp = pd.Series(model.fit(X, y).feature_importances_, index=X.columns)
        imp = imp.groupby(imp.index.map(lambda c: "biz_type" if c.startswith("biz_") else
                                         "sido" if c.startswith("rg_") else c)).sum()
        imp = (imp / imp.sum()).sort_values(ascending=False)
        ranks[f"{h}년"] = imp.rename(KOR)
        coef = LogisticRegression(max_iter=2000).fit(StandardScaler().fit_transform(df[NUM_COLS]), y).coef_[0]
        coef = dict(zip(NUM_COLS, coef))
        q = df.groupby(pd.qcut(df["area"], 5), observed=True)["area"].count().index
        small, large = (df["area"] <= q[0].right), (df["area"] > q[-1].left)
        rows.append({"기간": f"{h}년", "폐업률": y.mean(), "ROC-AUC": auc.mean(), "AUC 표준편차": auc.std(),
                     "중요도 1위": KOR.get(imp.index[0], imp.index[0]),
                     "중요도 2위": KOR.get(imp.index[1], imp.index[1]), "중요도 3위": KOR.get(imp.index[2], imp.index[2]),
                     "면적 하위20% 폐업률": y[small].mean(), "면적 상위20% 폐업률": y[large].mean(),
                     "계수: 면적": coef["area"], "계수: 직전3년 주변 폐업": coef["n_closed_before_500m"],
                     "계수: 주변 음식점 수": coef["n_all_500m"]})
        print(f"  {h}년: 폐업률 {y.mean():.3f}, AUC {auc.mean():.3f}, 1~3위 {list(imp.index[:3])}")

    res = pd.DataFrame(rows)
    res.round(3).to_csv(OUT / "h1_horizon_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ranks).round(3).to_csv(OUT / "h2_importance_by_horizon.csv", encoding="utf-8-sig")
    plot_importance(pd.DataFrame(ranks))
    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string())
    print("\n변수 중요도\n", pd.DataFrame(ranks).round(3).to_string())


if __name__ == "__main__":
    main()
