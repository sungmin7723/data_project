"""4가지 분석 경우(전국/서울 × 임시 영업 제외/포함)의 결과를 한 곳에서 비교한다.

03_modeling.py를 경우마다 실행한 뒤 사용한다. 결과: results/comparison/
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS_DIR, setup_plot

CASES = {   # 표시 이름: results/ 아래 폴더
    "서울·포함": "seoul_with_temp",
    "서울·제외": "seoul",
    "전국·포함": "national_with_temp",
    "전국·제외": "national",
}
COLORS = {"서울·포함": "#9DB8DC", "서울·제외": "#2F5F96", "전국·포함": "#F2B894", "전국·제외": "#C0571B"}
MODELS = ["결정트리", "로지스틱 회귀", "랜덤포레스트", "XGBoost", "LightGBM", "Voting"]
OUT = RESULTS_DIR / "comparison"


def read(case, name, **kw):
    return pd.read_csv(RESULTS_DIR / CASES[case] / "tables" / name, encoding="utf-8-sig", **kw)


def save(df, name, **kw):
    df.to_csv(OUT / name, encoding="utf-8-sig", **kw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_plot()

    perf = pd.concat({c: read(c, "05_model_performance.csv", index_col=0) for c in CASES},
                     names=["경우"]).reset_index()
    save(perf, "c1_model_performance_all.csv", index=False)
    auc = perf.pivot(index="모델", columns="경우", values="ROC-AUC").loc[MODELS, list(CASES)]
    rec = perf.pivot(index="모델", columns="경우", values="Recall").loc[MODELS, list(CASES)]
    save(auc, "c2_auc_by_model.csv")
    save(rec, "c3_recall_by_model.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, tbl, title, lo in [(axes[0], auc, "ROC-AUC", 0.55), (axes[1], rec, "Recall (폐업 클래스)", 0.35)]:
        for i, c in enumerate(CASES):
            ax.bar(np.arange(len(MODELS)) + (i - 1.5) * 0.2, tbl[c], 0.2, label=c, color=COLORS[c])
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, fontsize=9)
        ax.set_ylim(lo, tbl.values.max() + 0.03); ax.set_title(f"모델별 {title}")
    axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "c1_model_comparison.png", bbox_inches="tight"); plt.close(fig)

    region = {"자치구": "지역(자치구/시도)", "시도": "지역(자치구/시도)"}
    imp = pd.concat({c: read(c, "08_feature_importance_grouped.csv", index_col=0)["importance"].rename(index=region)
                     for c in CASES}, axis=1)
    imp = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index]
    rank = imp.rank(ascending=False, method="min").astype(int)
    save(imp, "c4_feature_importance.csv")
    save(rank, "c5_feature_rank.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(imp.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels(CASES)
    ax.set_yticks(range(len(imp))); ax.set_yticklabels(imp.index)
    for i in range(len(imp)):
        for j in range(len(CASES)):
            v = imp.iat[i, j]
            ax.text(j, i, f"{v:.3f}\n({rank.iat[i, j]}위)", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.25 else "black")
    ax.set_title("경우별 변수 중요도 (LightGBM, 괄호는 순위)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(OUT / "c2_feature_importance_heatmap.png", bbox_inches="tight"); plt.close(fig)

    biz = pd.concat({c: read(c, "02_closure_rate_by_biz.csv", index_col=0)["3년 내 폐업률"] for c in CASES}, axis=1)
    save(biz.dropna().sort_values("전국·제외"), "c6_closure_rate_by_biz.csv")
    ts = pd.concat({c: read(c, "09_time_split_performance.csv") for c in CASES}, names=["경우"]).reset_index(level=0)
    save(ts, "c7_time_split.csv", index=False)

    print("[ROC-AUC]\n", auc.round(3).to_string(), "\n\n[변수 순위]\n", rank.to_string())
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
