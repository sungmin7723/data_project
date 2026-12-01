"""EDA → 상권 유형(K-means) → 6개 모델 튜닝·비교 → 변수 중요도 → 시간 기반 검증 → 지역 비교.

결과는 results/<out>/figures, results/<out>/tables에 저장한다.

사용법:
  python src/03_modeling.py                                     # 전국, 임시 영업 제외 (주 분석)
  python src/03_modeling.py --sido 서울특별시 --out seoul         # 서울
  python src/03_modeling.py --table restaurant_features_with_temp --out national_with_temp
"""

import argparse
import sqlite3
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from common import (C_CLOSE, C_OPEN, CAPITAL, DB_PATH, KOR, NUM_COLS, RESULTS_DIR, SEED,
                    build_features, setup_plot)

warnings.filterwarnings("ignore")

TOP_BIZ = 10              # 업태 상위 10개만 개별 더미
GRID_SAMPLE = 30_000      # GridSearch·교차검증은 학습셋 표본으로 (시간 절약)
CV_SAMPLE = 50_000
TIME_SPLIT_YEAR = 2020
K_CLUSTERS = 4


class Saver:
    def __init__(self, out):
        self.fig_dir, self.tab_dir = RESULTS_DIR / out / "figures", RESULTS_DIR / out / "tables"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.tab_dir.mkdir(parents=True, exist_ok=True)

    def fig(self, fig, name):
        fig.tight_layout()
        fig.savefig(self.fig_dir / f"{name}.png", bbox_inches="tight")
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    def table(self, df, name, **kw):
        df.to_csv(self.tab_dir / f"{name}.csv", encoding="utf-8-sig", **kw)


def rate_bar(ax, labels, rates, counts, overall, color, title):
    """가로 막대로 폐업률을 그리고 막대 옆에 비율과 가게 수를 쓴다."""
    ax.barh(labels, rates * 100, color=color)
    ax.axvline(overall * 100, color="gray", ls="--", label="전체 평균")
    for i, (v, n) in enumerate(zip(rates, counts)):
        ax.text(v * 100 + 0.3, i, f"{v:.1%} (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("3년 내 폐업률(%)"); ax.set_title(title); ax.legend()


# ---------------------------------------------------------------- 1. EDA
def plot_yearly(df, sv):
    """개업 연도별 3년 내 폐업률과 개업 수를 각각 별도 그림으로 저장."""
    yr = df.groupby("open_year")["closed_3y"].agg(["size", "mean"])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(yr.index, yr["mean"] * 100, color=C_CLOSE, marker="o", lw=2)
    ax.set_ylim(0, yr["mean"].max() * 120)
    for y in (yr["mean"].idxmin(), yr.index.max()):          # 최저 연도와 마지막 연도
        ax.annotate(f"{yr.loc[y, 'mean']:.1%}", (y, yr.loc[y, "mean"] * 100), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=10, color=C_CLOSE)
    ax.set_xlabel("개업연도"); ax.set_ylabel("3년 내 폐업률(%)"); ax.set_title("개업 연도별 3년 내 폐업률")
    sv.fig(fig, "01_yearly_closure_rate")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(yr.index, yr["size"], color=C_OPEN, alpha=0.8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}천" if v >= 1000 else f"{v:.0f}"))
    ax.set_xlabel("개업연도"); ax.set_ylabel("개업 수"); ax.set_title("연도별 개업 수 (분석 대상)")
    sv.fig(fig, "01b_yearly_open_count")


def eda(df, sv):
    sv.table(df[NUM_COLS + ["closed_3y"]].describe().T.rename(index=KOR).round(2), "01_descriptive_stats")

    plot_yearly(df, sv)

    biz = df.groupby("biz_type")["closed_3y"].agg(["size", "mean"]).query("size >= 100").sort_values("mean")
    sv.table(biz.rename(columns={"size": "가게 수", "mean": "3년 내 폐업률"}), "02_closure_rate_by_biz")
    fig, ax = plt.subplots(figsize=(8, max(4, len(biz) * 0.3)))
    rate_bar(ax, biz.index, biz["mean"], biz["size"], df["closed_3y"].mean(), C_CLOSE,
             "업태별 3년 내 폐업률 (100곳 이상 업태)")
    sv.fig(fig, "02_closure_rate_by_biz")

    s = df.sample(min(len(df), 20_000), random_state=SEED)
    fig, ax = plt.subplots(figsize=(7, 6))
    for v, c, lab in [(0, C_OPEN, "3년 이상 생존"), (1, C_CLOSE, "3년 내 폐업")]:
        t = s[s["closed_3y"] == v]
        ax.scatter(t["lon"], t["lat"], s=2, alpha=0.35, color=c, label=lab)
    ax.set_xlabel("경도"); ax.set_ylabel("위도"); ax.legend(markerscale=6)
    ax.set_title("음식점 위치와 3년 내 폐업 여부 (표본 2만 곳)")
    sv.fig(fig, "03_location_scatter")

    box_cols = ["n_all_500m", "n_same_500m", "n_closed_before_500m", "area", "dist_station_m"]
    fig, axes = plt.subplots(1, len(box_cols), figsize=(3.2 * len(box_cols), 4))
    for ax, col in zip(axes, box_cols):
        bp = ax.boxplot([df.loc[df["closed_3y"] == k, col] for k in (0, 1)], labels=["생존", "폐업"],
                        showfliers=False, patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], [C_OPEN, C_CLOSE]):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax.set_title(KOR[col], fontsize=10)
    fig.suptitle("3년 내 폐업 여부별 분포 (이상치 표시 생략)")
    sv.fig(fig, "04_boxplots")

    corr = df[NUM_COLS + ["closed_3y"]].corr()
    sv.table(corr.round(3).rename(index=KOR, columns=KOR), "03_correlation")
    labels = [KOR[c] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("변수 간 상관계수")
    sv.fig(fig, "05_correlation_heatmap")
    print("타깃과의 상관계수:\n", corr["closed_3y"].drop("closed_3y").sort_values().rename(KOR).round(3))


# ---------------------------------------------------------------- 2. 상권 유형
def market_types(df, sv):
    cols = ["n_all_500m", "same_ratio_500m", "n_closed_before_500m", "dist_station_m"]
    Xc = StandardScaler().fit_transform(df[cols])
    Xs = Xc[np.random.RandomState(SEED).choice(len(Xc), min(len(Xc), 30_000), replace=False)]

    ks = range(2, 10)
    inertia = [KMeans(k, n_init=10, random_state=SEED).fit(Xs).inertia_ for k in ks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(list(ks), inertia, marker="o"); ax.axvline(K_CLUSTERS, color="gray", ls="--")
    ax.set_xlabel("군집 수 k"); ax.set_ylabel("군집 내 제곱합(inertia)"); ax.set_title("엘보 방법으로 군집 수 정하기")
    sv.fig(fig, "06_kmeans_elbow")

    df["market_type"] = KMeans(K_CLUSTERS, n_init=10, random_state=SEED).fit(Xs).predict(Xc)
    prof = df.groupby("market_type")[cols + ["closed_3y"]].mean()
    prof["가게 수"] = df["market_type"].value_counts().sort_index()
    sv.table(prof.round(3).rename(columns=KOR), "04_market_type_profile")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([f"유형 {i}" for i in prof.index], prof["closed_3y"] * 100, color=C_CLOSE)
    ax.axhline(df["closed_3y"].mean() * 100, color="gray", ls="--", label="전체 평균")
    for i, v in enumerate(prof["closed_3y"]):
        ax.text(i, v * 100 + 0.5, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_ylabel("3년 내 폐업률(%)"); ax.set_title("상권 유형별 3년 내 폐업률"); ax.legend()
    sv.fig(fig, "07_market_type_closure")


# ---------------------------------------------------------------- 3. 모델 비교
def candidates(spw):
    """(모델, 그리드). 모두 클래스 불균형을 보정한다."""
    return {
        "결정트리": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                 {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [20, 100]}),
        "로지스틱 회귀": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
                    {"logisticregression__C": [0.1, 1.0]}),
        "랜덤포레스트": (RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED),
                   {"max_depth": [8, 14, 20], "min_samples_leaf": [20, 50]}),
        "XGBoost": (XGBClassifier(n_estimators=300, scale_pos_weight=spw, eval_metric="logloss",
                                  n_jobs=-1, random_state=SEED),
                    {"max_depth": [4, 6], "learning_rate": [0.05, 0.1]}),
        "LightGBM": (LGBMClassifier(n_estimators=300, scale_pos_weight=spw, importance_type="gain",
                                    verbose=-1, n_jobs=-1, random_state=SEED),
                     {"num_leaves": [31, 63], "learning_rate": [0.05, 0.1]}),
    }


def subsample(X, y, n):
    if len(X) <= n:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=SEED)
    return Xs, ys


def scores(y, p):
    pred = (p >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, p)}


def compare_models(X_tr, X_te, y_tr, y_te, sv):
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    Xg, yg = subsample(X_tr, y_tr, GRID_SAMPLE)
    Xcv, ycv = subsample(X_tr, y_tr, CV_SAMPLE)
    skf3 = StratifiedKFold(3, shuffle=True, random_state=SEED)
    skf5 = StratifiedKFold(5, shuffle=True, random_state=SEED)

    models, probas, rows, best_params = {}, {}, [], {}
    for name, (est, grid) in candidates(spw).items():
        gs = GridSearchCV(est, grid, cv=skf3, scoring="roc_auc", n_jobs=-1).fit(Xg, yg)
        model = gs.best_estimator_.fit(X_tr, y_tr)
        cv = cross_validate(model, Xcv, ycv, cv=skf5, scoring=["roc_auc", "recall"], n_jobs=-1)
        models[name], best_params[name] = model, gs.best_params_
        probas[name] = model.predict_proba(X_te)[:, 1]
        rows.append({"모델": name, **scores(y_te, probas[name]),
                     "CV ROC-AUC": f"{cv['test_roc_auc'].mean():.3f}±{cv['test_roc_auc'].std():.3f}",
                     "CV Recall": f"{cv['test_recall'].mean():.3f}±{cv['test_recall'].std():.3f}"})
        print(f"  {name:8s} AUC {rows[-1]['ROC-AUC']:.3f}  Recall {rows[-1]['Recall']:.3f}  {gs.best_params_}")

    vote = VotingClassifier([(n, models[n]) for n in ("로지스틱 회귀", "랜덤포레스트", "LightGBM")],
                            voting="soft", n_jobs=-1).fit(X_tr, y_tr)
    models["Voting"], probas["Voting"] = vote, vote.predict_proba(X_te)[:, 1]
    rows.append({"모델": "Voting", **scores(y_te, probas["Voting"])})

    result = pd.DataFrame(rows).set_index("모델")
    sv.table(result.round(3), "05_model_performance")
    sv.table(pd.Series(best_params), "06_best_params")
    print(result.round(3))
    return models, probas, result


def performance_plots(y_te, probas, result, best, sv):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(result)
    for i, (name, r) in enumerate(result[metrics].iterrows()):
        ax.bar(np.arange(len(metrics)) + i * w, r.values, w, label=name)
    ax.set_xticks(np.arange(len(metrics)) + w * (len(result) - 1) / 2); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1); ax.set_title("모델별 테스트 성능 (임계값 0.5)"); ax.legend(fontsize=8, ncol=3)
    sv.fig(fig, "08_model_metrics")

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, lw=2 if name == best else 1, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("위양성률 (FPR)"); ax.set_ylabel("재현율 (TPR)"); ax.set_title("모델별 ROC 곡선"); ax.legend(fontsize=8)
    sv.fig(fig, "09_roc_curves")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = confusion_matrix(y_te, (probas[best] >= 0.5).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["생존", "폐업"]).plot(ax=ax, cmap="Blues", values_format=",")
    ax.set_title(f"혼동행렬 — {best}")
    sv.fig(fig, "10_confusion_matrix")

    prec, rec, thr = precision_recall_curve(y_te, probas[best])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thr, prec[:-1], label="Precision", color=C_OPEN)
    ax.plot(thr, rec[:-1], label="Recall", color=C_CLOSE)
    ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("폐업 판정 임계값"); ax.set_title(f"임계값별 Precision·Recall — {best}"); ax.legend()
    sv.fig(fig, "11_precision_recall_threshold")


# ---------------------------------------------------------------- 4. 변수 중요도
def importance(models, result, X, X_tr, y_tr, region_col, sv):
    def group(col):
        return "biz_type" if col.startswith("biz_") else region_col if col.startswith("rg_") else col

    def pretty(col):
        if col.startswith("biz_"):
            return f"업태={col[4:]}"
        if col.startswith("rg_"):
            return f"{KOR[region_col]}={col[3:]}"
        return KOR.get(col, col)

    tree_name = result.loc[["랜덤포레스트", "XGBoost", "LightGBM"], "ROC-AUC"].idxmax()
    imp = pd.Series(models[tree_name].feature_importances_, index=X.columns, dtype=float)
    imp /= imp.sum()
    grouped = imp.groupby(imp.index.map(group)).sum().sort_values(ascending=False)
    sv.table(imp.sort_values(ascending=False), "07_feature_importance", header=["importance"])
    sv.table(grouped.rename(KOR), "08_feature_importance_grouped", header=["importance"])
    print(f"\n변수 중요도 ({tree_name}, 더미 합산)\n", grouped.rename(KOR).round(3))

    top = imp.sort_values(ascending=False).head(10)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh([pretty(c) for c in top.index], top.values, color=C_OPEN)
    axes[0].set_title("개별 변수 중요도 상위 10")
    axes[1].barh([KOR.get(c, c) for c in grouped.index[::-1]], grouped.values[::-1], color=C_CLOSE)
    axes[1].set_title("원래 변수 기준 중요도 (더미 합산)")
    fig.suptitle(f"Feature Importance — {tree_name}")
    sv.fig(fig, "12_feature_importance")

    dt = DecisionTreeClassifier(max_depth=3, class_weight="balanced", min_samples_leaf=100,
                                random_state=SEED).fit(X_tr, y_tr)
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(dt, feature_names=[pretty(c) for c in X.columns], class_names=["생존", "폐업"],
              filled=True, rounded=True, fontsize=8, impurity=False, proportion=True, ax=ax)
    ax.set_title("결정트리 규칙 (깊이 3)")
    sv.fig(fig, "13_decision_tree_rules")


# ---------------------------------------------------------------- 5. 시간 기반 검증, 지역 비교
def time_split(df, X, y, model, name, sv):
    past = (df["open_year"] <= TIME_SPLIT_YEAR).values
    p = clone(model).fit(X[past], y[past]).predict_proba(X[~past])[:, 1]
    res = pd.DataFrame([{"검증 방식": f"~{TIME_SPLIT_YEAR} 학습 → {TIME_SPLIT_YEAR + 1}~ 테스트",
                         "모델": name, **scores(y[~past], p)}])
    sv.table(res.round(3), "09_time_split_performance", index=False)
    print("\n시간 기반 검증\n", res.round(3).to_string(index=False))


def region_compare(df, X_te, y_te, p_best, sv):
    rg = df.groupby("sido")["closed_3y"].agg(["size", "mean"]).query("size >= 1000").sort_values("mean")
    sv.table(rg.rename(columns={"size": "가게 수", "mean": "3년 내 폐업률"}), "10_closure_rate_by_sido")
    fig, ax = plt.subplots(figsize=(8, 6))
    rate_bar(ax, rg.index, rg["mean"], rg["size"], df["closed_3y"].mean(),
             [C_OPEN if s in CAPITAL else "#8C8C8C" for s in rg.index], "시도별 3년 내 폐업률 (파란색: 수도권)")
    sv.fig(fig, "14_closure_rate_by_sido")

    cap = df.loc[X_te.index, "sido"].isin(CAPITAL).values
    rows = [{"지역": label, "테스트 수": int(m.sum()), "폐업률": y_te.values[m].mean(),
             **scores(y_te.values[m], p_best[m])} for label, m in [("수도권", cap), ("비수도권", ~cap)]]
    sv.table(pd.DataFrame(rows).round(3), "11_performance_by_region", index=False)
    print("\n지역별 성능\n", pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="restaurant_features")
    ap.add_argument("--sido", help="이 시도만 분석 (예: 서울특별시)")
    ap.add_argument("--out", default="national", help="results/ 아래 결과 폴더 이름")
    args = ap.parse_args()

    setup_plot()
    sv = Saver(args.out)
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql(f"SELECT * FROM {args.table}", conn, parse_dates=["open_date", "close_date"])
    if args.sido:
        df = df[df["sido"] == args.sido].reset_index(drop=True)
    print(f"분석 대상 {len(df):,}곳 / 3년 내 폐업률 {df['closed_3y'].mean():.1%}")

    region_col = "sido" if df["sido"].nunique() > 1 else "sigungu"   # 전국은 시도, 한 시도면 시군구
    eda(df, sv)
    market_types(df, sv)

    top_biz = df["biz_type"].value_counts().index[:TOP_BIZ]
    X, y = build_features(df, top_biz, region_col), df["closed_3y"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"학습 {len(X_tr):,} / 테스트 {len(X_te):,} / 변수 {X.shape[1]}개")

    models, probas, result = compare_models(X_tr, X_te, y_tr, y_te, sv)
    best = result["ROC-AUC"].idxmax()
    print(f"최고 모델(ROC-AUC): {best}")
    performance_plots(y_te, probas, result, best, sv)
    importance(models, result, X, X_tr, y_tr, region_col, sv)
    time_split(df, X, y, models[best], best, sv)
    if region_col == "sido":
        region_compare(df, X_te, y_te, probas[best], sv)
    print(f"\n결과: {sv.fig_dir.parent}")


if __name__ == "__main__":
    main()
