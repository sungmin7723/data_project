# -*- coding: utf-8 -*-
"""
03_modeling.py  —  EDA → 상권 유형(K-means) → 모델 비교 → 튜닝 → Feature Importance → 결과 저장

입력: restaurant.db 의 restaurant_features  (02_preprocess.py → 01b_crawl_station.py 순서로 생성)
출력: results/figures/*.png  (보고서·발표용 그림)
      results/tables/*.csv   (보고서 표: 기술통계, 업태별 폐업률, 모델 성능, 변수 중요도)

Colab: 셀(# %%) 단위로 나눠 실행해도 됩니다. 한글 폰트는 먼저 아래를 실행하고 런타임 재시작.
    !apt-get -qq install fonts-nanum
"""

# %% ---------------------------------------------------------------- 0. 설정
from pathlib import Path
import os
import re
import sqlite3
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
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

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

warnings.filterwarnings("ignore")

# 프로젝트 폴더 기준 경로 (어디서 실행해도 같은 위치를 씀)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = os.environ.get("RESTAURANT_DB", str(DATA_DIR / "restaurant.db"))
TABLE = "restaurant_features"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

SEED = 42
TEST_SIZE = 0.2
TOP_BIZ = 10              # 업태 상위 10개만 개별 변수, 나머지는 '기타'
GRID_SAMPLE = 30_000      # GridSearch는 표본으로 (시간 절약). None이면 전체
CV_SAMPLE = 50_000        # 5-fold 교차검증 점수도 표본으로
TIME_SPLIT_YEAR = 2020    # 시간 기반 검증: ~2020 개업으로 학습 → 2021~ 개업으로 테스트
K_CLUSTERS = 4            # K-means 군집 수 (엘보 그래프 보고 조정)


def set_korean_font():
    """Windows: 맑은 고딕 / Colab: 나눔고딕 / Mac: AppleGothic"""
    for path in fm.findSystemFonts():
        if "Nanum" in path:
            fm.fontManager.addfont(path)
    names = {f.name for f in fm.fontManager.ttflist}
    for name in ("NanumGothic", "Malgun Gothic", "AppleGothic"):
        if name in names:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


set_korean_font()
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
C_OPEN, C_CLOSE = "#4C72B0", "#DD5555"      # 생존 / 폐업 색 (모든 그림 공통)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
    print(f"  그림 저장: {name}.png")


# %% ---------------------------------------------------------------- 1. 데이터 불러오기
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql(f"SELECT * FROM {TABLE}", conn, parse_dates=["open_date", "close_date"])
conn.close()

HAS_STATION = "dist_station_m" in df.columns
print(f"분석 대상 {len(df):,}건 / 3년 내 폐업률 {df['closed_3y'].mean():.1%} / 역 변수 {'있음' if HAS_STATION else '없음(01b 미실행)'}")

df["area_log"] = np.log1p(df["area"])
top_biz = df["biz_type"].value_counts().index[:TOP_BIZ]
df["biz_group"] = df["biz_type"].where(df["biz_type"].isin(top_biz), "기타")

NUM_COLS = ["area", "open_year", "open_month", "n_same_500m", "n_all_500m",
            "n_closed_before_500m", "same_ratio_500m"]
if HAS_STATION:
    NUM_COLS += ["dist_station_m", "n_station_500m", "station_area"]

# 보기 좋은 한글 이름 (그림·표용)
KOR = {"area": "면적", "area_log": "면적(log)", "open_year": "개업연도", "open_month": "개업월",
       "n_same_500m": "500m 내 같은 업태 수", "n_all_500m": "500m 내 전체 음식점 수",
       "n_closed_before_500m": "500m 내 직전 3년 폐업 수", "same_ratio_500m": "같은 업태 비율",
       "dist_station_m": "최근접 역 거리", "n_station_500m": "500m 내 역 수",
       "station_area": "역세권 여부", "closed_3y": "3년 내 폐업", "biz_type": "업태",
       "sigungu": "자치구", "market_type": "상권 유형"}


# %% ---------------------------------------------------------------- 2. EDA
print("\n[2] EDA")

# 2-1. 기술통계
desc = df[NUM_COLS + ["closed_3y"]].describe().T.rename(index=KOR)
desc.round(2).to_csv(os.path.join(TAB_DIR, "01_descriptive_stats.csv"), encoding="utf-8-sig")
print(desc.round(2))

# 2-2. 연도별 개업 수와 3년 내 폐업률
yr = df.groupby("open_year").agg(n=("closed_3y", "size"), rate=("closed_3y", "mean"))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(yr.index, yr["n"], color=C_OPEN, alpha=0.8, label="개업 수")
ax.set_xlabel("개업연도"); ax.set_ylabel("개업 수")
ax2 = ax.twinx()
ax2.plot(yr.index, yr["rate"] * 100, color=C_CLOSE, marker="o", label="3년 내 폐업률")
ax2.set_ylabel("3년 내 폐업률(%)"); ax2.spines["right"].set_visible(True)
ax2.set_ylim(0, yr["rate"].max() * 100 * 1.3)          # 0부터 시작 → 변동 과장 방지
ax.set_ylim(0, yr["n"].max() * 1.3)                    # 위쪽 여백에 범례
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.9), frameon=False)
ax.set_title("연도별 개업 수와 3년 내 폐업률")
save(fig, "01_yearly_open_close")

# 2-3. 업태별 3년 내 폐업률
biz = (df.groupby("biz_type")["closed_3y"].agg(["size", "mean"])
       .query("size >= 100").sort_values("mean"))
biz.rename(columns={"size": "가게 수", "mean": "3년 내 폐업률"}).to_csv(
    os.path.join(TAB_DIR, "02_closure_rate_by_biz.csv"), encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8, max(4, len(biz) * 0.3)))
ax.barh(biz.index, biz["mean"] * 100, color=C_CLOSE)
ax.axvline(df["closed_3y"].mean() * 100, color="gray", ls="--", label="전체 평균")
for i, (v, n) in enumerate(zip(biz["mean"], biz["size"])):
    ax.text(v * 100 + 0.5, i, f"{v:.0%} (n={n:,})", va="center", fontsize=8)
ax.set_xlabel("3년 내 폐업률(%)"); ax.set_title("업태별 3년 내 폐업률 (100곳 이상 업태)")
ax.legend()
save(fig, "02_closure_rate_by_biz")

# 2-4. 위치 산점도
s = df.sample(min(len(df), 20_000), random_state=SEED)
fig, ax = plt.subplots(figsize=(7, 6))
for v, c, lab in [(0, C_OPEN, "3년 이상 생존"), (1, C_CLOSE, "3년 내 폐업")]:
    t = s[s["closed_3y"] == v]
    ax.scatter(t["lon"], t["lat"], s=2, alpha=0.35, color=c, label=lab)
ax.set_xlabel("경도"); ax.set_ylabel("위도"); ax.set_title("음식점 위치와 3년 내 폐업 여부 (표본 2만 곳)")
ax.legend(markerscale=6)
save(fig, "03_location_scatter")

# 2-5. 폐업 여부별 상자그림
box_cols = ["n_all_500m", "n_same_500m", "n_closed_before_500m", "area"]
if HAS_STATION:
    box_cols.append("dist_station_m")
fig, axes = plt.subplots(1, len(box_cols), figsize=(3.2 * len(box_cols), 4))
for ax, col in zip(axes, box_cols):
    bp = ax.boxplot([df.loc[df["closed_3y"] == 0, col], df.loc[df["closed_3y"] == 1, col]],
                    labels=["생존", "폐업"], showfliers=False, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], [C_OPEN, C_CLOSE]):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_title(KOR[col], fontsize=10)
fig.suptitle("3년 내 폐업 여부별 분포 (이상치 표시 생략)")
save(fig, "04_boxplots")

# 2-6. 상관 히트맵
corr = df[NUM_COLS + ["closed_3y"]].corr()
corr.round(3).rename(index=KOR, columns=KOR).to_csv(os.path.join(TAB_DIR, "03_correlation.csv"),
                                                    encoding="utf-8-sig")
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
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("변수 간 상관계수")
save(fig, "05_correlation_heatmap")
print("타깃과 상관계수:\n", corr["closed_3y"].drop("closed_3y").sort_values().rename(KOR).round(3))


# %% ---------------------------------------------------------------- 3. 상권 유형 (K-means)
print("\n[3] K-means 상권 유형")
CL_COLS = ["n_all_500m", "same_ratio_500m", "n_closed_before_500m"]
if HAS_STATION:
    CL_COLS.append("dist_station_m")
Xc = StandardScaler().fit_transform(df[CL_COLS])
Xc_s = Xc[np.random.RandomState(SEED).choice(len(Xc), min(len(Xc), 30_000), replace=False)]

ks = range(2, 10)
inertia = [KMeans(k, n_init=10, random_state=SEED).fit(Xc_s).inertia_ for k in ks]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(list(ks), inertia, marker="o")
ax.axvline(K_CLUSTERS, color="gray", ls="--")
ax.set_xlabel("군집 수 k"); ax.set_ylabel("군집 내 제곱합(inertia)"); ax.set_title("엘보 방법으로 군집 수 정하기")
save(fig, "06_kmeans_elbow")

km = KMeans(K_CLUSTERS, n_init=10, random_state=SEED).fit(Xc_s)
df["market_type"] = km.predict(Xc)
prof = df.groupby("market_type")[CL_COLS + ["closed_3y"]].mean()
prof["가게 수"] = df["market_type"].value_counts().sort_index()
prof.round(3).rename(columns=KOR).to_csv(os.path.join(TAB_DIR, "04_market_type_profile.csv"),
                                         encoding="utf-8-sig")
print(prof.round(2))

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([f"유형 {i}" for i in prof.index], prof["closed_3y"] * 100, color=C_CLOSE)
ax.axhline(df["closed_3y"].mean() * 100, color="gray", ls="--", label="전체 평균")
for i, v in enumerate(prof["closed_3y"]):
    ax.text(i, v * 100 + 0.5, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylabel("3년 내 폐업률(%)"); ax.set_title("상권 유형별 3년 내 폐업률"); ax.legend()
save(fig, "07_market_type_closure")


# %% ---------------------------------------------------------------- 4. 모델링 데이터
X = pd.concat([df[NUM_COLS],
               pd.get_dummies(df["biz_group"], prefix="biz", dtype=int),
               pd.get_dummies(df["sigungu"], prefix="gu", dtype=int)], axis=1)
# LightGBM은 변수 이름에 JSON 특수문자(, : " [ ] { })를 허용하지 않음 → 예: '외국음식전문점(인도,태국등)'
X.columns = [re.sub(r'[":\[\]{}\\]', "", str(c)).replace(",", "·") for c in X.columns]
y = df["closed_3y"].astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
spw = (y_tr == 0).sum() / (y_tr == 1).sum()       # XGBoost/LGBM 불균형 가중치
print(f"\n[4] 학습 {len(X_tr):,} / 테스트 {len(X_te):,} / 변수 {X.shape[1]}개 / 폐업:생존 = 1:{spw:.2f}")


def sample(Xa, ya, n):
    if n is None or len(Xa) <= n:
        return Xa, ya
    Xs, _, ys, _ = train_test_split(Xa, ya, train_size=n, stratify=ya, random_state=SEED)
    return Xs, ys


# (모델, 그리드) — 모두 불균형 보정 적용
CANDIDATES = {
    "결정트리": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
             {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [20, 100]}),
    "로지스틱 회귀": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
                {"logisticregression__C": [0.1, 1.0]}),
    "랜덤포레스트": (RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
               {"max_depth": [8, 14, None], "min_samples_leaf": [5, 20]}),
}
if XGBClassifier:
    CANDIDATES["XGBoost"] = (XGBClassifier(n_estimators=300, scale_pos_weight=spw, eval_metric="logloss",
                                           n_jobs=-1, random_state=SEED),
                             {"max_depth": [4, 6], "learning_rate": [0.05, 0.1]})
if LGBMClassifier:
    CANDIDATES["LightGBM"] = (LGBMClassifier(n_estimators=300, scale_pos_weight=spw, verbose=-1,
                                             importance_type="gain",   # 분할 횟수 대신 정보 이득 기준
                                             n_jobs=-1, random_state=SEED),
                              {"num_leaves": [31, 63], "learning_rate": [0.05, 0.1]})


# %% ---------------------------------------------------------------- 5. 튜닝 + 교차검증 + 테스트
print("\n[5] GridSearchCV → 5-fold 교차검증 → 테스트")
skf3 = StratifiedKFold(3, shuffle=True, random_state=SEED)
skf5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xg, yg = sample(X_tr, y_tr, GRID_SAMPLE)
Xcv, ycv = sample(X_tr, y_tr, CV_SAMPLE)

models, rows, probas, best_params = {}, [], {}, {}


def evaluate(name, model, cv=True):
    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    row = {"모델": name,
           "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
           "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
           "ROC-AUC": roc_auc_score(y_te, p)}
    if cv:
        sc = cross_validate(model, Xcv, ycv, cv=skf5, scoring=["roc_auc", "recall"], n_jobs=-1)
        row["CV ROC-AUC"] = f"{sc['test_roc_auc'].mean():.3f}±{sc['test_roc_auc'].std():.3f}"
        row["CV Recall"] = f"{sc['test_recall'].mean():.3f}±{sc['test_recall'].std():.3f}"
    probas[name] = p
    rows.append(row)
    print(f"  {name:8s} AUC {row['ROC-AUC']:.3f}  Recall {row['Recall']:.3f}  Precision {row['Precision']:.3f}")


for name, (est, grid) in CANDIDATES.items():
    gs = GridSearchCV(est, grid, cv=skf3, scoring="roc_auc", n_jobs=-1).fit(Xg, yg)
    best_params[name] = gs.best_params_
    model = gs.best_estimator_.fit(X_tr, y_tr)        # 최적 파라미터로 전체 학습셋 재학습
    models[name] = model
    print(f"  {name} 최적 파라미터: {gs.best_params_}")
    evaluate(name, model)

# Soft Voting: 로지스틱 + 랜덤포레스트 + 부스팅 1개
boost = "LightGBM" if "LightGBM" in models else ("XGBoost" if "XGBoost" in models else None)
vote_members = [(n, models[n]) for n in ["로지스틱 회귀", "랜덤포레스트", boost] if n]
vote = VotingClassifier(vote_members, voting="soft", n_jobs=-1).fit(X_tr, y_tr)
models["Voting"] = vote
evaluate("Voting", vote, cv=False)

result = pd.DataFrame(rows).set_index("모델")
result.round(3).to_csv(os.path.join(TAB_DIR, "05_model_performance.csv"), encoding="utf-8-sig")
pd.Series(best_params).to_csv(os.path.join(TAB_DIR, "06_best_params.csv"), encoding="utf-8-sig")
print("\n", result.round(3))

best_name = result["ROC-AUC"].idxmax()
print(f"\n최고 모델(ROC-AUC 기준): {best_name}")


# %% ---------------------------------------------------------------- 6. 성능 그림
# 6-1. 모델별 지표 막대
metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(9, 4.5))
w = 0.8 / len(result)
for i, (name, r) in enumerate(result[metrics].iterrows()):
    ax.bar(np.arange(len(metrics)) + i * w, r.values, w, label=name)
ax.set_xticks(np.arange(len(metrics)) + w * (len(result) - 1) / 2); ax.set_xticklabels(metrics)
ax.set_ylim(0, 1); ax.set_title("모델별 테스트 성능 (임계값 0.5)"); ax.legend(fontsize=8, ncol=3)
save(fig, "08_model_metrics")

# 6-2. ROC 곡선
fig, ax = plt.subplots(figsize=(6, 6))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    ax.plot(fpr, tpr, lw=2 if name == best_name else 1, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("위양성률 (FPR)"); ax.set_ylabel("재현율 (TPR)"); ax.set_title("모델별 ROC 곡선"); ax.legend(fontsize=8)
save(fig, "09_roc_curves")

# 6-3. 혼동행렬 (최고 모델)
cm = confusion_matrix(y_te, (probas[best_name] >= 0.5).astype(int))
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=["생존", "폐업"]).plot(ax=ax, cmap="Blues", values_format=",")
ax.set_title(f"혼동행렬 — {best_name}")
save(fig, "10_confusion_matrix")

# 6-4. 임계값에 따른 Precision·Recall 트레이드오프
prec, rec, thr = precision_recall_curve(y_te, probas[best_name])
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(thr, prec[:-1], label="Precision", color=C_OPEN)
ax.plot(thr, rec[:-1], label="Recall", color=C_CLOSE)
ax.axvline(0.5, color="gray", ls="--", lw=0.8)
ax.set_xlabel("폐업 판정 임계값"); ax.set_ylabel("값"); ax.set_title(f"임계값별 Precision·Recall — {best_name}")
ax.legend()
save(fig, "11_precision_recall_threshold")


# %% ---------------------------------------------------------------- 7. Feature Importance
def group_of(col):
    if col.startswith("biz_"):
        return "biz_type"
    if col.startswith("gu_"):
        return "sigungu"
    return col


# 트리 앙상블 중 ROC-AUC가 가장 높은 모델의 중요도를 사용
tree_name = result.loc[[n for n in ("랜덤포레스트", "XGBoost", "LightGBM") if n in result.index], "ROC-AUC"].idxmax()
imp_model = models[tree_name]
imp = pd.Series(imp_model.feature_importances_, index=X.columns, dtype=float)
imp = imp / imp.sum()
imp_group = imp.groupby(imp.index.map(group_of)).sum().sort_values(ascending=False)

imp.sort_values(ascending=False).to_csv(os.path.join(TAB_DIR, "07_feature_importance.csv"),
                                        encoding="utf-8-sig", header=["importance"])
imp_group.rename(KOR).to_csv(os.path.join(TAB_DIR, "08_feature_importance_grouped.csv"),
                             encoding="utf-8-sig", header=["importance"])
print(f"\n[7] 변수 중요도 ({tree_name}) — 원래 변수 기준\n", imp_group.rename(KOR).round(3))


def pretty(col):
    if col.startswith("biz_"):
        return f"업태={col[4:]}"
    if col.startswith("gu_"):
        return f"자치구={col[3:]}"
    return KOR.get(col, col)


top = imp.sort_values(ascending=False).head(10)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].barh([pretty(c) for c in top.index], top.values, color=C_OPEN)
axes[0].set_title("개별 변수 중요도 상위 10")
g = imp_group[::-1]
axes[1].barh([KOR.get(c, c) for c in g.index], g.values, color=C_CLOSE)
axes[1].set_title("원래 변수 기준 중요도 (더미 합산)")
fig.suptitle(f"Feature Importance — {tree_name}")
save(fig, "12_feature_importance")

# 결정트리 규칙 시각화 (해석용, 깊이 3)
dt3 = DecisionTreeClassifier(max_depth=3, class_weight="balanced", min_samples_leaf=100,
                             random_state=SEED).fit(X_tr, y_tr)
fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(dt3, feature_names=[pretty(c) for c in X.columns], class_names=["생존", "폐업"],
          filled=True, rounded=True, fontsize=8, impurity=False, proportion=True, ax=ax)
ax.set_title("결정트리 규칙 (깊이 3)")
save(fig, "13_decision_tree_rules")


# %% ---------------------------------------------------------------- 8. 시간 기반 검증
print(f"\n[8] 시간 기반 검증: ~{TIME_SPLIT_YEAR} 개업 학습 → {TIME_SPLIT_YEAR + 1}~ 개업 테스트")
past = df["open_year"] <= TIME_SPLIT_YEAR
if past.all() or (~past).sum() < 100:
    print("  테스트 연도 데이터가 부족해서 건너뜀")
else:
    from sklearn.base import clone
    tm = clone(models[best_name]).fit(X[past], y[past])
    p = tm.predict_proba(X[~past])[:, 1]
    pred = (p >= 0.5).astype(int)
    time_res = pd.DataFrame([{
        "검증 방식": f"시간 분할 (~{TIME_SPLIT_YEAR} → {TIME_SPLIT_YEAR + 1}~)", "모델": best_name,
        "Accuracy": accuracy_score(y[~past], pred), "Precision": precision_score(y[~past], pred),
        "Recall": recall_score(y[~past], pred), "F1": f1_score(y[~past], pred),
        "ROC-AUC": roc_auc_score(y[~past], p)}])
    time_res.round(3).to_csv(os.path.join(TAB_DIR, "09_time_split_performance.csv"),
                             index=False, encoding="utf-8-sig")
    print(time_res.round(3).to_string(index=False))
    print("  ※ 무작위 분할보다 크게 낮으면 '시기 변화(코로나 등)에 따른 성능 저하'로 한계에 기재")

print(f"\n완료: 그림 → {FIG_DIR}/  표 → {TAB_DIR}/")
