# SUPPLEMENTARY ANALYSIS — Cross-Domain Author Skill Transfer
# Does economy-business accuracy predict geopolitics accuracy
# beyond the within-category geopolitics prior?
# Save as notebooks/geopolitics/cross_domain_author_analysis.py

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

TARGET = "comment_was_right"
CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")

# Load both datasets
eco = pd.read_csv("data/features_binary_v2.csv")
geo = pd.read_csv("data/geopolitics/features_geopolitics.csv")

eco["resolved_at"] = pd.to_datetime(eco["resolved_at"], utc=True, errors="coerce")
geo["resolved_at"] = pd.to_datetime(geo["resolved_at"], utc=True, errors="coerce")

# ─── Step 1: Economy-business author accuracy rates ───────────────────────
eco_m = eco[eco[TARGET].notna()].copy()
eco_author_acc = eco_m.groupby("username")[TARGET].agg(
    eco_accuracy_rate = "mean",
    eco_n_comments    = "count"
).reset_index()
eco_author_acc = eco_author_acc[eco_author_acc["eco_n_comments"] >= 3]
print(f"Economy-business authors (>=3 comments): {len(eco_author_acc)}")

# ─── Step 2: Merge eco accuracy into geopolitics ──────────────────────────
geo_m = geo[geo[TARGET].notna()].copy()
geo_m = geo_m.merge(
    eco_author_acc[["username", "eco_accuracy_rate", "eco_n_comments"]],
    on="username", how="left"
)
geo_m["has_eco_prior"] = (geo_m["eco_accuracy_rate"].notna()).astype(int)
geo_m["eco_is_new"]    = (geo_m["eco_accuracy_rate"].isna()).astype(int)
geo_m["eco_accuracy_rate"] = geo_m["eco_accuracy_rate"].fillna(
    geo_m["eco_accuracy_rate"].mean()
)

print(f"Geopolitics comments with eco prior: "
      f"{geo_m['has_eco_prior'].sum()} "
      f"({geo_m['has_eco_prior'].mean()*100:.1f}%)")

# ─── Step 3: Univariate correlations ──────────────────────────────────────
shared = geo_m[geo_m["has_eco_prior"] == 1].copy()
r_eco, p_eco = stats.pointbiserialr(
    shared[TARGET], shared["eco_accuracy_rate"]
)
geo_prior_filled = geo_m["author_prior_accuracy_rate"].fillna(
    geo_m["author_prior_accuracy_rate"].mean()
)
r_geo, p_geo = stats.pointbiserialr(geo_m[TARGET], geo_prior_filled)

print(f"\nr(eco_prior, geo_accuracy):  {r_eco:.4f}, p={p_eco:.4f}")
print(f"r(geo_prior, geo_accuracy):  {r_geo:.4f}, p={p_geo:.4f}")

# ─── Step 4: Incremental model ────────────────────────────────────────────
geo_m["probability_extremity"] = geo_m["probability_extremity"].fillna(0)
geo_m["author_is_new"] = geo_m["author_prior_accuracy_rate"].isna().astype(int)
geo_m["author_prior_accuracy_rate"] = geo_m["author_prior_accuracy_rate"].fillna(
    geo_m["author_prior_accuracy_rate"].mean()
)

CONTROL      = ["comment_lifetime_pct"]
AUTHOR_GEO   = ["author_prior_accuracy_rate", "author_is_new"]
AUTHOR_ECO   = ["eco_accuracy_rate", "eco_is_new"]
AUTHOR_BOTH  = ["author_prior_accuracy_rate", "author_is_new",
                "eco_accuracy_rate", "eco_is_new"]

train = geo_m[geo_m["resolved_at"] < CUTOFF].copy()
test  = geo_m[geo_m["resolved_at"] >= CUTOFF].copy()

def fit_auc(feats, train_df, test_df):
    if len(test_df[TARGET].unique()) < 2:
        return None, None
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", C=1.0,
            max_iter=1000, random_state=42
        ))
    ])
    pipe.fit(train_df[feats], train_df[TARGET])
    prob = pipe.predict_proba(test_df[feats])[:, 1]
    return roc_auc_score(test_df[TARGET], prob), prob

def bootstrap_ci(y_true, y_prob, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(np.array(y_true)[idx])) < 2:
            continue
        aucs.append(roc_auc_score(
            np.array(y_true)[idx], np.array(y_prob)[idx]
        ))
    return np.percentile(aucs, [2.5, 97.5])

print("\n=== Incremental Model Comparison ===")
print(f"{'Model':<38} {'AUC':>6}  {'95% CI'}")
print("-" * 60)

models = [
    ("M1: Control only",            CONTROL),
    ("M5_geo: Geo prior + ctrl",    AUTHOR_GEO + CONTROL),
    ("M5_eco: Eco prior + ctrl",    AUTHOR_ECO + CONTROL),
    ("M5_both: Both priors + ctrl", AUTHOR_BOTH + CONTROL),
]

y_test = test[TARGET].values
for label, feats in models:
    auc, prob = fit_auc(feats, train, test)
    if auc:
        lo, hi = bootstrap_ci(y_test, prob)
        print(f"  {label:<36} {auc:.4f}  [{lo:.4f}–{hi:.4f}]")

# ─── Step 5: Author-level correlation ────────────────────────────────────
print("\n=== Author-Level Cross-Domain Correlation ===")
eco_auth = eco_m.groupby("username")[TARGET].agg(
    eco_acc="mean", eco_n="count").reset_index()
geo_auth = geo_m.groupby("username")[TARGET].agg(
    geo_acc="mean", geo_n="count").reset_index()

shared_auth = eco_auth[eco_auth["eco_n"]>=3].merge(
    geo_auth[geo_auth["geo_n"]>=3], on="username"
)
print(f"Shared authors (>=3 in both): {len(shared_auth)}")

r_auth, p_auth = stats.pearsonr(
    shared_auth["eco_acc"], shared_auth["geo_acc"]
)
print(f"r(eco_author_acc, geo_author_acc) = {r_auth:.4f}, p={p_auth:.6f}")

shared_auth["eco_tercile"] = pd.qcut(
    shared_auth["eco_acc"], q=3,
    labels=["Low", "Medium", "High"]
)
print("\nGeo accuracy by eco accuracy tercile:")
print(shared_auth.groupby("eco_tercile", observed=True)["geo_acc"]
      .agg(["mean","count"]).round(3).to_string())

# ─── Summary ──────────────────────────────────────────────────────────────
print("\n========== CROSS-DOMAIN TRANSFER SUMMARY ==========")
print(f"Author-level:  r={r_auth:.4f}, p={p_auth:.6f}")
print(f"Comment-level: r(eco_prior)={r_eco:.4f}, p={p_eco:.4f}")
print()
print("Key question: Does M5_both > M5_geo?")
auc_geo, _ = fit_auc(AUTHOR_GEO + CONTROL, train, test)
auc_both, _ = fit_auc(AUTHOR_BOTH + CONTROL, train, test)
if auc_geo and auc_both:
    delta = auc_both - auc_geo
    print(f"  M5_geo AUC:  {auc_geo:.4f}")
    print(f"  M5_both AUC: {auc_both:.4f}")
    print(f"  Delta:       {delta:+.4f}")
    if delta > 0.005:
        print("  → Eco prior adds independent signal over geo prior")
        print("  → Within-category UNDERSTATES the author effect")
        print("  → Report as future work: use cross-domain author history")
    else:
        print("  → Eco prior adds negligible signal over geo prior")
        print("  → Within-category was sufficient")
print("====================================================")
