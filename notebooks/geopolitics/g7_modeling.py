"""
PHASE G7 — Modeling (Geopolitics)
Metaculus Case 2 Extension: Cross-Domain Replication
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
import scipy.stats as stats
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/geopolitics/features_geopolitics.csv")
df["resolved_at"] = pd.to_datetime(df["resolved_at"], format="ISO8601")
df["probability_extremity"] = df["probability_extremity"].fillna(0)
df["author_is_new"] = df["author_prior_accuracy_rate"].isna().astype(int)
df["author_prior_accuracy_rate"] = df["author_prior_accuracy_rate"].fillna(
    df["author_prior_accuracy_rate"].mean()
)
for col in ["hedge_rate", "epistemic_rate", "updating_rate", "causal_rate"]:
    df[col] = df[col].fillna(0)

TARGET = "comment_was_right"
CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")
train = df[df["resolved_at"] < CUTOFF].copy()
test = df[df["resolved_at"] >= CUTOFF].copy()

TETLOCK = ["hedge_rate", "epistemic_rate", "updating_rate", "causal_rate"]
STRUCTURAL = [
    "log_word_count", "sentence_count", "avg_sentence_length",
    "is_short_comment", "flesch_reading_ease", "avg_syllables_per_word",
]
SENTIMENT = ["polarity", "subjectivity", "polarity_abs"]
LINGUISTIC = TETLOCK + STRUCTURAL + SENTIMENT
CASE2 = ["has_explicit_probability", "probability_extremity"]
AUTHOR = ["author_prior_accuracy_rate", "author_is_new"]
CONTROL = ["comment_lifetime_pct"]
ALL = LINGUISTIC + CASE2 + AUTHOR + CONTROL

print(f"Train: {len(train)} comments, {train['post_id'].nunique()} questions")
print(f"Test:  {len(test)} comments, {test['post_id'].nunique()} questions")
print(f"Test positive rate: {test[TARGET].mean():.3f}")


# ============================================================
# Helpers
# ============================================================
def compute_auc_ci(y_true, y_prob, n_bootstrap=1000, seed=42):
    rng = np.random.RandomState(seed)
    auc = roc_auc_score(y_true, y_prob)
    yt = np.array(y_true)
    yp = np.array(y_prob)
    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(yt), len(yt), replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        aucs.append(roc_auc_score(yt[idx], yp[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auc, lo, hi


def delong_test(y_true, p1, p2):
    def midrank(x):
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1)
            i = j
        T2 = np.empty(N)
        T2[J] = T
        return T2

    y = np.array(y_true)
    p1a = np.array(p1)
    p2a = np.array(p2)
    idx = np.argsort(y)[::-1]
    m = int(y[idx].sum())
    preds = np.vstack([p1a[idx], p2a[idx]])
    n_neg = len(y) - m
    tx = np.array([midrank(preds[r, :m]) for r in range(2)])
    ty = np.array([midrank(preds[r, m:]) for r in range(2)])
    tz = np.array([midrank(preds[r, :]) for r in range(2)])
    aucs = (tz[:, :m].sum(1) - tx.sum(1)) / (m * n_neg)
    v01 = (tz[:, :m] - tx) / n_neg
    v10 = 1 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n_neg
    diff = aucs[0] - aucs[1]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = diff / se
    p = 2 * stats.norm.sf(abs(z))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


def cluster_bootstrap_ci(y_true, y_prob, post_ids, n_bootstrap=1000, seed=42):
    rng = np.random.RandomState(seed)
    test_df = pd.DataFrame({"y": y_true, "prob": y_prob, "post_id": post_ids})
    grouped = {q: g for q, g in test_df.groupby("post_id")}
    qs = list(grouped.keys())
    aucs = []
    for _ in range(n_bootstrap):
        sampled_qs = rng.choice(qs, len(qs), replace=True)
        sample = pd.concat([grouped[q] for q in sampled_qs])
        if len(sample["y"].unique()) < 2:
            continue
        aucs.append(roc_auc_score(sample["y"], sample["prob"]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return lo, hi


def fit_model(feats, tr, te):
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", C=1.0, max_iter=1000, random_state=42
        )),
    ])
    pipe.fit(tr[feats], tr[TARGET])
    return pipe.predict_proba(te[feats])[:, 1]


# ============================================================
# Run models
# ============================================================
print("\n=== Model AUCs ===")
probs = {}
results_rows = []
models = [
    ("M1", CONTROL, "M1: Control only"),
    ("M2", LINGUISTIC + CONTROL, "M2: Linguistic + control"),
    ("M3", LINGUISTIC + CASE2 + CONTROL, "M3: Linguistic + Case2 + control"),
    ("M4", ALL, "M4: Full model"),
    ("M5", AUTHOR + CONTROL, "M5: Author + control"),
]

y_test = test[TARGET].values
post_ids_test = test["post_id"].values

for key, feats, name in models:
    prob = fit_model(feats, train, test)
    probs[key] = prob
    auc, lo, hi = compute_auc_ci(y_test, prob)
    clu_lo, clu_hi = cluster_bootstrap_ci(y_test, prob, post_ids_test)
    results_rows.append({
        "model": name, "n_features": len(feats),
        "auc": round(auc, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
        "clu_lo": round(clu_lo, 4), "clu_hi": round(clu_hi, 4),
    })
    print(f"  {name:35s} AUC={auc:.4f} cluster[{clu_lo:.4f}-{clu_hi:.4f}]")


# ============================================================
# DeLong tests
# ============================================================
print("\n=== DeLong Tests ===")
delong_rows = []
comparisons = [
    ("M2 vs M1", "M2", "M1", "Linguistic adds over control?"),
    ("M4 vs M1", "M4", "M1", "Full model beats control?"),
    ("M4 vs M2", "M4", "M2", "Author adds over linguistic?"),
    ("M5 vs M1", "M5", "M1", "Author+control beats timing?"),
    ("M4 vs M5", "M4", "M5", "Full vs author+control?"),
]
for label, k1, k2, note in comparisons:
    a1, a2, z, p = delong_test(y_test, probs[k1], probs[k2])
    sig = "*" if p < 0.05 else "ns"
    print(f"  {label:15s}: dAUC={a1-a2:+.4f}, z={z:.3f}, p={p:.4f} [{sig}]")
    delong_rows.append({
        "comparison": label, "delta_auc": round(a1 - a2, 4),
        "z": round(z, 3), "p": round(p, 4), "sig": sig,
    })


# ============================================================
# M4 Coefficients
# ============================================================
pipe_m4 = Pipeline([
    ("sc", StandardScaler()),
    ("clf", LogisticRegression(
        class_weight="balanced", C=1.0, max_iter=1000, random_state=42
    )),
])
pipe_m4.fit(train[ALL], train[TARGET])
coefs = pd.DataFrame({
    "feature": ALL,
    "coef": pipe_m4.named_steps["clf"].coef_[0],
}).sort_values("coef", key=abs, ascending=False)
print("\nM4 Top coefficients:")
print(coefs.head(10).to_string(index=False))


# ============================================================
# Robustness check
# ============================================================
print("\n=== Robustness Check ===")
cutoffs = [
    ("2024-12-01", pd.Timestamp("2024-12-01", tz="UTC")),
    ("2025-01-01", pd.Timestamp("2025-01-01", tz="UTC")),
    ("2025-06-01", pd.Timestamp("2025-06-01", tz="UTC")),
    ("2025-12-16", pd.Timestamp("2025-12-16", tz="UTC")),
]

rob_rows = []
for label, cutoff in cutoffs:
    tr = df[df["resolved_at"] < cutoff]
    te = df[df["resolved_at"] >= cutoff]
    if len(te) < 50 or len(te[TARGET].unique()) < 2:
        print(f"  {label}: skipped (test n={len(te)})")
        continue
    aucs = {}
    for key, feats in [
        ("M1", CONTROL),
        ("M2", LINGUISTIC + CONTROL),
        ("M4", ALL),
        ("M5", AUTHOR + CONTROL),
    ]:
        aucs[key] = roc_auc_score(
            te[TARGET], fit_model(feats, tr, te)
        )
    rob_rows.append({"cutoff": label, **{f"auc_{k}": round(v, 4) for k, v in aucs.items()}})
    print(
        f"  {label}: M1={aucs['M1']:.4f} M2={aucs['M2']:.4f} "
        f"M4={aucs['M4']:.4f} M5={aucs['M5']:.4f}"
    )


# ============================================================
# Save
# ============================================================
pd.DataFrame(results_rows).to_csv(
    "data/geopolitics/model_results_geopolitics.csv", index=False
)
pd.DataFrame(delong_rows).to_csv(
    "data/geopolitics/delong_results_geopolitics.csv", index=False
)
pd.DataFrame(rob_rows).to_csv(
    "data/geopolitics/robustness_cutoffs_geopolitics.csv", index=False
)


# ============================================================
# Final Summary
# ============================================================
m5_gt_m1 = all(r["auc_M5"] > r["auc_M1"] for r in rob_rows)
m5_gt_m2 = all(r["auc_M5"] > r["auc_M2"] for r in rob_rows)

print("\n")
print("=" * 50)
print(" G7 RESULTS (GEOPOLITICS)")
print("=" * 50)
print(f"Train: {len(train)} comments ({train['post_id'].nunique()} questions)")
print(f"Test:  {len(test)} comments ({test['post_id'].nunique()} questions)")
print()
print("Model AUCs (cluster-robust CIs):")
for r in results_rows:
    print(f"  {r['model']:35s} {r['auc']:.4f} [{r['clu_lo']:.4f}-{r['clu_hi']:.4f}]")
print()
print("DeLong Tests:")
for d in delong_rows:
    print(f"  {d['comparison']:15s}: dAUC={d['delta_auc']:+.4f}, p={d['p']:.4f} [{d['sig']}]")
print()
print("Robustness (M5 AUC across cutoffs):")
for r in rob_rows:
    print(f"  {r['cutoff']}: {r['auc_M5']:.4f}")
print(f"  M5 > M1 at all cutoffs: {'YES' if m5_gt_m1 else 'NO'}")
print(f"  M5 > M2 at all cutoffs: {'YES' if m5_gt_m2 else 'NO'}")
print()
print("Saved: model_results_geopolitics.csv, delong_results_geopolitics.csv")
print("=" * 50)
