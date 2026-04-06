# Save as notebooks/geopolitics/a2_sensitivity.py
# Sensitivity analysis: exclude last-7-days comments from both domains
# Rerun M1, M2, M5 on the "clean" subset
# Compare AUCs and DeLong results to full-sample results

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

TARGET = "comment_was_right"
CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")

LINGUISTIC = ["hedge_rate","epistemic_rate","updating_rate","causal_rate",
              "log_word_count","sentence_count","avg_sentence_length",
              "is_short_comment","flesch_reading_ease","avg_syllables_per_word",
              "polarity","subjectivity","polarity_abs"]
CONTROL = ["comment_lifetime_pct"]
AUTHOR  = ["author_prior_accuracy_rate", "author_is_new"]
ALL     = LINGUISTIC + ["has_explicit_probability","probability_extremity"] + AUTHOR + CONTROL

def prep(df):
    df = df.copy()
    df["resolved_at"] = pd.to_datetime(df["resolved_at"], utc=True, errors="coerce")
    df["created_at"]  = pd.to_datetime(df["created_at"],  utc=True, errors="coerce")
    df["probability_extremity"] = df["probability_extremity"].fillna(0)
    df["author_is_new"] = df["author_prior_accuracy_rate"].isna().astype(int)
    df["author_prior_accuracy_rate"] = df["author_prior_accuracy_rate"].fillna(
        df["author_prior_accuracy_rate"].mean()
    )
    for col in LINGUISTIC:
        df[col] = df[col].fillna(0)
    df["days_before_resolution"] = (
        df["resolved_at"] - df["created_at"]
    ).dt.total_seconds() / 86400
    return df

def fit_auc(feats, train_df, test_df):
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

def delong_test(y_true, p1, p2):
    """Simple DeLong approximation."""
    from sklearn.metrics import roc_auc_score
    import scipy.stats as st
    auc1 = roc_auc_score(y_true, p1)
    auc2 = roc_auc_score(y_true, p2)
    # Bootstrap approximation
    rng = np.random.RandomState(42)
    n = len(y_true)
    diffs = []
    for _ in range(1000):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(np.array(y_true)[idx])) < 2:
            continue
        a1 = roc_auc_score(np.array(y_true)[idx], np.array(p1)[idx])
        a2 = roc_auc_score(np.array(y_true)[idx], np.array(p2)[idx])
        diffs.append(a1 - a2)
    se = np.std(diffs)
    z = (auc1 - auc2) / se if se > 0 else 0
    p = 2 * st.norm.sf(abs(z))
    return auc1, auc2, z, p

print("=" * 65)
print("A2 SENSITIVITY ANALYSIS — Excluding last-7-days comments")
print("=" * 65)

for domain_label, filepath in [
    ("Economy-Business", "data/features_binary_v2.csv"),
    ("Geopolitics",      "data/geopolitics/features_geopolitics.csv")
]:
    df = prep(pd.read_csv(filepath))
    modeled = df[df[TARGET].notna()].copy()

    # Full sample
    train_full = modeled[modeled["resolved_at"] < CUTOFF]
    test_full  = modeled[modeled["resolved_at"] >= CUTOFF]

    # Clean sample: exclude last-7-days comments from TEST only
    # (training set is untouched — we only change what we evaluate on)
    test_clean = test_full[test_full["days_before_resolution"] > 7].copy()

    print(f"\n{domain_label}:")
    print(f"  Full test set:   {len(test_full)} comments")
    print(f"  Clean test set:  {len(test_clean)} comments "
          f"(excluded {len(test_full)-len(test_clean)} last-7-day comments)")

    if len(test_clean[TARGET].unique()) < 2:
        print("  Insufficient class variation in clean test set — skipping")
        continue

    results = {}
    for label, test_df in [
        ("Full",  test_full),
        ("Clean", test_clean),
    ]:
        m1_auc, m1_prob = fit_auc(CONTROL, train_full, test_df)
        m2_auc, m2_prob = fit_auc(LINGUISTIC + CONTROL, train_full, test_df)
        m5_auc, m5_prob = fit_auc(AUTHOR + CONTROL, train_full, test_df)

        _, _, z_m2m1, p_m2m1 = delong_test(test_df[TARGET], m2_prob, m1_prob)
        _, _, z_m5m1, p_m5m1 = delong_test(test_df[TARGET], m5_prob, m1_prob)

        print(f"\n  [{label} sample]")
        print(f"    M1 (control):       {m1_auc:.4f}")
        print(f"    M2 (linguistic):    {m2_auc:.4f}  "
              f"vs M1: Δ={m2_auc-m1_auc:+.4f}, p={p_m2m1:.3f}")
        print(f"    M5 (author+ctrl):   {m5_auc:.4f}  "
              f"vs M1: Δ={m5_auc-m1_auc:+.4f}, p={p_m5m1:.3f}")
        print(f"    Baseline accuracy:  {test_df[TARGET].mean():.3f}")

print("\n" + "=" * 65)
print("INTERPRETATION")
print("=" * 65)
print("""
Key questions to answer from output:

1. Does M1 AUC drop substantially in clean sample?
   → If yes: comment_lifetime_pct was partly measuring
     post-hoc observation. The timing effect is partially confounded.
   → If no: timing effect is robust to last-7-days exclusion.

2. Does M5 vs M1 significance change in clean sample?
   → If M5 becomes MORE significant: author track record was
     being suppressed by the timing confound.
   → If M5 becomes LESS significant: author signal was partly
     riding on the same late-comment information.

3. Does M2 vs M1 null result hold in clean sample?
   → Must hold for linguistic null result to be robust.
""")
