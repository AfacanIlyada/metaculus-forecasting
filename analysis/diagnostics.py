# GEOPOLITICS DIAGNOSTIC CHECKS
## Five analytical checks before combined analysis
## Save as notebooks/geopolitics/g7b_diagnostics.py

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ─── Load data ─────────────────────────────────────────────────────────────

geo = pd.read_csv("data/geopolitics/features_geopolitics.csv")
eco = pd.read_csv("data/features_binary_v2.csv")

geo["resolved_at"] = pd.to_datetime(geo["resolved_at"], utc=True, errors="coerce")
eco["resolved_at"] = pd.to_datetime(eco["resolved_at"], utc=True, errors="coerce")
geo["created_at"]  = pd.to_datetime(geo["created_at"],  utc=True, errors="coerce")
eco["created_at"]  = pd.to_datetime(eco["created_at"],  utc=True, errors="coerce")

CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")
TARGET = "comment_was_right"

geo_train = geo[geo["resolved_at"] < CUTOFF].copy()
geo_test  = geo[geo["resolved_at"] >= CUTOFF].copy()
eco_train = eco[eco["resolved_at"] < CUTOFF].copy()

TETLOCK    = ["hedge_rate", "epistemic_rate", "updating_rate", "causal_rate"]
STRUCTURAL = ["log_word_count", "sentence_count", "avg_sentence_length",
              "is_short_comment", "flesch_reading_ease", "avg_syllables_per_word"]
SENTIMENT  = ["polarity", "subjectivity", "polarity_abs"]
LINGUISTIC = TETLOCK + STRUCTURAL + SENTIMENT
CASE2      = ["has_explicit_probability", "probability_extremity"]
AUTHOR     = ["author_prior_accuracy_rate", "author_is_new"]
CONTROL    = ["comment_lifetime_pct"]
ALL        = LINGUISTIC + CASE2 + AUTHOR + CONTROL

print("=" * 60)
print("CHECK 1 — ICC (Intra-Class Correlation) for Geopolitics")
print("=" * 60)

for label, df in [("Geopolitics", geo), ("Economy-Business", eco)]:
    modeled = df[df[TARGET].notna()].copy()
    q_means      = modeled.groupby("post_id")[TARGET].mean()
    between_var  = np.var(q_means)
    within_var   = modeled.groupby("post_id")[TARGET].apply(np.var).mean()
    icc          = between_var / (between_var + within_var)
    n_mean       = modeled.groupby("post_id").size().mean()
    deff         = 1 + (n_mean - 1) * icc
    effective_n  = len(modeled) / deff

    print(f"\n{label}:")
    print(f"  Total comments:      {len(modeled)}")
    print(f"  Questions:           {modeled['post_id'].nunique()}")
    print(f"  Mean comments/q:     {n_mean:.1f}")
    print(f"  ICC:                 {icc:.4f}")
    print(f"  Design effect:       {deff:.2f}")
    print(f"  Effective n:         {effective_n:.0f} (nominal: {len(modeled)})")
    level = "LOW" if icc < 0.05 else "MODERATE" if icc < 0.15 else "HIGH"
    print(f"  Clustering level:    {level}")

print("\n" + "=" * 60)
print("CHECK 2 — Author Comment Concentration")
print("=" * 60)

for label, df in [("Geopolitics", geo), ("Economy-Business", eco)]:
    modeled = df[df[TARGET].notna()].copy()

    # Per-author stats
    author_stats = modeled.groupby("username").agg(
        n_comments  = ("comment_id", "count"),
        n_questions = ("post_id", "nunique"),
        accuracy    = (TARGET, "mean")
    ).reset_index()

    # Concentration: comments per question (higher = more concentrated)
    author_stats["comments_per_q"] = (
        author_stats["n_comments"] / author_stats["n_questions"]
    )

    # Prolific authors (5+ comments)
    prolific = author_stats[author_stats["n_comments"] >= 5]

    print(f"\n{label}:")
    print(f"  Total unique authors:     {len(author_stats)}")
    print(f"  Authors with 5+ comments: {len(prolific)}")
    print(f"  Median comments/author:   {author_stats['n_comments'].median():.0f}")
    print(f"  Median questions/author:  {author_stats['n_questions'].median():.0f}")
    print(f"  Median comments/question (per author): "
          f"{author_stats['comments_per_q'].median():.2f}")
    print(f"  Authors commenting on 1 question only: "
          f"{(author_stats['n_questions'] == 1).sum()} "
          f"({(author_stats['n_questions'] == 1).mean()*100:.1f}%)")

    # Does concentration predict accuracy?
    r, p = stats.pearsonr(
        prolific["comments_per_q"],
        prolific["accuracy"]
    )
    print(f"  r(concentration, accuracy): {r:.4f}, p={p:.4f}")

print("\n" + "=" * 60)
print("CHECK 3 — Domain Interaction Test")
print("=" * 60)
print("Does author track record predict accuracy more in economy-business")
print("than geopolitics? (interaction: author_prior_accuracy_rate × domain)")

# Combine datasets
geo_combined = geo.copy()
geo_combined["category"] = 1  # geopolitics = 1
eco_combined = eco.copy()
eco_combined["category"] = 0  # economy = 0

# Align columns
common_cols = [c for c in ALL + [TARGET, "post_id", "resolved_at", "category"]
               if c in geo_combined.columns and c in eco_combined.columns]
combined = pd.concat([
    geo_combined[common_cols],
    eco_combined[common_cols]
], ignore_index=True)

combined["probability_extremity"] = combined["probability_extremity"].fillna(0)
combined["author_is_new"] = combined["author_prior_accuracy_rate"].isna().astype(int)
combined["author_prior_accuracy_rate"] = combined["author_prior_accuracy_rate"].fillna(
    combined["author_prior_accuracy_rate"].mean()
)

modeled_combined = combined[combined[TARGET].notna()].copy()

# Standardize
sc = StandardScaler()
feats_for_interaction = AUTHOR + CONTROL + ["category"]
X = sc.fit_transform(modeled_combined[feats_for_interaction])
y = modeled_combined[TARGET].values

# Add interaction term: author_prior_accuracy_rate × category
# After standardization, columns are: apr, author_is_new, comment_lifetime_pct, category
X_with_interaction = np.column_stack([
    X,
    X[:, 0] * X[:, 3]  # apr × category interaction
])

from sklearn.linear_model import LogisticRegressionCV
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42, C=1.0)
lr.fit(X_with_interaction, y)

feature_names = feats_for_interaction + ["apr_x_category"]
coefs = dict(zip(feature_names, lr.coef_[0]))
print(f"\nInteraction model coefficients:")
for name, coef in coefs.items():
    print(f"  {name}: {coef:+.4f}")
print(f"\nInterpretation:")
print(f"  apr_x_category coefficient: {coefs['apr_x_category']:+.4f}")
if coefs["apr_x_category"] < -0.05:
    print(f"  → Author track record is LESS predictive in geopolitics (negative interaction)")
elif coefs["apr_x_category"] > 0.05:
    print(f"  → Author track record is MORE predictive in geopolitics (positive interaction)")
else:
    print(f"  → No meaningful domain moderation of author track record")

print("\n" + "=" * 60)
print("CHECK 4 — Information Cascade Analysis")
print("=" * 60)
print("Are late geopolitics comments correct because the outcome")
print("was already observable? (information cascade vs skill)")

for label, df in [("Geopolitics", geo), ("Economy-Business", eco)]:
    modeled = df[df[TARGET].notna()].copy()

    # Split by comment_lifetime_pct quartiles
    modeled["timing_quartile"] = pd.qcut(
        modeled["comment_lifetime_pct"],
        q=4, labels=["Q1 (early)", "Q2", "Q3", "Q4 (late)"]
    )

    acc_by_quartile = modeled.groupby("timing_quartile", observed=True)[TARGET].agg(
        ["mean", "count"]
    )
    print(f"\n{label} — accuracy by timing quartile:")
    print(acc_by_quartile.round(3).to_string())

    # How much does accuracy improve from Q1 to Q4?
    q1_acc = acc_by_quartile.loc["Q1 (early)", "mean"]
    q4_acc = acc_by_quartile.loc["Q4 (late)", "mean"]
    print(f"  Q1→Q4 improvement: {q4_acc - q1_acc:+.3f}")

    # Is the improvement stronger in geopolitics? (main question)

print("\n" + "=" * 60)
print("CHECK 5 — VIF Analysis (Why M2 < M1 in Geopolitics)")
print("=" * 60)
print("High VIF = multicollinearity causing linguistic features to hurt")

from numpy.linalg import matrix_rank

def compute_vif(X_df):
    """Compute VIF for each feature."""
    vif_data = []
    X_arr = X_df.values
    for i in range(X_arr.shape[1]):
        y_i = X_arr[:, i]
        X_others = np.delete(X_arr, i, axis=1)
        # R² of regressing feature i on all others
        from sklearn.linear_model import LinearRegression
        lr_vif = LinearRegression()
        lr_vif.fit(X_others, y_i)
        r2 = lr_vif.score(X_others, y_i)
        vif = 1 / (1 - r2) if r2 < 1 else np.inf
        vif_data.append({"feature": X_df.columns[i], "VIF": round(vif, 2)})
    return pd.DataFrame(vif_data).sort_values("VIF", ascending=False)

# Compute VIF on geopolitics training set linguistic features
geo_train_clean = geo_train[geo_train[TARGET].notna()].copy()
geo_train_clean["probability_extremity"] = geo_train_clean["probability_extremity"].fillna(0)
geo_train_clean["author_is_new"] = geo_train_clean["author_prior_accuracy_rate"].isna().astype(int)
geo_train_clean["author_prior_accuracy_rate"] = geo_train_clean["author_prior_accuracy_rate"].fillna(
    geo_train_clean["author_prior_accuracy_rate"].mean()
)

for col in LINGUISTIC + CONTROL:
    geo_train_clean[col] = geo_train_clean[col].fillna(0)

sc_vif = StandardScaler()
X_linguistic = pd.DataFrame(
    sc_vif.fit_transform(geo_train_clean[LINGUISTIC + CONTROL]),
    columns=LINGUISTIC + CONTROL
)

vif_df = compute_vif(X_linguistic)
print("\nGeopolitics VIF (linguistic + control features):")
print(vif_df.to_string(index=False))
high_vif = vif_df[vif_df["VIF"] > 5]
print(f"\nFeatures with VIF > 5 (problematic): {len(high_vif)}")
if len(high_vif) > 0:
    print(high_vif.to_string(index=False))
    print("→ Multicollinearity is contributing to M2 < M1")
else:
    print("→ VIF is acceptable — M2 < M1 is a genuine anti-predictive signal")

# Compare to economy-business VIF
eco_train_clean = eco_train[eco_train[TARGET].notna()].copy()
eco_train_clean["probability_extremity"] = eco_train_clean["probability_extremity"].fillna(0)
eco_train_clean["author_is_new"] = eco_train_clean["author_prior_accuracy_rate"].isna().astype(int)
eco_train_clean["author_prior_accuracy_rate"] = eco_train_clean["author_prior_accuracy_rate"].fillna(
    eco_train_clean["author_prior_accuracy_rate"].mean()
)

for col in LINGUISTIC + CONTROL:
    eco_train_clean[col] = eco_train_clean[col].fillna(0)

X_eco_linguistic = pd.DataFrame(
    sc_vif.fit_transform(eco_train_clean[LINGUISTIC + CONTROL]),
    columns=LINGUISTIC + CONTROL
)
vif_eco = compute_vif(X_eco_linguistic)
print(f"\nEconomy-Business VIF (for comparison):")
print(vif_eco[["feature", "VIF"]].to_string(index=False))


print("\n" + "=" * 60)
print("DIAGNOSTIC SUMMARY")
print("=" * 60)
print("""
After running all checks, answer these questions:

1. ICC geopolitics >> 0.23 (economy)?
   → If yes: DeLong p-values for geopolitics are unreliable
   → Cluster-robust CIs are the only valid uncertainty measure

2. Author concentration: do geo authors focus on 1 question?
   → If yes: author_prior_accuracy_rate is measuring topic
     specialization, not general forecasting skill

3. Interaction coefficient apr_x_category:
   → Negative = author skill matters less in geopolitics (confirm)
   → Near zero = same effect in both domains (replication)

4. Q1→Q4 accuracy improvement stronger in geopolitics?
   → If yes: information cascade explains timing dominance
   → Supports the interpretation that late geo comments
     have near-certain information about outcomes

5. VIF > 5 for linguistic features in geopolitics?
   → If yes: M2 < M1 is a multicollinearity artifact
   → If no: linguistic features genuinely anti-predict in geo
""")
