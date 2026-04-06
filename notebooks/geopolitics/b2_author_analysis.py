"""
B2 — Prolific Author Analysis (Geopolitics)
Replicate economy-business Phase 8 author-level linguistic analysis.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/geopolitics/features_geopolitics.csv")
df["resolved_at"] = pd.to_datetime(df["resolved_at"], format="ISO8601")

for col in ["hedge_rate", "epistemic_rate", "updating_rate", "causal_rate"]:
    df[col] = df[col].fillna(0)

CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")
train = df[(df["resolved_at"] < CUTOFF) & (df["comment_was_right"].notna())].copy()

TARGET = "comment_was_right"
LINGUISTIC_FEATURES = [
    "hedge_rate", "epistemic_rate", "updating_rate", "causal_rate",
    "log_word_count", "sentence_count", "avg_sentence_length",
    "flesch_reading_ease", "avg_syllables_per_word",
    "polarity", "subjectivity", "polarity_abs",
    "has_explicit_probability",
]

# Step 3-4: Build author profiles
author_features = train.groupby("username")[LINGUISTIC_FEATURES].mean()
author_accuracy = train.groupby("username")[TARGET].agg(["mean", "count"])
author_accuracy.columns = ["accuracy_rate", "n_comments"]
author_profiles = author_features.join(author_accuracy)

# Step 5: Filter >= 5 comments
author_profiles = author_profiles[author_profiles["n_comments"] >= 5].copy()
print(f"Authors with >= 5 modeled comments: {len(author_profiles)}")
print(f"Accuracy rate: mean={author_profiles['accuracy_rate'].mean():.3f}, "
      f"std={author_profiles['accuracy_rate'].std():.3f}")

# Step 6: Tercile groups
terciles = author_profiles["accuracy_rate"].quantile([0.33, 0.67])
low_t = terciles[0.33]
high_t = terciles[0.67]

author_profiles["accuracy_group"] = pd.cut(
    author_profiles["accuracy_rate"],
    bins=[-np.inf, low_t, high_t, np.inf],
    labels=["low", "medium", "high"],
)

high_authors = author_profiles[author_profiles["accuracy_group"] == "high"]
low_authors = author_profiles[author_profiles["accuracy_group"] == "low"]

print(f"\nAccuracy groups: low (<{low_t:.3f}): {len(low_authors)}, "
      f"medium: {len(author_profiles[author_profiles['accuracy_group']=='medium'])}, "
      f"high (>{high_t:.3f}): {len(high_authors)}")

# Step 7: Mann-Whitney U with Bonferroni
print("\n=== Mann-Whitney U: High vs Low (Bonferroni corrected) ===")
mw_results = []
for feat in LINGUISTIC_FEATURES:
    high_vals = high_authors[feat].dropna()
    low_vals = low_authors[feat].dropna()
    stat, p = stats.mannwhitneyu(high_vals, low_vals, alternative="two-sided")
    n1, n2 = len(high_vals), len(low_vals)
    r_rb = 1 - (2 * stat) / (n1 * n2)
    mw_results.append({
        "feature": feat, "high_mean": high_vals.mean(),
        "low_mean": low_vals.mean(),
        "difference": high_vals.mean() - low_vals.mean(),
        "effect_size": r_rb, "p_raw": p,
    })

mw_df = pd.DataFrame(mw_results)
mw_df["p_bonferroni"] = (mw_df["p_raw"] * len(mw_df)).clip(upper=1.0)
mw_df["significant"] = mw_df["p_bonferroni"] < 0.05
mw_df = mw_df.sort_values("p_raw")

print(mw_df[["feature", "high_mean", "low_mean", "difference",
             "effect_size", "p_raw", "p_bonferroni", "significant"]].round(4).to_string())

sig_features = mw_df[mw_df["significant"]]
print(f"\nSignificant after Bonferroni: {len(sig_features)}")
if len(sig_features) > 0:
    for _, row in sig_features.iterrows():
        direction = "higher" if row["difference"] > 0 else "lower"
        print(f"  {row['feature']}: high authors {direction} "
              f"(Δ={row['difference']:+.4f}, r_rb={row['effect_size']:.3f})")
else:
    print("  None — author-level linguistic null result (same as economy-business)")

# Step 8: Pearson correlations (all authors >= 5 comments)
print("\n=== Pearson r: accuracy_rate vs aggregate features (n>=5) ===")
corr_results = []
for feat in LINGUISTIC_FEATURES:
    r, p = stats.pearsonr(author_profiles["accuracy_rate"], author_profiles[feat])
    corr_results.append({"feature": feat, "r": r, "p": p})
corr_df = pd.DataFrame(corr_results).sort_values("r", ascending=False)
print(corr_df.round(4).to_string(index=False))

# Step 9: Prolific authors (>= 10 comments)
prolific = author_profiles[author_profiles["n_comments"] >= 10].copy()
print(f"\n=== Prolific Authors (>=10 comments): {len(prolific)} ===")

prolific_results = []
for feat in LINGUISTIC_FEATURES:
    r, p = stats.pearsonr(prolific["accuracy_rate"], prolific[feat])
    prolific_results.append({"feature": feat, "r": r, "p": p})
    if p < 0.05:
        print(f"  {feat}: r={r:.4f}, p={p:.4f} *")

prolific_df = pd.DataFrame(prolific_results)
any_sig = (prolific_df["p"] < 0.05).sum()
if any_sig == 0:
    print("  No significant features among prolific authors")

# Step 10: Cross-domain comparison
print("\n=== Cross-Domain Comparison: Prolific Author Correlations ===")
eco_prolific = {
    "log_word_count": (-0.2925, 0.0392),
    "avg_sentence_length": (-0.3281, 0.0200),
    "subjectivity": (-0.3030, 0.0324),
    "hedge_rate": (0.0695, 0.4684),
    "epistemic_rate": (-0.0489, 0.6103),
    "updating_rate": (-0.0096, 0.9203),
    "causal_rate": (-0.1369, 0.1518),
    "sentence_count": (0.0352, 0.7135),
    "flesch_reading_ease": (0.0084, 0.9305),
    "avg_syllables_per_word": (-0.0626, 0.5141),
    "polarity": (-0.0738, 0.4412),
    "polarity_abs": (-0.0513, 0.5926),
    "has_explicit_probability": (0.0395, 0.6807),
}

print(f"\n{'Feature':<28} {'Eco r':>8} {'Eco p':>8} {'Geo r':>8} {'Geo p':>8} {'Replicates?':>12}")
print("-" * 78)

key_features = ["log_word_count", "avg_sentence_length", "subjectivity",
                "hedge_rate", "causal_rate", "polarity",
                "flesch_reading_ease", "has_explicit_probability"]

for feat in key_features:
    eco_r, eco_p = eco_prolific.get(feat, (np.nan, np.nan))
    geo_row = prolific_df[prolific_df["feature"] == feat]
    if len(geo_row) > 0:
        geo_r = geo_row.iloc[0]["r"]
        geo_p = geo_row.iloc[0]["p"]
    else:
        geo_r, geo_p = np.nan, np.nan

    # Replication: same sign AND both p<0.10 (or both ns)
    same_sign = (eco_r * geo_r > 0) if not (np.isnan(eco_r) or np.isnan(geo_r)) else False
    both_sig = eco_p < 0.05 and geo_p < 0.05
    rep = "YES" if both_sig and same_sign else "same dir" if same_sign else "NO"

    print(f"  {feat:<28} {eco_r:>8.4f} {eco_p:>8.4f} {geo_r:>8.4f} {geo_p:>8.4f} {rep:>12}")

# Summary
print("\n" + "=" * 55)
print(" B2 AUTHOR ANALYSIS SUMMARY")
print("=" * 55)
print(f"Geopolitics authors analyzed (>=5): {len(author_profiles)}")
print(f"Prolific authors (>=10):            {len(prolific)}")
print(f"Bonferroni significant features:    {len(sig_features)}")
print(f"\nEconomy-business found (prolific, p<0.05):")
print(f"  log_word_count: r=-0.293 (shorter = more accurate)")
print(f"  avg_sentence_length: r=-0.328 (more concise)")
print(f"  subjectivity: r=-0.303 (less subjective)")

# Check if same pattern in geopolitics
geo_lwc = prolific_df[prolific_df["feature"] == "log_word_count"]
geo_asl = prolific_df[prolific_df["feature"] == "avg_sentence_length"]
geo_sub = prolific_df[prolific_df["feature"] == "subjectivity"]

print(f"\nGeopolitics prolific authors:")
for feat, label in [("log_word_count", "shorter"), ("avg_sentence_length", "concise"), ("subjectivity", "less subjective")]:
    row = prolific_df[prolific_df["feature"] == feat].iloc[0]
    sig = "*" if row["p"] < 0.05 else "ns"
    print(f"  {feat}: r={row['r']:.4f}, p={row['p']:.4f} [{sig}]")

brevity_replicates = all(
    prolific_df[prolific_df["feature"] == f].iloc[0]["r"] < 0
    for f in ["log_word_count", "avg_sentence_length", "subjectivity"]
)
print(f"\nBrevity pattern replicates (same negative direction): {'YES' if brevity_replicates else 'NO'}")
print("=" * 55)
