"""
PHASE G6 — Feature Engineering (Geopolitics)
Metaculus Case 2 Extension: Cross-Domain Replication

Identical feature set to economy-business Phase 6.
"""

import pandas as pd
import numpy as np
import re
import textstat
from textblob import TextBlob

# Load data
df = pd.read_csv("data/geopolitics/comments_geopolitics_stance.csv")
q_df = pd.read_csv("data/geopolitics/questions_geopolitics.csv")

# Fix dtypes
df["is_bot"] = df["is_bot"].map(
    {"True": True, "False": False, True: True, False: False}
)
df["created_at"] = pd.to_datetime(df["created_at"])
q_df["resolved_at"] = pd.to_datetime(q_df["resolved_at"], format="ISO8601")
q_df["created_at_q"] = pd.to_datetime(q_df["created_at"], format="ISO8601")

# Date distribution
print("=" * 50)
print("DATE DISTRIBUTION")
print("=" * 50)
res_years = q_df.groupby(q_df["resolved_at"].dt.year)["post_id"].count()
print("Questions per resolution year:")
for year, count in res_years.items():
    print(f"  {int(year)}: {count}")

total_q = len(q_df)
cumsum = 0
print("\nCumulative for cutoff selection:")
for year, count in res_years.items():
    cumsum += count
    pct = cumsum / total_q * 100
    print(f"  Through {int(year)}: {cumsum} ({pct:.1f}%)")

# Suggest 80/20 cutoff
cumsum = 0
for year, count in res_years.items():
    cumsum += count
    if cumsum / total_q >= 0.75:
        cutoff_year = int(year)
        break
print(f"\nSuggested cutoff: 2025-01-01 (based on distribution)")

# Working set: human, non-empty, directional, HIGH/MEDIUM confidence
modeled = df[
    (df["is_bot"] == False)
    & (df["text"].notna())
    & (df["text"].str.strip() != "")
    & (df["comment_was_right"].notna())
].copy().reset_index(drop=True)

print(f"\nModeling set: {len(modeled)} comments")


# ============================================================
# Text Cleaning — Strip markdown, URLs, formatting
# ============================================================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http[s]?://\S+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\*{1,3}([^\*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)
    text = re.sub(r"\$[^\$]+\$", "", text)
    text = re.sub(r"&#?\w+;", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("\nCleaning text (stripping markdown, URLs, formatting)...")
modeled["clean_text"] = modeled["text"].apply(clean_text)


# ============================================================
# Feature Group 1 — Structural
# ============================================================
print("Computing structural features...")
modeled["word_count"] = modeled["clean_text"].str.split().str.len()
modeled["log_word_count"] = np.log1p(modeled["word_count"])
modeled["sentence_count"] = modeled["clean_text"].apply(
    lambda x: max(1, len(re.split(r"[.!?]+", str(x).strip())))
)
modeled["avg_sentence_length"] = modeled["word_count"] / modeled["sentence_count"]
modeled["is_short_comment"] = (modeled["word_count"] < 20).astype(int)


# ============================================================
# Feature Group 2 — Readability
# ============================================================
print("Computing readability features...")
modeled["flesch_reading_ease"] = modeled["clean_text"].apply(
    lambda x: textstat.flesch_reading_ease(str(x))
)
modeled["avg_syllables_per_word"] = modeled["clean_text"].apply(
    lambda x: textstat.syllable_count(str(x)) / max(1, len(str(x).split()))
)


# ============================================================
# Feature Group 3 — Tetlock Linguistic Features
# ============================================================
print("Computing Tetlock linguistic features...")

HEDGE_PATTERN = re.compile(
    r"\b(might|may|could|possibly|probably|perhaps|likely|unlikely|uncertain|"
    r"not sure|i think|i believe|seems|appears|suggests|tend to|roughly|"
    r"approximately|around|estimate|guess|unclear|doubt|questionable)\b",
    re.IGNORECASE,
)
EPISTEMIC_PATTERN = re.compile(
    r"\b(probability|chance|odds|percent|%|likelihood|risk|forecast|"
    r"predict|expectation|confidence|calibrat|base rate|prior|posterior|"
    r"evidence|signal|update|bayes|conditional)\b",
    re.IGNORECASE,
)
UPDATING_PATTERN = re.compile(
    r"\b(however|but|although|despite|even though|on the other hand|"
    r"that said|nevertheless|whereas|conversely|changed my|update|"
    r"revised|reconsider|no longer|used to think|now think|actually)\b",
    re.IGNORECASE,
)
CAUSAL_PATTERN = re.compile(
    r"\b(because|therefore|thus|hence|consequently|as a result|due to|"
    r"leads to|caused by|since|given that|if.*then|implies|suggest that)\b",
    re.IGNORECASE,
)


def count_pattern(text, pattern):
    return len(pattern.findall(str(text)))


modeled["hedge_count"] = modeled["clean_text"].apply(
    lambda x: count_pattern(x, HEDGE_PATTERN)
)
modeled["epistemic_count"] = modeled["clean_text"].apply(
    lambda x: count_pattern(x, EPISTEMIC_PATTERN)
)
modeled["updating_count"] = modeled["clean_text"].apply(
    lambda x: count_pattern(x, UPDATING_PATTERN)
)
modeled["causal_count"] = modeled["clean_text"].apply(
    lambda x: count_pattern(x, CAUSAL_PATTERN)
)

modeled["hedge_rate"] = modeled["hedge_count"] / modeled["word_count"]
modeled["epistemic_rate"] = modeled["epistemic_count"] / modeled["word_count"]
modeled["updating_rate"] = modeled["updating_count"] / modeled["word_count"]
modeled["causal_rate"] = modeled["causal_count"] / modeled["word_count"]


# ============================================================
# Feature Group 4 — Sentiment
# ============================================================
print("Computing sentiment features...")


def get_polarity(text):
    return TextBlob(str(text)).sentiment.polarity


def get_subjectivity(text):
    return TextBlob(str(text)).sentiment.subjectivity


modeled["polarity"] = modeled["clean_text"].apply(get_polarity)
modeled["subjectivity"] = modeled["clean_text"].apply(get_subjectivity)
modeled["polarity_abs"] = modeled["polarity"].abs()


# ============================================================
# Feature Group 5 — Case 2 Features
# ============================================================
print("Computing Case 2 features...")


def extract_probability(text):
    matches = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*%", str(text))
    if not matches:
        return np.nan
    vals = [float(m) / 100 for m in matches if 0 <= float(m) <= 100]
    return np.mean(vals) if vals else np.nan


modeled["explicit_probability_value"] = modeled["clean_text"].apply(
    extract_probability
)
modeled["has_explicit_probability"] = modeled[
    "explicit_probability_value"
].notna().astype(int)
modeled["probability_extremity"] = modeled["explicit_probability_value"].apply(
    lambda x: abs(x - 0.50) if pd.notna(x) else np.nan
)

# comment_lifetime_pct
resolve_map = dict(zip(q_df["post_id"], q_df["resolved_at"]))
created_q_map = dict(zip(q_df["post_id"], q_df["created_at_q"]))

modeled["resolved_at"] = modeled["post_id"].map(resolve_map)
modeled["created_at_q"] = modeled["post_id"].map(created_q_map)

modeled["question_lifetime_days"] = (
    modeled["resolved_at"] - modeled["created_at_q"]
).dt.total_seconds() / 86400

modeled["comment_age_days"] = (
    modeled["created_at"] - modeled["created_at_q"]
).dt.total_seconds() / 86400

modeled["comment_lifetime_pct"] = (
    modeled["comment_age_days"]
    / modeled["question_lifetime_days"].replace(0, np.nan)
).clip(0, 1)


# ============================================================
# Feature Group 6 — Author Prior Accuracy (strictly temporal)
# ============================================================
print("Computing author prior accuracy (temporal)...")

modeled = modeled.sort_values("created_at").reset_index(drop=True)

modeled["author_prior_correct"] = modeled.groupby("username")[
    "comment_was_right"
].transform(lambda x: x.shift(1).expanding().mean())

modeled["author_prior_count"] = modeled.groupby("username")[
    "comment_was_right"
].transform(lambda x: x.shift(1).expanding().count())

modeled["author_prior_accuracy_rate"] = np.where(
    modeled["author_prior_count"] >= 3,
    modeled["author_prior_correct"],
    np.nan,
)

print(
    f"author_prior_accuracy_rate non-null: "
    f"{modeled['author_prior_accuracy_rate'].notna().sum()}"
)
print(
    f"author_prior_accuracy_rate null (new authors): "
    f"{modeled['author_prior_accuracy_rate'].isna().sum()}"
)


# ============================================================
# Feature Summary & Validation
# ============================================================
FEATURE_COLS = [
    # Structural
    "log_word_count",
    "sentence_count",
    "avg_sentence_length",
    "is_short_comment",
    # Readability
    "flesch_reading_ease",
    "avg_syllables_per_word",
    # Tetlock
    "hedge_rate",
    "epistemic_rate",
    "updating_rate",
    "causal_rate",
    # Sentiment
    "polarity",
    "subjectivity",
    "polarity_abs",
    # Case 2
    "has_explicit_probability",
    "probability_extremity",
    "comment_lifetime_pct",
    # Author
    "author_prior_accuracy_rate",
]

print("\nNull counts per feature:")
print(modeled[FEATURE_COLS].isnull().sum().to_string())

print("\nCorrelation with comment_was_right:")
corrs = (
    modeled[FEATURE_COLS + ["comment_was_right"]]
    .corr()["comment_was_right"]
    .drop("comment_was_right")
)
corrs_sorted = corrs.sort_values(ascending=False)
print(corrs_sorted.round(4).to_string())


# ============================================================
# Save
# ============================================================
output_cols = [
    "comment_id",
    "post_id",
    "username",
    "created_at",
    "resolved_at",
    "resolution",
    "stance",
    "confidence",
    "comment_was_right",
    "vote_score",
    "changed_my_mind",
    "included_forecast",
    "word_count",
    "text",
] + FEATURE_COLS

modeled[output_cols].to_csv("data/geopolitics/features_geopolitics.csv", index=False)
print(
    f"\nSaved: data/geopolitics/features_geopolitics.csv "
    f"({len(modeled)} rows, {len(output_cols)} columns)"
)


# ============================================================
# Summary
# ============================================================
null_author = modeled["author_prior_accuracy_rate"].isna().sum()
null_prob = modeled["probability_extremity"].isna().sum()
null_lifetime = modeled["comment_lifetime_pct"].isna().sum()
n = len(modeled)
author_nonnull = modeled["author_prior_accuracy_rate"].dropna()

top5 = corrs_sorted.head(5)

print("\n")
print("=" * 40)
print(" PHASE G6 RESULTS")
print("=" * 40)
print(f"Total rows:                {n}")
print(f"Features computed:         {len(FEATURE_COLS)}")
print()
print(f"Null counts (top concerns):")
print(
    f"  author_prior_accuracy_rate: {null_author} nulls ({null_author/n*100:.1f}%)"
)
print(f"  probability_extremity:      {null_prob} nulls ({null_prob/n*100:.1f}%)")
print(
    f"  comment_lifetime_pct:       {null_lifetime} nulls ({null_lifetime/n*100:.1f}%)"
)
print()
print(f"Top 5 features correlated with comment_was_right:")
for i, (feat, r) in enumerate(top5.items(), 1):
    print(f"  {i}. {feat}: {r:.4f}")
print()
print(f"author_prior_accuracy_rate:")
print(f"  Non-null rows:   {len(author_nonnull)}")
print(f"  Mean:            {author_nonnull.mean():.3f}")
print(f"  Std:             {author_nonnull.std():.3f}")
print()
print(f"Saved to: data/geopolitics/features_geopolitics.csv")
print("=" * 40)
