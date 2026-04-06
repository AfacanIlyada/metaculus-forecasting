"""
PHASE 4 — Stance Detection via Claude API
Metaculus Case 2: Epistemic Accuracy Prediction

For each human, non-empty comment, classify the comment's implied forecast
direction using Claude API. Construct the comment_was_right target variable.
Saves to data/comments_binary_stance.csv.
"""

import pandas as pd
import json
import os
import time
import requests as req
from dotenv import load_dotenv

load_dotenv()
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

INPUT_FILE = "data/comments_binary_raw.csv"
OUTPUT_FILE = "data/comments_binary_stance.csv"
CACHE_FILE = "data/stance_cache.json"

# Load data
df = pd.read_csv(INPUT_FILE)

# Fix 2: Normalize is_bot column (string "True"/"False" from CSV)
df["is_bot"] = df["is_bot"].map(
    {"True": True, "False": False, True: True, False: False}
)

# Load question titles for prompt context
q_df = pd.read_csv("data/questions_binary.csv")[["post_id", "title"]]
title_map = dict(zip(q_df["post_id"], q_df["title"]))

# Load cache
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    # Fix 3: Filter out errors so they get retried
    cache = {k: v for k, v in cache.items() if v.get("stance") != "ERROR"}
    print(f"Cache loaded: {len(cache)} already classified")
else:
    cache = {}

# Filter to eligible comments
eligible = df[
    (df["is_bot"] == False)
    & (df["text"].notna())
    & (df["text"].str.strip() != "")
].copy()

remaining = eligible[~eligible["comment_id"].astype(str).isin(cache)]
print(f"Eligible: {len(eligible)} | Remaining: {len(remaining)}")

SYSTEM_PROMPT = (
    "You are classifying forecasting comments. Given a question and a comment, "
    "determine whether the commenter implies the question will resolve YES or NO. "
    "Respond ONLY with valid JSON, no other text."
)


def classify_comment(comment_id, question_title, comment_text):
    user_msg = (
        f"Question: {question_title}\n\n"
        f"Comment: {comment_text}\n\n"
        "Classify the commenter's implied forecast direction.\n"
        'JSON format: {"stance": "YES|NO|NEUTRAL|UNCLEAR", '
        '"confidence": "HIGH|MEDIUM|LOW", "reasoning": "one sentence"}'
    )
    payload = {
        "model": "claude-haiku-4-5-20251001",  # Fix 1: Use Haiku
        "max_tokens": 150,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_msg}],
    }

    # Fix 4: Retry loop for 429/529 errors
    for attempt in range(3):
        try:
            r = req.post(ANTHROPIC_URL, headers=HEADERS, json=payload, timeout=30)
            if r.status_code in (429, 529):
                print(f"  Rate limited ({r.status_code}), attempt {attempt+1}/3, sleeping 10s...")
                time.sleep(10)
                continue
            r.raise_for_status()
            raw = r.json()["content"][0]["text"].strip()
            # Strip markdown fences if present
            raw = raw.replace("```json", "").replace("```", "").strip()
            result = json.loads(raw)
            # Validate fields
            stance = result.get("stance", "UNCLEAR").upper()
            confidence = result.get("confidence", "LOW").upper()
            reasoning = result.get("reasoning", "")
            if stance not in ("YES", "NO", "NEUTRAL", "UNCLEAR"):
                stance = "UNCLEAR"
            if confidence not in ("HIGH", "MEDIUM", "LOW"):
                confidence = "LOW"
            return {"stance": stance, "confidence": confidence, "reasoning": reasoning}
        except Exception as e:
            if attempt < 2 and "429" in str(e) or "529" in str(e):
                print(f"  Retry {attempt+1}/3 on comment {comment_id}: {e}")
                time.sleep(10)
                continue
            print(f"  ERROR on comment {comment_id}: {e}")
            return {"stance": "ERROR", "confidence": "LOW", "reasoning": str(e)}

    return {"stance": "ERROR", "confidence": "LOW", "reasoning": "max retries exceeded"}


# Process in batches of 50
rows = remaining.to_dict("records")
total = len(rows)

for i, row in enumerate(rows):
    cid = str(row["comment_id"])
    if cid in cache:
        continue

    title = title_map.get(row["post_id"], "Unknown question")
    text = str(row["text"])[:2000]  # truncate very long comments

    result = classify_comment(cid, title, text)
    cache[cid] = result

    if (i + 1) % 50 == 0 or i == total - 1:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f)
        print(f"[{i+1}/{total}] Batch saved — last: {cid} -> {result['stance']}")
    else:
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{total}] {cid} -> {result['stance']} ({result['confidence']})")

    time.sleep(0.2)  # rate limit buffer

print("\nClassification done. Building output...")


# Merge stance results back onto full dataframe
def get_stance_field(comment_id, field):
    return cache.get(str(comment_id), {}).get(field)


df["stance"] = df["comment_id"].apply(lambda x: get_stance_field(x, "stance"))
df["confidence"] = df["comment_id"].apply(lambda x: get_stance_field(x, "confidence"))
df["reasoning"] = df["comment_id"].apply(lambda x: get_stance_field(x, "reasoning"))


# Construct target variable
def make_target(row):
    stance = row.get("stance")
    res = str(row.get("resolution", "")).lower()
    if stance not in ("YES", "NO"):
        return None
    if row.get("confidence") not in ("HIGH", "MEDIUM"):
        return None
    if stance == "YES" and res == "yes":
        return 1
    if stance == "NO" and res == "no":
        return 1
    if stance == "YES" and res == "no":
        return 0
    if stance == "NO" and res == "yes":
        return 0
    return None


df["comment_was_right"] = df.apply(make_target, axis=1)

df.to_csv(OUTPUT_FILE, index=False)
print(f"Saved: {OUTPUT_FILE}")

# Validation
total_comments = len(df)
eligible_count = len(eligible)
classified = df["stance"].notna().sum()
yes_n = (df["stance"] == "YES").sum()
no_n = (df["stance"] == "NO").sum()
neutral_n = (df["stance"] == "NEUTRAL").sum()
unclear_n = (df["stance"] == "UNCLEAR").sum()
error_n = (df["stance"] == "ERROR").sum()
high_n = (df["confidence"] == "HIGH").sum()
medium_n = (df["confidence"] == "MEDIUM").sum()
low_n = (df["confidence"] == "LOW").sum()
correct = (df["comment_was_right"] == 1).sum()
incorrect = (df["comment_was_right"] == 0).sum()
excluded = classified - correct - incorrect

yes_pct = yes_n / classified * 100 if classified else 0
no_pct = no_n / classified * 100 if classified else 0
neutral_pct = neutral_n / classified * 100 if classified else 0
unclear_pct = unclear_n / classified * 100 if classified else 0
correct_pct = correct / (correct + incorrect) * 100 if (correct + incorrect) else 0
incorrect_pct = incorrect / (correct + incorrect) * 100 if (correct + incorrect) else 0

print("\n")
print("=" * 40)
print(" PHASE 4 RESULTS")
print("=" * 40)
print(f"Total comments in file:    {total_comments}")
print(f"Eligible (human+non-empty):{eligible_count}")
print(f"Classified:                {classified}")
print(f"  -> YES:                  {yes_n} ({yes_pct:.1f}%)")
print(f"  -> NO:                   {no_n} ({no_pct:.1f}%)")
print(f"  -> NEUTRAL:              {neutral_n} ({neutral_pct:.1f}%)")
print(f"  -> UNCLEAR:              {unclear_n} ({unclear_pct:.1f}%)")
print(f"  -> ERROR:                {error_n}")
print(f"Confidence breakdown:")
print(f"  -> HIGH:                 {high_n}")
print(f"  -> MEDIUM:               {medium_n}")
print(f"  -> LOW:                  {low_n}")
print(f"Target variable (comment_was_right):")
print(f"  -> 1 (correct):          {correct} ({correct_pct:.1f}%)")
print(f"  -> 0 (incorrect):        {incorrect} ({incorrect_pct:.1f}%)")
print(f"  -> excluded:             {excluded}")
print(f"Saved to:                  {OUTPUT_FILE}")
print("=" * 40)
