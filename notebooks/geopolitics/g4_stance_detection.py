"""
PHASE G4 — Stance Detection (Geopolitics)
Metaculus Case 2 Extension: Cross-Domain Replication
V2 no-world-knowledge prompt, claude-haiku-4-5-20251001
"""

import pandas as pd
import numpy as np
import json
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
HEADERS = {
    "x-api-key": ANTHROPIC_KEY,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json",
}

INPUT_FILE = "data/geopolitics/comments_geopolitics_raw.csv"
OUTPUT_FILE = "data/geopolitics/comments_geopolitics_stance.csv"
CACHE_FILE = "data/geopolitics/stance_cache_geo.json"

df = pd.read_csv(INPUT_FILE)
q_df = pd.read_csv("data/geopolitics/questions_geopolitics.csv")
title_map = dict(zip(q_df["post_id"], q_df["title"]))

df["is_bot"] = df["is_bot"].map(
    {"True": True, "False": False, True: True, False: False}
)

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    cache = {k: v for k, v in cache.items() if v.get("stance") != "ERROR"}
    print(f"Cache loaded: {len(cache)} classified")
else:
    cache = {}

eligible = df[
    (df["is_bot"] == False)
    & (df["text"].notna())
    & (df["text"].str.strip() != "")
].copy()

remaining = eligible[~eligible["comment_id"].astype(str).isin(cache)]
print(f"Eligible: {len(eligible)} | Cached: {len(cache)} | Remaining: {len(remaining)}")

SYSTEM_PROMPT_V2 = (
    "You are classifying forecasting comments based solely on their linguistic content. "
    "Given a question title and a comment, determine whether the commenter's language "
    "implies they expect the question to resolve YES or NO. "
    "IMPORTANT: Base your classification ONLY on the language and reasoning expressed "
    "in the comment. Do NOT use any knowledge of how the question actually resolved "
    "or what happened in reality. You are analyzing what the commenter believed "
    "at the time of writing, based only on their words. "
    "Respond ONLY with valid JSON, no other text."
)


def classify_comment(comment_id, question_title, comment_text):
    user_msg = (
        f"Question: {question_title}\n\n"
        f"Comment: {comment_text}\n\n"
        "Based ONLY on the language in this comment (not on what you know about "
        "the outcome), classify the commenter's implied forecast direction.\n"
        '{"stance": "YES|NO|NEUTRAL|UNCLEAR", '
        '"confidence": "HIGH|MEDIUM|LOW", "reasoning": "one sentence"}'
    )
    payload = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 150,
        "system": SYSTEM_PROMPT_V2,
        "messages": [{"role": "user", "content": user_msg}],
    }
    for attempt in range(3):
        try:
            r = requests.post(
                ANTHROPIC_URL, headers=HEADERS, json=payload, timeout=30
            )
            if r.status_code in (429, 529):
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            raw = r.json()["content"][0]["text"].strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            result = json.loads(raw)
            stance = result.get("stance", "UNCLEAR").upper()
            confidence = result.get("confidence", "LOW").upper()
            if stance not in ("YES", "NO", "NEUTRAL", "UNCLEAR"):
                stance = "UNCLEAR"
            if confidence not in ("HIGH", "MEDIUM", "LOW"):
                confidence = "LOW"
            return {
                "stance": stance,
                "confidence": confidence,
                "reasoning": result.get("reasoning", ""),
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "stance": "ERROR",
                    "confidence": "LOW",
                    "reasoning": str(e),
                }
            time.sleep(5)


rows = remaining.to_dict("records")
total = len(rows)

for i, row in enumerate(rows):
    cid = str(row["comment_id"])
    if cid in cache:
        continue
    title = title_map.get(row["post_id"], "Unknown question")
    text = str(row["text"])[:2000]
    result = classify_comment(cid, title, text)
    cache[cid] = result

    if (i + 1) % 50 == 0 or i == total - 1:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f)
        print(f"[{i+1}/{total}] Saved — last: {cid} → {result['stance']}")
    elif (i + 1) % 10 == 0:
        print(f"[{i+1}/{total}] {cid} → {result['stance']}")
    time.sleep(0.2)

# Final cache save
with open(CACHE_FILE, "w") as f:
    json.dump(cache, f)


# Build output
def get_field(cid, field):
    return cache.get(str(cid), {}).get(field)


df["stance"] = df["comment_id"].apply(lambda x: get_field(x, "stance"))
df["confidence"] = df["comment_id"].apply(lambda x: get_field(x, "confidence"))
df["reasoning"] = df["comment_id"].apply(lambda x: get_field(x, "reasoning"))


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

# Summary
from collections import Counter

stance_counts = Counter(df["stance"].dropna())
errors = stance_counts.get("ERROR", 0)
corr_n = (df["comment_was_right"] == 1).sum()
incorr_n = (df["comment_was_right"] == 0).sum()
total_mod = corr_n + incorr_n

print("\n========== G4 RESULTS ==========")
print(f"Total comments:            {len(df)}")
print(f"Eligible (human+non-empty):{len(eligible)}")
print(f"  YES:     {stance_counts.get('YES', 0)}")
print(f"  NO:      {stance_counts.get('NO', 0)}")
print(f"  NEUTRAL: {stance_counts.get('NEUTRAL', 0)}")
print(f"  UNCLEAR: {stance_counts.get('UNCLEAR', 0)}")
print(f"  ERROR:   {errors}")
print(f"comment_was_right=1: {corr_n} ({corr_n/total_mod*100:.1f}%)" if total_mod else "")
print(f"comment_was_right=0: {incorr_n} ({incorr_n/total_mod*100:.1f}%)" if total_mod else "")
print(f"Usable rows:         {total_mod}")
print(f"Saved: {OUTPUT_FILE}")
print("=================================")
