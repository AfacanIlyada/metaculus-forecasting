"""
PHASE 1 — Fetch Binary+Resolved Economy-Business Questions
Metaculus Case 2: Epistemic Accuracy Prediction

Paginates through all binary+resolved economy-business questions
and saves to data/questions_binary.csv.
"""

import requests
import pandas as pd
import os
import time
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("METACULUS_TOKEN")
HEADERS = {"Authorization": f"Token {TOKEN}"}

BASE_URL = "https://www.metaculus.com/api/posts/"
PARAMS = {
    "categories": "economy-business",
    "status": "resolved",
    "forecast_type": "binary",
    "order_by": "-comment_count",
    "limit": 100,
    "offset": 0,
}


def api_get(url, headers, params=None, max_retries=5):
    """GET with retry on 429."""
    for attempt in range(max_retries):
        r = requests.get(url, headers=headers, params=params)
        if r.status_code == 429:
            wait = 2 ** attempt
            print(f"  Rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


records = []
page = 0

while True:
    PARAMS["offset"] = page * 100
    r = api_get(BASE_URL, headers=HEADERS, params=PARAMS)
    data = r.json()

    batch = data.get("results", [])
    if not batch:
        break

    for item in batch:
        q = item.get("question", {}) or {}
        # Only include questions with status=resolved at question level
        if q.get("status") != "resolved" and item.get("resolved") is not True:
            continue
        records.append({
            "post_id":        item["id"],
            "title":          item.get("title"),
            "url_title":      item.get("url_title"),
            "comment_count":  item.get("comment_count", 0),
            "nr_forecasters": item.get("nr_forecasters", 0),
            "created_at":     item.get("created_at"),
            "resolved_at":    q.get("actual_resolve_time") or item.get("actual_resolve_time"),
            "question_url":   f"https://www.metaculus.com/questions/{item['id']}",
        })

    print(f"Page {page+1}: fetched {len(batch)} — total so far: {len(records)}")

    if not data.get("next"):
        break

    page += 1
    time.sleep(0.5)

df = pd.DataFrame(records)
total_fetched = len(df)

# Filter: min 10 comments
before = len(df)
df = df[df["comment_count"] >= 10].reset_index(drop=True)
print(f"\nFiltered {before - len(df)} questions with <10 comments")
print(f"Remaining: {len(df)} questions")

# Deduplicate by post_id
dup_count = df["post_id"].duplicated().sum()
df = df.drop_duplicates(subset="post_id").reset_index(drop=True)

os.makedirs("data", exist_ok=True)
df.to_csv("data/questions_binary.csv", index=False)
print(f"\nSaved: data/questions_binary.csv")
print(df[["post_id", "title", "comment_count"]].head(10).to_string())

# Validation
null_resolved = df["resolved_at"].isna().sum()
comment_min = df["comment_count"].min()
comment_max = df["comment_count"].max()

print("\n")
print("=" * 40)
print(" PHASE 1 RESULTS")
print("=" * 40)
print(f"Total fetched:            {total_fetched}")
print(f"After >=10 comment filter: {len(df)}")
print(f"Duplicate post_ids:       {dup_count}")
print(f"Null resolved_at:         {null_resolved}")
print(f"comment_count range:      {comment_min} - {comment_max}")
print(f"Saved to:                 data/questions_binary.csv")
print("=" * 40)
