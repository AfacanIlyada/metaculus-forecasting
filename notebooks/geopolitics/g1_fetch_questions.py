"""
PHASE G1 — Fetch Geopolitics Binary+Resolved Questions
Metaculus Case 2 Extension: Cross-Domain Replication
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
    "categories": "geopolitics",
    "status": "resolved",
    "forecast_type": "binary",
    "order_by": "-comment_count",
    "limit": 100,
    "offset": 0,
}


def api_get(url, headers, params=None, max_retries=5):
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
        records.append({
            "post_id":        item["id"],
            "title":          item.get("title"),
            "url_title":      item.get("url_title"),
            "comment_count":  item.get("comment_count", 0),
            "nr_forecasters": item.get("nr_forecasters", 0),
            "created_at":     item.get("created_at") or q.get("created_at"),
            "resolved_at":    item.get("actual_resolve_time") or q.get("actual_resolve_time"),
            "question_url":   f"https://www.metaculus.com/questions/{item['id']}",
        })

    print(f"Page {page+1}: {len(batch)} fetched, total: {len(records)}")
    if not data.get("next"):
        break
    page += 1
    time.sleep(1.0)

df = pd.DataFrame(records)
before = len(df)
df = df[df["comment_count"] >= 10].reset_index(drop=True)
print(f"After >=10 filter: {len(df)} (dropped {before - len(df)})")

os.makedirs("data/geopolitics", exist_ok=True)
df.to_csv("data/geopolitics/questions_geopolitics.csv", index=False)
print(f"Saved: data/geopolitics/questions_geopolitics.csv")

print("\n========== G1 RESULTS ==========")
print(f"Total fetched:            {before}")
print(f"After >=10 comment filter: {len(df)}")
print(f"Duplicate post_ids:       {df['post_id'].duplicated().sum()}")
print(f"Null resolved_at:         {df['resolved_at'].isna().sum()}")
print(f"comment_count range:      {df['comment_count'].min()} – {df['comment_count'].max()}")
print("=================================")
