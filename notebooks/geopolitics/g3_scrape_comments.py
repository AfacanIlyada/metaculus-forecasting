"""
PHASE G3 — Scrape Geopolitics Comments
Metaculus Case 2 Extension: Cross-Domain Replication

Uses XHR with withCredentials (browser cookie auth) — same approach
as the working economy-business scraper.
"""

import asyncio
import pandas as pd
import json
import os
import re
from playwright.async_api import async_playwright
from dotenv import load_dotenv

load_dotenv()

INPUT_FILE = "data/geopolitics/resolutions_geopolitics.csv"
OUTPUT_FILE = "data/geopolitics/comments_geopolitics_raw.csv"
CHECKPOINT = "data/geopolitics/comments_checkpoint_geo.json"

df_res = pd.read_csv(INPUT_FILE)
resolution_map = dict(zip(df_res["post_id"].astype(str), df_res["resolution"]))
post_ids = df_res["post_id"].tolist()

if os.path.exists(CHECKPOINT):
    with open(CHECKPOINT) as f:
        done = json.load(f)
    print(f"Resuming: {len(done)} questions done")
else:
    done = {}

remaining = [pid for pid in post_ids if str(pid) not in done]
print(f"Remaining: {len(remaining)} of {len(post_ids)}")

BOT_PREFIXES = ("metac-", "5cast")
BOT_EXACT = {"InstitutPelFutur", "metaculus-admin"}


def is_bot_account(username):
    u = username or ""
    if any(u.startswith(p) for p in BOT_PREFIXES):
        return True
    if "bot" in u.lower():
        return True
    if u in BOT_EXACT:
        return True
    return False


async def fetch_comments_for_post_xhr(page, post_id):
    """Fetch all root comments for a post using XHR with browser cookies."""
    comments = []
    offset = 0

    while True:
        api_path = (
            f"/api-proxy/comments/"
            f"?post={post_id}&limit=10&use_root_comments_pagination=true"
            f"&is_private=false&sort=-created_at&offset={offset}"
        )
        try:
            data = await page.evaluate(
                """
                (path) => {
                    return new Promise((resolve, reject) => {
                        const xhr = new XMLHttpRequest();
                        xhr.open('GET', path);
                        xhr.setRequestHeader('Accept', 'application/json');
                        xhr.withCredentials = true;
                        xhr.timeout = 15000;
                        xhr.onload = () => {
                            try { resolve(JSON.parse(xhr.responseText)); }
                            catch(e) { resolve({error: xhr.responseText.substring(0, 200), status: xhr.status}); }
                        };
                        xhr.onerror = () => resolve({error: 'network error'});
                        xhr.ontimeout = () => resolve({error: 'timeout'});
                        xhr.send();
                    });
                }
                """,
                api_path,
            )
        except Exception as e:
            print(f"    XHR error at offset {offset}: {e}")
            break

        if isinstance(data, dict) and "error" in data:
            print(f"    API error at offset {offset}: {data['error'][:100]}")
            break

        results = data.get("results", [])
        if not results:
            break

        for c in results:
            if c.get("parent_id") is not None:
                continue
            username = (c.get("author") or {}).get("username", "")
            comments.append(
                {
                    "comment_id": c["id"],
                    "post_id": post_id,
                    "text": c.get("text", ""),
                    "username": username,
                    "vote_score": c.get("vote_score", 0),
                    "changed_my_mind": c.get("changed_my_mind", 0),
                    "included_forecast": c.get("included_forecast", False),
                    "created_at": c.get("created_at"),
                    "resolution": resolution_map.get(str(post_id)),
                    "is_bot": is_bot_account(username),
                }
            )

        total = data.get("count", 0)
        offset += 10
        if offset >= total:
            break

    return comments


async def scrape_all(post_ids_to_do, done_dict):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()

        # Navigate to a question page to establish browser cookies
        first_pid = post_ids_to_do[0] if post_ids_to_do else post_ids[0]
        await page.goto(f"https://www.metaculus.com/questions/{first_pid}/")
        await page.wait_for_timeout(8000)
        print("Cookie warmup done...")

        total = len(post_ids_to_do)
        for i, pid in enumerate(post_ids_to_do):
            if str(pid) in done_dict:
                continue
            comments = await fetch_comments_for_post_xhr(page, pid)
            done_dict[str(pid)] = comments
            print(
                f"[{i+1}/{total}] post {pid}: {len(comments)} root comments"
            )

            if (i + 1) % 50 == 0:
                with open(CHECKPOINT, "w") as f:
                    json.dump(done_dict, f)
                print(f"  >>> Checkpoint saved")

        await browser.close()

    with open(CHECKPOINT, "w") as f:
        json.dump(done_dict, f)


asyncio.run(scrape_all(remaining, done))

all_comments = []
for pid, comments in done.items():
    all_comments.extend(comments)

df = pd.DataFrame(all_comments)

if len(df) == 0:
    print("No comments found! Check browser cookie auth.")
    exit(1)

# Post-processing: zero-vote-score bot detection
df["is_bot"] = df["is_bot"].map(
    {"True": True, "False": False, True: True, False: False}
)
vote_means = (
    df[~df["is_bot"]].groupby("username")["vote_score"].agg(["mean", "count"])
)
zero_bots = vote_means[
    (vote_means["mean"] == 0.0) & (vote_means["count"] >= 10)
].index
df.loc[df["username"].isin(zero_bots), "is_bot"] = True
print(f"Additional zero-vote bots flagged: {len(zero_bots)}")

# LLM-pattern bot detection
llm_pattern_mask = (df["is_bot"] == False) & df["text"].str.contains(
    "Bot Name|Total Cost|Time Spent|LLMs:", na=False
)
llm_bot_users = df[llm_pattern_mask]["username"].unique()
print(f"LLM-pattern users flagged: {len(llm_bot_users)}: {llm_bot_users}")
df.loc[df["username"].isin(llm_bot_users), "is_bot"] = True

# Nullify redacted comments
redacted = r"^\s*(\*{3,}|\[deleted\]|\[removed\]|\(redacted\))\s*$"
mask = df["text"].str.contains(redacted, case=False, na=False, regex=True)
print(f"Redacted comments nullified: {mask.sum()}")
df.loc[mask, "text"] = None

df.to_csv(OUTPUT_FILE, index=False)

print("\n========== G3 RESULTS ==========")
print(f"Questions scraped:         {len(done)}")
print(f"Total root comments:       {len(df)}")
print(f"  Human comments:          {(~df['is_bot']).sum()}")
print(f"  Bot comments:            {df['is_bot'].sum()} ({df['is_bot'].mean()*100:.1f}%)")
print(f"Avg comments/question:     {len(df)/len(done):.1f}")
print(f"Saved: {OUTPUT_FILE}")
print("=================================")
