"""
PHASE 3 — Scrape Comments
Metaculus Case 2: Epistemic Accuracy Prediction

For each post_id in resolutions_binary.csv, scrape all root comments
using Playwright. Join resolution outcome. Tag bot accounts.
Saves to data/comments_binary_raw.csv.

NOTE: The comments API requires browser cookie auth (not token auth).
We navigate to the first question page to establish cookies, then use
XMLHttpRequest with withCredentials to paginate comments for each post.
"""

import asyncio
import pandas as pd
import json
import os
from playwright.async_api import async_playwright
from dotenv import load_dotenv

load_dotenv()

INPUT_FILE = "data/resolutions_binary.csv"
OUTPUT_FILE = "data/comments_binary_raw.csv"
CHECKPOINT = "data/comments_checkpoint.json"

df_res = pd.read_csv(INPUT_FILE)
resolution_map = dict(zip(df_res["post_id"].astype(str), df_res["resolution"]))
post_ids = df_res["post_id"].tolist()

# Load checkpoint
if os.path.exists(CHECKPOINT):
    with open(CHECKPOINT) as f:
        done = json.load(f)
    # Only keep entries that were successfully scraped (not empty from prior failed run)
    # Re-scrape any that returned 0 comments if they should have comments
    print(f"Resuming: {len(done)} questions already scraped")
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
                continue  # root comments only

            username = (c.get("author") or {}).get("username", "")
            comments.append({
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
            })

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
        print("Cookie warmup done, starting scrape...")

        total = len(post_ids_to_do)
        for i, pid in enumerate(post_ids_to_do):
            if str(pid) in done_dict:
                continue

            comments = await fetch_comments_for_post_xhr(page, pid)
            done_dict[str(pid)] = comments
            print(f"[{i+1}/{total}] post {pid}: {len(comments)} root comments")

            # Checkpoint every 50
            if (i + 1) % 50 == 0:
                with open(CHECKPOINT, "w") as f:
                    json.dump(done_dict, f)
                print(f"  >>> Checkpoint saved ({len(done_dict)} questions done)")

            await asyncio.sleep(0.2)

        await browser.close()

    # Final checkpoint save
    with open(CHECKPOINT, "w") as f:
        json.dump(done_dict, f)


# Clear old checkpoint from failed run (all 0-comment entries)
if done and all(len(v) == 0 for v in done.values()):
    print("Previous checkpoint had all-empty results, clearing it.")
    done = {}
    remaining = post_ids[:]

asyncio.run(scrape_all(remaining, done))


# Flatten to dataframe
all_comments = []
for pid, comments in done.items():
    all_comments.extend(comments)

df = pd.DataFrame(all_comments)

if len(df) > 0:
    # Post-processing: flag bots with mean_vote_score == 0 across 10+ comments
    vote_means = df[~df["is_bot"]].groupby("username")["vote_score"].agg(["mean", "count"])
    zero_vote_bots = vote_means[
        (vote_means["mean"] == 0.0) & (vote_means["count"] >= 10)
    ].index
    df.loc[df["username"].isin(zero_vote_bots), "is_bot"] = True
    print(f"\nAdditional zero-vote-score bots flagged: {len(zero_vote_bots)}")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved: {OUTPUT_FILE}")

    # Validation
    total_questions = len(done)
    total_comments = len(df)
    human_comments = (~df["is_bot"]).sum()
    bot_comments = df["is_bot"].sum()
    zero_comment_qs = sum(1 for comments in done.values() if len(comments) == 0)
    avg_comments = total_comments / total_questions if total_questions else 0
    null_empty_text = df["text"].isna().sum() + (df["text"] == "").sum()

    bot_pct = bot_comments / total_comments * 100 if total_comments else 0

    print("\n")
    print("=" * 40)
    print(" PHASE 3 RESULTS")
    print("=" * 40)
    print(f"Questions scraped:         {total_questions}")
    print(f"Total root comments:       {total_comments}")
    print(f"  -> human comments:       {human_comments}")
    print(f"  -> bot comments:         {bot_comments} ({bot_pct:.1f}%)")
    print(f"Questions with 0 comments: {zero_comment_qs}")
    print(f"Avg comments per question: {avg_comments:.1f}")
    print(f"comment_text null/empty:   {null_empty_text}")
    print(f"Saved to:                  {OUTPUT_FILE}")
    print("=" * 40)
else:
    print("WARNING: No comments found at all!")
