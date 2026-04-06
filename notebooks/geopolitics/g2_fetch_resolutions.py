"""
PHASE G2 — Fetch Geopolitics Resolution Outcomes
Metaculus Case 2 Extension: Cross-Domain Replication

For each post_id in questions_geopolitics.csv, scrape the resolution
outcome ("yes"/"no") and resolved_at using Playwright.
Saves to data/geopolitics/resolutions_geopolitics.csv.
"""

import asyncio
import re
import pandas as pd
import json
import os
import time
from playwright.async_api import async_playwright
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("METACULUS_TOKEN")

INPUT_FILE = "data/geopolitics/questions_geopolitics.csv"
OUTPUT_FILE = "data/geopolitics/resolutions_geopolitics.csv"
CHECKPOINT = "data/geopolitics/resolutions_checkpoint_geo.json"

df = pd.read_csv(INPUT_FILE)
post_ids = df["post_id"].tolist()

# Load checkpoint if exists
if os.path.exists(CHECKPOINT):
    with open(CHECKPOINT) as f:
        done = json.load(f)
    # Filter out errors for retry
    done = {k: v for k, v in done.items() if v.get("resolution") != "error"}
    print(f"Resuming from checkpoint: {len(done)} already done")
else:
    done = {}

remaining = [pid for pid in post_ids if str(pid) not in done]
print(f"Remaining: {len(remaining)} of {len(post_ids)}")


def parse_resolution_from_text(text):
    """Extract resolution from rendered page text."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        stripped = line.strip().upper()
        if stripped in ("RESOLVED", "RESOLVED:"):
            for j in range(i + 1, min(i + 5, len(lines))):
                next_line = lines[j].strip()
                if next_line and next_line.lower() in ("yes", "no", "ambiguous"):
                    return next_line.lower()
    match = re.search(r"it resolved (Yes|No|Ambiguous)", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    match2 = re.search(r"RESOLVED:?\s*(Yes|No|Ambiguous)", text, re.IGNORECASE)
    if match2:
        return match2.group(1).lower()
    return None


async def scrape_resolutions(post_ids_to_do, done_dict):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()

        # Cloudflare warmup
        await page.goto("https://www.metaculus.com")
        await page.wait_for_timeout(5000)
        print("Warmup done, starting scrape...")

        total = len(post_ids_to_do)
        for i, pid in enumerate(post_ids_to_do):
            if str(pid) in done_dict:
                continue

            result = {
                "post_id": pid,
                "resolution": None,
                "actual_mean": None,
                "resolved_at": None,
            }

            try:
                # Step 1: Try API JSON via page.evaluate
                api_url = f"https://www.metaculus.com/api/posts/{pid}/"
                data = await page.evaluate(
                    """
                    async (url, token) => {
                        const r = await fetch(url, {
                            headers: {
                                "Accept": "application/json",
                                "Authorization": "Token " + token
                            }
                        });
                        const text = await r.text();
                        try { return JSON.parse(text); }
                        catch(e) { return {error: text.substring(0, 200)}; }
                    }
                    """,
                    [api_url, TOKEN],
                )

                if not isinstance(data, dict) or "error" in data:
                    pass
                else:
                    q = data.get("question", {}) or {}
                    result["actual_mean"] = q.get("actual_mean")

                    # Extract resolved_at from API
                    result["resolved_at"] = (
                        data.get("actual_resolve_time")
                        or q.get("actual_resolve_time")
                        or data.get("resolved_at")
                    )

                    # Check API resolution
                    api_res = q.get("resolution")
                    if api_res is not None and str(api_res).lower() in (
                        "yes",
                        "no",
                    ):
                        result["resolution"] = str(api_res).lower()

                # Step 2: If no resolution from API, scrape page text
                if result["resolution"] is None:
                    q_url = f"https://www.metaculus.com/questions/{pid}/"
                    await page.goto(
                        q_url, wait_until="networkidle", timeout=30000
                    )
                    await page.wait_for_timeout(2000)
                    body_text = await page.evaluate(
                        "() => document.body.innerText"
                    )
                    resolution = parse_resolution_from_text(body_text)
                    result["resolution"] = resolution if resolution else "unknown"

            except Exception as e:
                print(f"  ERROR on {pid}: {e}")
                result["resolution"] = "error"

            done_dict[str(pid)] = result
            print(
                f"[{i+1}/{total}] {pid}: {result['resolution']} "
                f"| mean={result['actual_mean']} "
                f"| resolved_at={'set' if result['resolved_at'] else 'null'}"
            )

            # Checkpoint every 50
            if (i + 1) % 50 == 0:
                with open(CHECKPOINT, "w") as f:
                    json.dump(done_dict, f)
                print(f"  >>> Checkpoint saved ({len(done_dict)} records)")

            await asyncio.sleep(0.3)

        await browser.close()

    # Final checkpoint
    with open(CHECKPOINT, "w") as f:
        json.dump(done_dict, f)


asyncio.run(scrape_resolutions(remaining, done))


# ============================================================
# Retry pass — re-scrape all "error" entries
# ============================================================
error_ids = [
    int(pid) for pid, rec in done.items() if rec.get("resolution") == "error"
]
if error_ids:
    print(f"\n{'=' * 50}")
    print(f"RETRY PASS — {len(error_ids)} error post_ids")
    print(f"{'=' * 50}")

    async def retry_errors(error_post_ids, done_dict):
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=False)
            page = await browser.new_page()

            await page.goto("https://www.metaculus.com")
            await page.wait_for_timeout(6000)
            print("Warmup done, retrying errors...")

            total = len(error_post_ids)
            for i, pid in enumerate(error_post_ids):
                result = {
                    "post_id": pid,
                    "resolution": None,
                    "actual_mean": None,
                    "resolved_at": None,
                }

                try:
                    api_url = f"https://www.metaculus.com/api/posts/{pid}/"
                    data = await page.evaluate(
                        """
                        async (url, token) => {
                            const r = await fetch(url, {
                                headers: {
                                    "Accept": "application/json",
                                    "Authorization": "Token " + token
                                }
                            });
                            const text = await r.text();
                            try { return JSON.parse(text); }
                            catch(e) { return {error: text.substring(0, 200)}; }
                        }
                        """,
                        [api_url, TOKEN],
                    )

                    if isinstance(data, dict) and "error" not in data:
                        q = data.get("question", {}) or {}
                        result["actual_mean"] = q.get("actual_mean")
                        result["resolved_at"] = (
                            data.get("actual_resolve_time")
                            or q.get("actual_resolve_time")
                            or data.get("resolved_at")
                        )
                        api_res = q.get("resolution")
                        if api_res is not None and str(api_res).lower() in (
                            "yes",
                            "no",
                        ):
                            result["resolution"] = str(api_res).lower()

                    if result["resolution"] is None:
                        q_url = f"https://www.metaculus.com/questions/{pid}/"
                        await page.goto(
                            q_url,
                            wait_until="domcontentloaded",
                            timeout=60000,
                        )
                        await page.wait_for_timeout(4000)
                        body_text = await page.evaluate(
                            "() => document.body.innerText"
                        )
                        resolution = parse_resolution_from_text(body_text)
                        result["resolution"] = (
                            resolution if resolution else "unknown"
                        )

                except Exception as e:
                    print(f"  RETRY ERROR on {pid}: {e}")
                    result["resolution"] = "error"

                done_dict[str(pid)] = result
                print(
                    f"  [{i+1}/{total}] {pid}: {result['resolution']} "
                    f"| mean={result['actual_mean']}"
                )
                await asyncio.sleep(0.5)

            await browser.close()

        with open(CHECKPOINT, "w") as f:
            json.dump(done_dict, f)
        print(f"  >>> Checkpoint saved ({len(done_dict)} records)")

    asyncio.run(retry_errors(error_ids, done))

    remaining_errors = sum(
        1 for r in done.values() if r.get("resolution") == "error"
    )
    print(f"Errors remaining after retry: {remaining_errors}")
else:
    print("\nNo error entries to retry.")


# ============================================================
# Build output
# ============================================================
records = list(done.values())
out_df = pd.DataFrame(records)
out_df["resolution"] = out_df["resolution"].astype(str).str.lower().str.strip()

total_scraped = len(out_df)
yes_count = (out_df["resolution"] == "yes").sum()
no_count = (out_df["resolution"] == "no").sum()
other_count = total_scraped - yes_count - no_count

bad_mask = ~out_df["resolution"].isin(["yes", "no"])
if bad_mask.sum() > 0:
    print(f"\nNon yes/no post_ids ({bad_mask.sum()}):")
    for _, row in out_df[bad_mask].head(20).iterrows():
        print(f"  {row['post_id']}: {row['resolution']}")

out_df = out_df[out_df["resolution"].isin(["yes", "no"])].reset_index(drop=True)
out_df.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# Merge resolved_at back into questions_geopolitics.csv
# ============================================================
q_df = pd.read_csv(INPUT_FILE)
resolved_at_map = {}
for rec in done.values():
    pid = rec.get("post_id")
    rat = rec.get("resolved_at")
    if pid and rat:
        resolved_at_map[pid] = rat

null_before = q_df["resolved_at"].isna().sum()
q_df["resolved_at"] = q_df.apply(
    lambda row: resolved_at_map.get(row["post_id"], row["resolved_at"])
    if pd.isna(row["resolved_at"])
    else row["resolved_at"],
    axis=1,
)
null_after = q_df["resolved_at"].isna().sum()
filled = null_before - null_after

q_df.to_csv(INPUT_FILE, index=False)


# ============================================================
# Summary
# ============================================================
print("\n")
print("=" * 40)
print(" G2 RESULTS")
print("=" * 40)
print(f"Total post_ids in input:   {len(post_ids)}")
print(f"Successfully scraped:      {total_scraped}")
print(f"  -> resolution = yes:     {yes_count} ({yes_count/total_scraped*100:.1f}%)")
print(f"  -> resolution = no:      {no_count} ({no_count/total_scraped*100:.1f}%)")
print(f"  -> unknown/error/dropped:{other_count}")
print(f"Usable yes/no records:     {len(out_df)}")
print(f"resolved_at filled:        {filled} of {null_before} null rows")
print(f"resolved_at still null:    {null_after}")
print(f"Saved: {OUTPUT_FILE}")
print(f"Updated: {INPUT_FILE}")
print("=" * 40)
