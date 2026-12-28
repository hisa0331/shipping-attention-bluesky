"""Retrieve the text of the released posts from the public Bluesky API.

    pip install pandas pyarrow requests
    python hydrate.py --posts data/posts.parquet --out hydrated.jsonl [--analysed-only]

Uses app.bsky.feed.getPosts (25 URIs per request, no login needed). Posts deleted by
their authors since collection are not returned. Keep hydrated text private and follow
Bluesky's terms of service and the dataset licence.
"""
import argparse
import json
import time

import pandas as pd
import requests

API = "https://public.api.bsky.app/xrpc/app.bsky.feed.getPosts"

ap = argparse.ArgumentParser()
ap.add_argument("--posts", default="data/posts.parquet")
ap.add_argument("--out", default="hydrated.jsonl")
ap.add_argument("--analysed-only", action="store_true")
ap.add_argument("--sleep", type=float, default=0.2)
a = ap.parse_args()

df = pd.read_parquet(a.posts, columns=["uri", "analysed"])
uris = df.loc[df["analysed"], "uri"].tolist() if a.analysed_only else df["uri"].tolist()
s = requests.Session()
s.headers["User-Agent"] = "shipping-attention-bluesky-hydrate/1.0 (research)"
found = 0
with open(a.out, "w") as f:
    for i in range(0, len(uris), 25):
        for attempt in range(5):
            r = s.get(API, params={"uris": uris[i:i + 25]}, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            break
        for p in r.json().get("posts", []):
            rec = p.get("record", {})
            embed = (p.get("embed") or {}).get("external") or {}
            f.write(json.dumps({"uri": p["uri"], "text": rec.get("text"), "created_at": rec.get("createdAt"),
                                "langs": rec.get("langs"), "link_title": embed.get("title"),
                                "link_description": embed.get("description"), "link_uri": embed.get("uri")},
                               ensure_ascii=False) + "\n")
            found += 1
        time.sleep(a.sleep)
print(f"retrieved {found:,} of {len(uris):,} posts -> {a.out}")
