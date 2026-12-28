"""Build the public data release (Hugging Face dataset) from the private processed data.

The release contains post identifiers and labels, pseudonymous interaction edges and account
values (never in the same table as post identifiers), and aggregate results. It contains no post text, handles, display names or profile text.

    export SHIPSENSE_RELEASE_SALT=<random secret, never published>
    python release/build_release.py --out ../shipping-attention-bluesky-data

Inputs (private, produced by the pipeline and the scripts in scripts/):
    data/processed/{posts_all,posts,post_themes,post_topics_pone,post_bertopic,
                    edges_pone,links_pone,users}.parquet
    results/pone/
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
R = ROOT / "results" / "pone"
HERE = Path(__file__).resolve().parent
THEMES = ["T0_climate", "T1_air_health", "T2_discharges", "T3_physical", "T4_fuels", "T5_governance"]
# result files that identify accounts by DID are replaced by data/accounts.parquet
PRIVATE_RESULTS = {"user_bias.csv"}


def pseudonymizer(salt: str):
    cache: dict[str, str] = {}

    def f(did):
        if not isinstance(did, str):
            return None
        if did not in cache:
            cache[did] = "acct_" + hashlib.sha256((salt + did).encode()).hexdigest()[:12]
        return cache[did]
    return f


def build(out: Path, salt: str) -> None:
    """No table links a pseudonymous account id to a post: the AT URI of a post contains its
    author's DID, so any row holding both would reveal the DID behind the pseudonym (and,
    through the interaction edges, what that account liked or reposted).
      posts, links      -> post-level, no account ids
      interactions      -> account-level, no post URIs, year only
      accounts          -> account-level, no counts or times that could be matched to posts
    """
    pid = pseudonymizer(salt)
    (out / "data").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- posts (no account ids)
    allp = pd.read_parquet(P / "posts_all.parquet")
    ana = pd.read_parquet(P / "posts.parquet", columns=["uri"])
    th = pd.read_parquet(P / "post_themes.parquet")
    tp = pd.read_parquet(P / "post_topics_pone.parquet", columns=["uri", "topics", "clusters"])
    bt = pd.read_parquet(P / "post_bertopic.parquet")
    posts = pd.DataFrame({
        "uri": allp["uri"],
        "timestamp": pd.to_datetime(allp["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "year": pd.to_datetime(allp["timestamp"], utc=True).dt.year.astype("Int64"),
        "lang": allp["lang"],
        "search_queries": allp["queries"].map(lambda q: list(q) if q is not None else []),
        "analysed": allp["uri"].isin(set(ana["uri"])),
        "is_reply": allp["reply_parent"].notna(),
        "is_quote": allp["quote_uri"].notna(),
        "like_count": allp["like_count"], "repost_count": allp["repost_count"],
        "reply_count": allp["reply_count"], "quote_count": allp["quote_count"],
    })
    posts = posts.merge(th[["uri"] + THEMES], on="uri", how="left")
    posts[THEMES] = posts[THEMES].astype("boolean")
    posts = posts.merge(tp.rename(columns={"topics": "dict_topics", "clusters": "issue_clusters"}), on="uri", how="left")
    posts = posts.merge(bt.rename(columns={"topic": "bertopic"}), on="uri", how="left")
    posts["bertopic"] = posts["bertopic"].astype("Int64")
    for c in ("dict_topics", "issue_clusters"):
        posts[c] = posts[c].map(lambda v: [x for x in v] if isinstance(v, (list, np.ndarray)) else None)
    posts.to_parquet(out / "data" / "posts.parquet", index=False)

    # ---------------------------------------------------------------- interactions (no post URIs, year only)
    e = pd.read_parquet(P / "edges_pone.parquet")
    inter = pd.DataFrame({"layer": e["layer"], "source_id": e["src"].map(pid), "target_id": e["dst"].map(pid),
                          "year": e["year"].astype("Int64")})
    inter = inter.sample(frac=1, random_state=0).sort_values(["layer", "year"], kind="stable").reset_index(drop=True)
    inter.to_parquet(out / "data" / "interactions.parquet", index=False)

    # ---------------------------------------------------------------- links (post-level, no account ids)
    lk = pd.read_parquet(P / "links_pone.parquet")
    links = pd.DataFrame({"uri": lk["uri"], "year": lk["year"],
                          # links to a handle subdomain (<name>.bsky.social) would name an account
                          "domain": lk["domain"].str.replace(r"^.+\.bsky\.social$", "bsky.social", regex=True),
                          "automated_account": lk["automated"],
                          "mbfc_bias": lk["bias"], "mbfc_fact": lk["fact"], "lin_quality": lk["lin"]})
    links.to_parquet(out / "data" / "links.parquet", index=False)

    # ---------------------------------------------------------------- accounts that posted (no post-derived counts/times)
    a = pd.read_parquet(P / "posts.parquet", columns=["author_did"])
    acc = pd.DataFrame(index=pd.Index(a["author_did"].unique(), name="author_did"))
    users = pd.read_parquet(P / "users.parquet", columns=["did", "is_bot"]).set_index("did")
    auto = set(lk.loc[lk["automated"], "author_did"])
    acc["automated"] = acc.index.isin(auto) | users["is_bot"].reindex(acc.index).fillna(False).astype(bool).values
    # source bias (left -1, center 0, right +1) over rated links, excluding automated accounts
    ok = lk[~lk["automated"] & lk["bias"].notna()]
    sb = ok.assign(s=ok["bias"].map({"left": -1, "center": 0, "right": 1})).groupby("author_did")["s"].agg(["mean", "size"])
    acc["source_bias"] = sb["mean"]
    acc["source_bias_min2"] = sb["size"].reindex(acc.index).fillna(0) >= 2
    # issue focus: -1 ports & health ... +1 climate governance (posts in exactly one of the two clusters)
    cl = pd.read_csv(R / "topic_clusters.csv").set_index("topic")["cluster"]
    local, gov = int(cl["ports"]), int(cl["IMO"])
    t = pd.read_parquet(P / "post_topics_pone.parquet")
    t = t.assign(lo=t["clusters"].map(lambda c: local in c), gv=t["clusters"].map(lambda c: gov in c))
    t = t[t["lo"] ^ t["gv"]]
    g = t.groupby("author_did").agg(n=("uri", "size"), gv=("gv", "sum"))
    acc["issue_focus"] = (2 * g["gv"] - g["n"]) / g["n"]
    acc["issue_focus_min2"] = g["n"].reindex(acc.index).fillna(0) >= 2
    acc = acc.reset_index()
    acc.insert(0, "account_id", acc.pop("author_did").map(pid))
    acc = acc.sample(frac=1, random_state=0).sort_values("account_id").reset_index(drop=True)
    acc.to_parquet(out / "data" / "accounts.parquet", index=False)

    # ---------------------------------------------------------------- dictionaries, results, scripts
    (out / "dictionaries").mkdir(exist_ok=True)
    for f in ("keywords.yaml", "pressure_themes.yaml", "url_domains.yaml"):
        shutil.copy(ROOT / "config" / f, out / "dictionaries" / f)
    (out / "results").mkdir(exist_ok=True)
    for f in sorted(R.iterdir()):
        if f.is_file() and f.suffix in {".csv", ".json"} and f.name not in PRIVATE_RESULTS:
            shutil.copy(f, out / "results" / f.name)
    for f in ("hydrate.py", "DATASET_CARD.md"):
        shutil.copy(HERE / f, out / ("README.md" if f == "DATASET_CARD.md" else f))
    shutil.copy(__file__, out / "build_release.py")

    print(f"posts {len(posts):,} (analysed {posts['analysed'].sum():,}), interactions {len(inter):,}, "
          f"links {len(links):,}, accounts {len(acc):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    salt = os.environ.get("SHIPSENSE_RELEASE_SALT")
    if not salt:
        raise SystemExit("set SHIPSENSE_RELEASE_SALT to a random secret (it must not be published)")
    build(a.out, salt)
