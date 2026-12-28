"""Option A (Section 19): which scientific / policy / NGO / news sources flow into
the network, who shares them, and how far they travel."""
from __future__ import annotations

import pandas as pd

from ..config import Config, load_yaml
from ..io import read_parquet, write_csv, write_json
from ..network.pipeline import load_inputs


class SourceClassifier:
    def __init__(self, domains_cfg: dict):
        self.suffix = {}
        for cat, doms in domains_cfg.items():
            for d in doms:
                self.suffix[d.lower()] = cat

    def classify(self, domain: str | None) -> str:
        if not domain:
            return "none"
        parts = domain.lower().split(".")
        for i in range(len(parts) - 1):  # longest suffix first
            cand = ".".join(parts[i:])
            if cand in self.suffix:
                return self.suffix[cand]
        if domain.endswith(".gov") or ".gov." in domain or domain.endswith(".go.jp"):
            return "government"
        if domain.endswith(".edu") or ".ac." in domain or ".edu." in domain:
            return "scientific"
        return "other"


def run_links(cfg: Config) -> dict:
    inp = load_inputs(cfg)
    posts, users = inp["posts"], inp["users"]
    clf = SourceClassifier(load_yaml(cfg.path("url_domains")))
    out = cfg.path("results", "links", mkdir=True)
    nodes_p = cfg.path("processed", "node_table.parquet")
    comm = read_parquet(nodes_p).set_index("did")["community"] if nodes_p.exists() else pd.Series(dtype=float)
    dom = users.set_index("did")["domain"]

    long = posts[["uri", "author_did", "url_domains", "external_urls", "repost_count", "quote_count",
                  "like_count", "timestamp"]].explode("url_domains").dropna(subset=["url_domains"]).reset_index(drop=True)
    long["source_type"] = long["url_domains"].map(clf.classify)
    long["author_domain"] = long["author_did"].map(dom)
    long["author_community"] = long["author_did"].map(comm)
    for c in ("repost_count", "quote_count", "like_count"):
        long[c] = long[c].astype("float")

    posts_with_link = posts["url_domains"].map(len).gt(0).mean()
    by_type = long.groupby("source_type").agg(posts=("uri", "nunique"), authors=("author_did", "nunique"),
                                              mean_reposts=("repost_count", "mean"),
                                              median_reposts=("repost_count", "median"),
                                              mean_quotes=("quote_count", "mean")).reset_index()
    write_csv(by_type, out / "source_types.csv")
    top = (long.groupby(["url_domains", "source_type"]).agg(posts=("uri", "nunique"), authors=("author_did", "nunique"),
                                                            reposts=("repost_count", "sum"))
           .reset_index().sort_values("posts", ascending=False))
    write_csv(top.head(300), out / "top_domains.csv")
    write_csv(pd.crosstab(long["author_domain"], long["source_type"], normalize="index").reset_index(),
              out / "source_type_by_actor_domain.csv")
    if long["author_community"].notna().any():
        write_csv(pd.crosstab(long["author_community"], long["source_type"], normalize="index").reset_index(),
                  out / "source_type_by_community.csv")
    # most-shared scientific / policy URLs (for manual inspection of which studies enter the discourse)
    sci = posts.explode("external_urls").dropna(subset=["external_urls"]).reset_index(drop=True)
    sci["source_type"] = sci["url_domains"].map(lambda ds: clf.classify(ds[0]) if ds else "none")
    sci = sci[sci["source_type"].isin(["scientific", "imo_intergovernmental", "government", "ngo"])]
    write_csv(sci.groupby(["external_urls", "source_type"]).agg(posts=("uri", "nunique"),
                                                                authors=("author_did", "nunique"))
              .reset_index().sort_values("posts", ascending=False).head(200), out / "top_evidence_urls.csv")
    res = {"share_posts_with_link": float(posts_with_link),
           "source_type_counts": long["source_type"].value_counts().to_dict()}
    write_json(out / "links_summary.json", res)
    return res
