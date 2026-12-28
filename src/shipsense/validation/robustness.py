"""Validation 2 (keyword sensitivity) and Validation 3 (network robustness).

Each variant re-runs the core network analysis and is compared with the
reference (full network / expanded keywords):
  - Spearman correlation of PageRank and betweenness on common nodes
  - Jaccard overlap of the top-k actors
  - NMI / ARI of community partitions on common nodes
  - change in global metrics (density, modularity, centralization, E-I)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..config import Config
from ..io import read_parquet, write_csv, write_json
from ..network.community import compare_partitions
from ..network.pipeline import core_network_analysis, load_inputs
from ..nlp.topics import tag_posts, topic_prevalence
from ..preprocessing.filtering import analysis_text

log = logging.getLogger("shipsense")


def compare(ref: dict, var: dict, top_k: int = 20) -> dict:
    a, b = ref["node_metrics"].set_index("did"), var["node_metrics"].set_index("did")
    common = a.index.intersection(b.index)
    out = {"nodes": len(b), "node_overlap_with_ref": len(common) / len(a) if len(a) else np.nan}
    for m in ("pagerank", "betweenness", "degree"):
        out[f"spearman_{m}"] = spearmanr(a.loc[common, m], b.loc[common, m]).statistic if len(common) > 2 else np.nan
        ta, tb = set(a[m].nlargest(top_k).index), set(b[m].nlargest(top_k).index)
        out[f"top{top_k}_jaccard_{m}"] = len(ta & tb) / len(ta | tb) if ta | tb else np.nan
    if ref["partition"] and var["partition"]:
        c = compare_partitions(ref["partition"], var["partition"])
        out["partition_nmi"], out["partition_ari"] = c["nmi"], c["ari"]
    for k in ("density", "modularity", "degree_centralization", "ei_domain", "n_communities", "cross_community_share"):
        out[k] = var["graph_metrics"].get(k)
        out[f"delta_{k}"] = (var["graph_metrics"].get(k, np.nan) or np.nan) - (ref["graph_metrics"].get(k, np.nan) or np.nan)
    return out


def run_robustness(cfg: Config) -> pd.DataFrame:
    inp = load_inputs(cfg)
    posts, users, rp, qp = inp["posts"], inp["users"], inp["reposts"], inp["quote_posts"]
    bots = set(users.loc[users["is_bot"], "did"])
    hi = set(users.loc[users["high_activity"], "did"])
    ref = core_network_analysis(posts, users, rp, qp, cfg)
    variants = {
        "bots_excluded": dict(posts=posts[~posts["author_did"].isin(bots)], exclude=bots),
        "high_activity_excluded": dict(posts=posts[~posts["author_did"].isin(hi)], exclude=hi),
        "low_degree_excluded_2core": dict(posts=posts, min_degree=2),
        "no_repost_layer": dict(posts=posts, reposts=None),
    }
    rows = [{"variant": "full", **compare(ref, ref)}]
    for name, v in variants.items():
        r = core_network_analysis(v["posts"], users, v.get("reposts", rp), qp, cfg,
                                  min_degree=v.get("min_degree", 1), exclude_nodes=v.get("exclude"))
        rows.append({"variant": name, **compare(ref, r)})
        log.info("robustness %s done", name)
    df = pd.DataFrame(rows)
    write_csv(df, cfg.path("results", "validation", "network_robustness.csv", mkdir=True))
    return df


def run_keyword_sensitivity(cfg: Config) -> dict:
    """Minimal vs expanded keyword rule (Validation 2)."""
    inp = load_inputs(cfg)
    users, rp, qp = inp["users"], inp["reposts"], inp["quote_posts"]
    expanded = inp["posts"]
    allp = read_parquet(cfg.path("processed", "posts_all.parquet"))
    minimal = allp[allp["in_minimal"] & (allp["lang"] == cfg["language"]["primary"])].reset_index(drop=True)
    kw = cfg.keywords()
    minimal = tag_posts(minimal, analysis_text(minimal, cfg["preprocessing"]["include_link_card_text"]), kw)
    rp_min = rp[rp["subject_uri"].isin(minimal["uri"])] if rp is not None else None

    ref = core_network_analysis(expanded, users, rp, qp, cfg)
    var = core_network_analysis(minimal, users, rp_min, qp, cfg)
    cmp = compare(ref, var)
    pe = topic_prevalence(expanded).set_index("topic")["share"]
    pm = topic_prevalence(minimal).set_index("topic")["share"]
    common = pe.index.intersection(pm.index)
    res = {
        "posts_expanded": len(expanded), "posts_minimal": len(minimal),
        "post_overlap_share_of_expanded": float(expanded["uri"].isin(minimal["uri"]).mean()) if len(expanded) else np.nan,
        "users_expanded": int(expanded["author_did"].nunique()), "users_minimal": int(minimal["author_did"].nunique()),
        "topic_prevalence_spearman": float(spearmanr(pe[common], pm[common]).statistic) if len(common) > 2 else np.nan,
        **{f"network_{k}": v for k, v in cmp.items()},
    }
    write_json(cfg.path("results", "validation", "keyword_sensitivity.json", mkdir=True), res)
    return res
