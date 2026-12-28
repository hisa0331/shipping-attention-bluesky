"""Cascade statistics on the post-level diffusion network (RQ2).

For each root post (no in-corpus parent): size, depth, max breadth, number of
distinct participating users, share of reposts/quotes/replies, and structural
virality (mean pairwise distance in the cascade tree; Goel et al. 2016)."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def structural_virality(T: nx.DiGraph) -> float:
    n = T.number_of_nodes()
    if n < 2:
        return 0.0
    if n > 2000:  # sampled estimate for very large cascades
        U = T.to_undirected()
        rng = np.random.default_rng(0)
        nodes = list(U)
        src = rng.choice(nodes, 200, replace=False)
        d = [np.mean(list(nx.single_source_shortest_path_length(U, s).values())) for s in src]
        return float(np.mean(d) * n / (n - 1))
    return float(nx.average_shortest_path_length(T.to_undirected()))


def cascades(D: nx.DiGraph, posts: pd.DataFrame) -> pd.DataFrame:
    corpus = set(posts["uri"])
    rows = []
    for root in (n for n in D.nodes if D.in_degree(n) == 0 and n in corpus):
        desc = nx.descendants(D, root)
        nodes = {root} | desc
        T = D.subgraph(nodes)
        depth = nx.single_source_shortest_path_length(D, root)
        levels = pd.Series(depth).value_counts()
        kinds = pd.Series([k for *_, k in T.edges(data="kind")]).value_counts()
        rows.append({
            "root_uri": root, "author_did": D.nodes[root].get("author"),
            "timestamp": D.nodes[root].get("timestamp"),
            "size": len(nodes), "depth": int(max(depth.values())), "max_breadth": int(levels.max()),
            "n_users": len({D.nodes[n].get("author") for n in nodes}),
            "n_replies": int(kinds.get("reply", 0)), "n_quotes": int(kinds.get("quote", 0)),
            "n_reposts": int(kinds.get("repost", 0)),
            "structural_virality": structural_virality(T) if len(nodes) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def cascade_summary(c: pd.DataFrame) -> dict:
    if c.empty:
        return {}
    multi = c[c["size"] > 1]
    return {
        "n_cascades": len(c), "share_with_reaction": len(multi) / len(c),
        "size_mean": c["size"].mean(), "size_median": c["size"].median(), "size_max": int(c["size"].max()),
        "depth_mean": c["depth"].mean(), "depth_max": int(c["depth"].max()),
        "virality_mean_nontrivial": multi["structural_virality"].mean() if len(multi) else np.nan,
        "size_p99": c["size"].quantile(0.99),
    }
