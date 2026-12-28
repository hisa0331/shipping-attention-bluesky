"""Cross-domain connection and bridging actors (RQ4, H2)."""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from .metrics import gini

ANALYSIS_DOMAINS = ["science", "policy", "industry", "environmental", "media"]
KEY_PAIRS = [("science", "policy"), ("industry", "policy"), ("science", "environmental"),
             ("environmental", "policy"), ("media", "science"), ("industry", "environmental")]


def mixing_matrix(G: nx.DiGraph, attr: str = "domain", weight: str = "weight") -> pd.DataFrame:
    """Weighted interactions from row-group to column-group."""
    rows = [(G.nodes[s].get(attr) or "unknown", G.nodes[d].get(attr) or "unknown", w)
            for s, d, w in G.edges(data=weight, default=1)]
    df = pd.DataFrame(rows, columns=["from", "to", "w"])
    return df.pivot_table(index="from", columns="to", values="w", aggfunc="sum", fill_value=0)


def ei_index(G: nx.DiGraph, attr: str = "domain") -> tuple[float, pd.DataFrame]:
    """Krackhardt E-I index overall and per group: (external - internal)/(total).
    -1 = fully homophilous, +1 = fully heterophilous."""
    rows = []
    for s, d, w in G.edges(data="weight", default=1):
        a, b = G.nodes[s].get(attr), G.nodes[d].get(attr)
        if a is None or b is None:
            continue
        rows.append((a, a != b, w))
        rows.append((b, a != b, w))
    df = pd.DataFrame(rows, columns=["group", "external", "w"])
    if df.empty:
        return np.nan, pd.DataFrame()
    per = df.groupby(["group", "external"])["w"].sum().unstack(fill_value=0).reindex(columns=[False, True], fill_value=0)
    per["ei"] = (per[True] - per[False]) / (per[True] + per[False])
    tot = df.groupby("external")["w"].sum().reindex([False, True], fill_value=0)
    return float((tot[True] - tot[False]) / tot.sum()), per.rename(columns={False: "internal", True: "external"}).reset_index()


def participation_coefficient(U: nx.Graph, part: dict) -> dict:
    """Guimerà–Amaral participation coefficient: 1 - sum_s (k_is / k_i)^2."""
    out = {}
    for n in U.nodes:
        k, by = 0.0, {}
        for nb, d in U[n].items():
            w = d.get("weight", 1)
            k += w
            c = part.get(nb, -1)
            by[c] = by.get(c, 0) + w
        out[n] = float(1 - sum((v / k) ** 2 for v in by.values())) if k else 0.0
    return out


def pair_betweenness(U: nx.Graph, groups: dict[str, set], pairs=KEY_PAIRS) -> pd.DataFrame:
    """Subset betweenness: how often each node lies on shortest paths between
    members of domain A and domain B (Brandes subset betweenness)."""
    cols = {}
    for a, b in pairs:
        A, B = groups.get(a, set()) & set(U), groups.get(b, set()) & set(U)
        if not A or not B:
            continue
        cols[f"btw_{a}_{b}"] = nx.betweenness_centrality_subset(U, sources=A, targets=B, normalized=False)
    return pd.DataFrame(cols).fillna(0.0)


def bridging_table(U: nx.Graph, node_attrs: pd.DataFrame, part: dict, node_metrics: pd.DataFrame,
                   labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-node bridging table, concentration summary per domain pair)."""
    attrs = node_attrs.set_index("did")
    groups = {d: set(attrs.index[attrs["domain"] == d]) for d in ANALYSIS_DOMAINS}
    pb = pair_betweenness(U, groups)
    pc = pd.Series(participation_coefficient(U, part), name="participation")
    ndom = pd.Series({n: len({attrs.at[x, "domain"] for x in U[n] if x in attrs.index} - {"public", "other"})
                      for n in U.nodes}, name="n_neighbor_domains")
    t = (node_metrics.set_index("did")[["degree", "betweenness", "pagerank"]]
         .join(pc).join(ndom).join(pb).join(attrs[["actor_type", "domain"]]))
    t["community"] = t.index.map(part)
    t["label"] = t.index.map(labels)
    t = t.sort_values("betweenness", ascending=False)

    summ = []
    for c in pb.columns:
        v = pb[c].to_numpy()
        tot = v.sum()
        srt = np.sort(v)[::-1]
        k1 = max(1, int(np.ceil(0.01 * len(v))))
        summ.append({"pair": c.replace("btw_", ""), "total_pair_betweenness": tot,
                     "n_nodes_on_paths": int((v > 0).sum()),
                     "top1pct_share": srt[:k1].sum() / tot if tot else np.nan,
                     "top10_share": srt[:10].sum() / tot if tot else np.nan,
                     "gini": gini(v)})
    return t.reset_index().rename(columns={"index": "did"}), pd.DataFrame(summ)


def community_mixing(U: nx.Graph, part: dict) -> pd.DataFrame:
    rows = [(part.get(a), part.get(b), w) for a, b, w in U.edges(data="weight", default=1)]
    df = pd.DataFrame(rows, columns=["c1", "c2", "w"])
    df[["c1", "c2"]] = np.sort(df[["c1", "c2"]].to_numpy(), axis=1)
    return df.groupby(["c1", "c2"])["w"].sum().reset_index()


def cross_community_share(U: nx.Graph, part: dict) -> float:
    tot = ext = 0
    for a, b, w in U.edges(data="weight", default=1):
        tot += w
        ext += w if part.get(a) != part.get(b) else 0
    return ext / tot if tot else np.nan
