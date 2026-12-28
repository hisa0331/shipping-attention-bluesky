"""Node-level and graph-level metrics (Section 12, Section 26)."""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

from .build import undirected

log = logging.getLogger("shipsense")


def betweenness(U: nx.Graph, exact_max: int = 5000, k: int = 1000, seed: int = 42) -> dict:
    """Unweighted betweenness on the undirected graph (bridging potential).
    Uses k-pivot sampling above `exact_max` nodes."""
    n = U.number_of_nodes()
    if n <= exact_max:
        return nx.betweenness_centrality(U, normalized=True)
    log.info("approximate betweenness with k=%d pivots (n=%d)", k, n)
    return nx.betweenness_centrality(U, k=min(k, n), normalized=True, seed=seed)


def eigenvector(U: nx.Graph) -> dict:
    """Eigenvector centrality within the largest connected component (0 elsewhere)."""
    out = dict.fromkeys(U.nodes, 0.0)
    if U.number_of_edges() == 0:
        return out
    lcc = U.subgraph(max(nx.connected_components(U), key=len))
    try:
        out.update(nx.eigenvector_centrality_numpy(lcc, weight="weight"))
    except Exception as e:  # pragma: no cover - numerical edge cases
        log.warning("eigenvector centrality failed: %s", e)
    return out


def node_metrics(G: nx.DiGraph, exact_max: int = 5000, k: int = 1000, seed: int = 42) -> pd.DataFrame:
    U = undirected(G)
    n = max(G.number_of_nodes() - 1, 1)
    df = pd.DataFrame({
        "in_degree": dict(G.in_degree()),
        "out_degree": dict(G.out_degree()),
        "in_strength": dict(G.in_degree(weight="weight")),
        "out_strength": dict(G.out_degree(weight="weight")),
    })
    df["degree"] = pd.Series(dict(U.degree()))
    df["degree_centrality"] = df["degree"] / n
    df["in_degree_centrality"] = df["in_degree"] / n
    df["out_degree_centrality"] = df["out_degree"] / n
    df["betweenness"] = pd.Series(betweenness(U, exact_max, k, seed))
    df["eigenvector"] = pd.Series(eigenvector(U))
    df["pagerank"] = pd.Series(nx.pagerank(G, weight="weight")) if G.number_of_edges() else 1 / max(len(G), 1)
    df.index.name = "did"
    return df.reset_index()


def freeman_centralization(U: nx.Graph) -> float:
    """Freeman degree centralization in [0,1] (1 = star)."""
    n = U.number_of_nodes()
    if n < 3:
        return np.nan
    deg = np.array([d for _, d in U.degree()])
    return float((deg.max() - deg).sum() / ((n - 1) * (n - 2)))


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def graph_metrics(G: nx.DiGraph, attr: str | None = "domain") -> dict:
    U = undirected(G)
    n, m = G.number_of_nodes(), G.number_of_edges()
    comps = list(nx.connected_components(U)) if n else []
    out = {
        "nodes": n, "edges": m, "interactions": int(sum(w for *_, w in G.edges(data="weight", default=1))),
        "density": nx.density(G) if n > 1 else np.nan,
        "reciprocity": nx.reciprocity(G) if m else np.nan,
        "components": len(comps),
        "largest_component_share": max(map(len, comps)) / n if comps else np.nan,
        "avg_clustering": nx.average_clustering(U) if n else np.nan,
        "degree_centralization": freeman_centralization(U),
        "indegree_gini": gini([d for _, d in G.in_degree()]),
        "degree_assortativity": _safe(lambda: nx.degree_assortativity_coefficient(U)),
    }
    if attr and n and any(attr in d for _, d in G.nodes(data=True)):
        for v in U.nodes:
            U.nodes[v].setdefault(attr, "unknown")
            if U.nodes[v][attr] is None:
                U.nodes[v][attr] = "unknown"
        out[f"{attr}_assortativity"] = _safe(lambda: nx.attribute_assortativity_coefficient(U, attr))
    return out


def _safe(f):
    try:
        v = f()
        return float(v) if v is not None and np.isfinite(v) else np.nan
    except Exception:
        return np.nan
