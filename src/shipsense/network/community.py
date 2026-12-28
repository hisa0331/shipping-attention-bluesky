"""Community detection (Section 13): Leiden (primary) vs Louvain, seed
stability, significance against a degree-preserving null, and community profiles."""
from __future__ import annotations

import logging
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

log = logging.getLogger("shipsense")


def _to_igraph(U: nx.Graph):
    import igraph as ig

    nodes = list(U.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[a], idx[b]) for a, b in U.edges])
    g.es["weight"] = [w for *_, w in U.edges(data="weight", default=1)]
    return g, nodes


def leiden(U: nx.Graph, resolution: float = 1.0, seed: int = 42) -> dict:
    import leidenalg as la

    g, nodes = _to_igraph(U)
    if resolution == 1.0:
        part = la.find_partition(g, la.ModularityVertexPartition, weights="weight", n_iterations=-1, seed=seed)
    else:
        part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                                 resolution_parameter=resolution, n_iterations=-1, seed=seed)
    return {nodes[i]: c for i, c in enumerate(part.membership)}


def louvain(U: nx.Graph, resolution: float = 1.0, seed: int = 42) -> dict:
    comms = nx.community.louvain_communities(U, weight="weight", resolution=resolution, seed=seed)
    return {n: i for i, c in enumerate(sorted(comms, key=len, reverse=True)) for n in c}


def relabel_by_size(part: dict) -> dict:
    sizes = pd.Series(part).value_counts()
    order = {c: i for i, c in enumerate(sizes.index)}
    return {n: order[c] for n, c in part.items()}


def modularity(U: nx.Graph, part: dict) -> float:
    groups = pd.Series(part).groupby(pd.Series(part)).groups
    return nx.community.modularity(U, [set(v) for v in groups.values()], weight="weight")


def compare_partitions(a: dict, b: dict) -> dict:
    common = sorted(set(a) & set(b))
    la, lb = [a[n] for n in common], [b[n] for n in common]
    return {"nmi": normalized_mutual_info_score(la, lb), "ari": adjusted_rand_score(la, lb), "n_common": len(common)}


def detect(U: nx.Graph, cfg_comm: dict, seed: int = 42) -> tuple[dict, pd.DataFrame, dict]:
    """Run Leiden and Louvain; return (primary partition, comparison table, stability stats)."""
    parts = {"leiden": relabel_by_size(leiden(U, cfg_comm["resolution"], seed)),
             "louvain": relabel_by_size(louvain(U, cfg_comm["resolution"], seed))}
    rows = [{"algorithm": k, "n_communities": len(set(p.values())), "modularity": modularity(U, p),
             "largest_share": pd.Series(p).value_counts().iloc[0] / len(p)} for k, p in parts.items()]
    cmp = pd.DataFrame(rows)
    ab = compare_partitions(parts["leiden"], parts["louvain"])
    cmp["nmi_leiden_vs_louvain"], cmp["ari_leiden_vs_louvain"] = ab["nmi"], ab["ari"]

    # seed stability of Leiden
    runs = [leiden(U, cfg_comm["resolution"], seed + i) for i in range(cfg_comm["n_seeds"])]
    nmis = [compare_partitions(x, y)["nmi"] for x, y in combinations(runs, 2)]
    stab = {"leiden_seed_runs": len(runs), "mean_pairwise_nmi": float(np.mean(nmis)) if nmis else np.nan,
            "min_pairwise_nmi": float(np.min(nmis)) if nmis else np.nan,
            "modularity_mean": float(np.mean([modularity(U, r) for r in runs])),
            "modularity_sd": float(np.std([modularity(U, r) for r in runs]))}
    return parts[cfg_comm["primary"]], cmp, stab


def modularity_null(U: nx.Graph, observed_q: float, n: int = 20, seed: int = 42, resolution: float = 1.0) -> dict:
    """Leiden modularity on degree-preserving rewired graphs (configuration null).
    z = (Q_obs - mean Q_null) / sd Q_null."""
    rng = np.random.default_rng(seed)
    qs = []
    m = U.number_of_edges()
    for i in range(n):
        R = nx.Graph(U)
        if m >= 4:
            try:
                nx.double_edge_swap(R, nswap=m * 2, max_tries=m * 20, seed=int(rng.integers(1e9)))
            except nx.NetworkXException:
                pass
        for a, b in R.edges:
            R[a][b].setdefault("weight", 1)
        qs.append(modularity(R, leiden(R, resolution, seed + i)))
    qs = np.array(qs)
    sd = qs.std(ddof=1) if len(qs) > 1 else np.nan
    return {"q_observed": observed_q, "q_null_mean": float(qs.mean()), "q_null_sd": float(sd),
            "z": float((observed_q - qs.mean()) / sd) if sd and sd > 0 else np.nan,
            "p_empirical": float((np.sum(qs >= observed_q) + 1) / (len(qs) + 1)), "n_null": n}


def community_profiles(U: nx.Graph, part: dict, users: pd.DataFrame, posts: pd.DataFrame,
                       node_metrics: pd.DataFrame, labels: pd.Series, min_size: int = 5,
                       top_n: int = 5) -> pd.DataFrame:
    """Size, density, conductance, dominant actor types/domains, topics (by lift),
    language, geography and top actors (public labels) for each community."""
    s = pd.Series(part, name="community")
    u = users.set_index("did").join(s, how="inner")
    nm = node_metrics.set_index("did")
    long_topics = posts[["author_did", "topics"]].explode("topics").dropna().reset_index(drop=True)
    long_topics["community"] = long_topics["author_did"].map(s)
    base = long_topics["topics"].value_counts(normalize=True)
    rows = []
    for c, members in s.groupby(s).groups.items():
        members = set(members)
        if len(members) < min_size:
            continue
        sub = U.subgraph(members)
        cut = nx.cut_size(U, members, weight="weight")
        vol = sum(d for _, d in U.degree(members, weight="weight"))
        uc = u.loc[u.index.isin(members)]
        tc = long_topics[long_topics["community"] == c]["topics"].value_counts(normalize=True)
        lift = (tc / base.reindex(tc.index)).sort_values(ascending=False)
        lift = lift[tc.reindex(lift.index) >= 0.02]
        top = nm.loc[nm.index.isin(members), "pagerank"].nlargest(top_n)
        rows.append({
            "community": c, "size": len(members), "density": nx.density(sub),
            "internal_edges": sub.number_of_edges(),
            "conductance": cut / min(vol, 2 * U.size(weight="weight") - vol) if vol else np.nan,
            "n_posts": int(posts["author_did"].isin(members).sum()),
            "actor_types": _shares(uc["actor_type"]), "domains": _shares(uc["domain"]),
            "dominant_domain": uc["domain"].mode().iat[0] if len(uc) else None,
            "top_topics_by_lift": ", ".join(f"{t} ({v:.1f})" for t, v in lift.head(6).items()),
            "top_topics_by_share": ", ".join(f"{t} ({v:.0%})" for t, v in tc.head(6).items()),
            "language": _shares(uc["lang_main"].dropna()),
            "geo": _shares(uc["geo"].dropna()),
            "bot_share": float(uc["is_bot"].mean()) if len(uc) else np.nan,
            "top_actors": "; ".join(f"{labels.get(d, d)}" for d in top.index),
        })
    return pd.DataFrame(rows)


def _shares(s: pd.Series, k: int = 4) -> str:
    if not len(s):
        return ""
    v = s.value_counts(normalize=True).head(k)
    return ", ".join(f"{a} {b:.0%}" for a, b in v.items())
