"""Construction of the multiplex user network (A–C + repost layer), the post-level
diffusion network (D), the user–topic bipartite network (E) and the topic
co-occurrence network (F).  (Section 11)"""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

EDGE_COLUMNS = ["src", "dst", "layer", "post_uri", "timestamp"]


# ---------------------------------------------------------------- user layers
def interaction_edges(posts: pd.DataFrame, reposts: pd.DataFrame | None = None,
                      quote_posts: pd.DataFrame | None = None, drop_self: bool = True,
                      likes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long edge list; one row per interaction. Direction: actor -> target
    (A mentions B, A replies to B, A quotes B, A reposts B)."""
    parts = []
    m = posts[["author_did", "mention_dids", "uri", "timestamp"]].explode("mention_dids").dropna(subset=["mention_dids"]).reset_index(drop=True)
    parts.append(pd.DataFrame({"src": m["author_did"], "dst": m["mention_dids"], "layer": "mention",
                               "post_uri": m["uri"], "timestamp": m["timestamp"]}))
    r = posts.dropna(subset=["reply_parent_did"])
    parts.append(pd.DataFrame({"src": r["author_did"], "dst": r["reply_parent_did"], "layer": "reply",
                               "post_uri": r["uri"], "timestamp": r["timestamp"]}))
    q = posts.dropna(subset=["quote_did"])
    parts.append(pd.DataFrame({"src": q["author_did"], "dst": q["quote_did"], "layer": "quote",
                               "post_uri": q["uri"], "timestamp": q["timestamp"]}))
    if quote_posts is not None and len(quote_posts):
        qp = quote_posts[quote_posts["quote_uri"].isin(posts["uri"]) & ~quote_posts["uri"].isin(posts["uri"])]
        ts = pd.to_datetime(qp["created_at"], utc=True, errors="coerce", format="ISO8601")
        parts.append(pd.DataFrame({"src": qp["author_did"], "dst": qp["quote_did"], "layer": "quote",
                                   "post_uri": qp["uri"], "timestamp": ts}))
    if reposts is not None and len(reposts):
        rp = reposts.merge(posts[["uri", "author_did", "timestamp"]], left_on="subject_uri", right_on="uri")
        # getRepostedBy has no timestamps: fall back to the time of the reposted post
        t = rp["repost_time"].fillna(rp["timestamp"]) if "repost_time" in rp else rp["timestamp"]
        parts.append(pd.DataFrame({"src": rp["reposter_did"], "dst": rp["author_did"], "layer": "repost",
                                   "post_uri": rp["subject_uri"], "timestamp": t}))
    if likes is not None and len(likes):
        lk = likes.merge(posts[["uri", "author_did", "timestamp"]], left_on="subject_uri", right_on="uri")
        parts.append(pd.DataFrame({"src": lk["liker_did"], "dst": lk["author_did"], "layer": "like",
                                   "post_uri": lk["subject_uri"], "timestamp": lk["like_time"].fillna(lk["timestamp"])}))
    e = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
        else pd.DataFrame(columns=EDGE_COLUMNS)
    if drop_self:
        e = e[e["src"] != e["dst"]]
    return e.reset_index(drop=True)


def to_digraph(edges: pd.DataFrame, nodes: pd.DataFrame | None = None, layer: str | None = None,
               isolates: pd.Index | None = None) -> nx.DiGraph:
    """Weighted DiGraph (weight = number of interactions). Per-layer weights are
    stored as edge attributes w_<layer>."""
    e = edges if layer is None else edges[edges["layer"] == layer]
    G = nx.DiGraph()
    if isolates is not None:
        G.add_nodes_from(isolates)
    if len(e):
        w = e.groupby(["src", "dst", "layer"]).size().unstack(fill_value=0)
        tot = w.sum(axis=1)
        for (s, d), row in w.iterrows():
            G.add_edge(s, d, weight=int(tot[(s, d)]), **{f"w_{k}": int(v) for k, v in row.items() if v})
    if nodes is not None:
        attrs = nodes.set_index("did")
        cols = [c for c in ("actor_type", "domain", "is_bot", "lang_main", "geo", "n_posts") if c in attrs]
        for n in G.nodes:
            if n in attrs.index:
                G.nodes[n].update({c: _py(attrs.at[n, c]) for c in cols})
    return G


def _py(v):
    if isinstance(v, (np.generic,)):
        return v.item()
    if v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def multiplex(edges: pd.DataFrame, nodes: pd.DataFrame | None, layers: list[str]) -> dict[str, nx.DiGraph]:
    g = {l: to_digraph(edges, nodes, l) for l in layers}
    g["aggregate"] = to_digraph(edges[edges["layer"].isin(layers)], nodes)
    return g


def layer_overlap(graphs: dict[str, nx.DiGraph]) -> pd.DataFrame:
    """Multiplex descriptives: edge Jaccard and node overlap between layers."""
    layers = [l for l in graphs if l != "aggregate"]
    rows = []
    for a, b in combinations(layers, 2):
        ea = {frozenset(e) for e in graphs[a].edges}
        eb = {frozenset(e) for e in graphs[b].edges}
        na, nb = set(graphs[a]), set(graphs[b])
        rows.append({"layer_a": a, "layer_b": b,
                     "edge_jaccard": len(ea & eb) / len(ea | eb) if ea | eb else np.nan,
                     "node_jaccard": len(na & nb) / len(na | nb) if na | nb else np.nan})
    return pd.DataFrame(rows)


def undirected(G: nx.DiGraph) -> nx.Graph:
    U = nx.Graph()
    U.add_nodes_from(G.nodes(data=True))
    for s, d, w in G.edges(data="weight", default=1):
        if U.has_edge(s, d):
            U[s][d]["weight"] += w
        else:
            U.add_edge(s, d, weight=w)
    return U


# ------------------------------------------------------- diffusion network D
def diffusion_network(posts: pd.DataFrame, reposts: pd.DataFrame | None = None,
                      quote_posts: pd.DataFrame | None = None) -> nx.DiGraph:
    """Post-level DAG. Edge parent -> child for replies and quotes; reposts are
    added as leaf nodes 'repost:<did>:<uri>'. Edges point in the direction of
    information flow (from the original to the reacting post)."""
    D = nx.DiGraph()
    allp = posts
    if quote_posts is not None and len(quote_posts):
        qp = quote_posts[~quote_posts["uri"].isin(posts["uri"])].copy()
        qp["timestamp"] = pd.to_datetime(qp["created_at"], utc=True, errors="coerce", format="ISO8601")
        allp = pd.concat([posts, qp], ignore_index=True)
    for r in allp[["uri", "author_did", "timestamp"]].itertuples(index=False):
        D.add_node(r.uri, author=r.author_did, timestamp=r.timestamp, kind="post")
    for r in allp[["uri", "reply_parent", "quote_uri"]].itertuples(index=False):
        if isinstance(r.reply_parent, str) and r.reply_parent in D:
            D.add_edge(r.reply_parent, r.uri, kind="reply")
        if isinstance(r.quote_uri, str) and r.quote_uri in D:
            D.add_edge(r.quote_uri, r.uri, kind="quote")
    if reposts is not None and len(reposts):
        for r in reposts.itertuples(index=False):
            if r.subject_uri in D:
                node = f"repost:{r.reposter_did}:{r.subject_uri}"
                D.add_node(node, author=r.reposter_did, kind="repost")
                D.add_edge(r.subject_uri, node, kind="repost")
    return D


# ------------------------------------------------ topic networks E and F
def user_topic_bipartite(posts: pd.DataFrame, col: str = "topics") -> tuple[nx.Graph, pd.DataFrame]:
    long = posts[["author_did", col]].explode(col).dropna(subset=[col]).reset_index(drop=True)
    w = long.groupby(["author_did", col]).size().rename("weight").reset_index()
    B = nx.Graph()
    B.add_nodes_from(w["author_did"].unique(), bipartite="user")
    B.add_nodes_from(w[col].unique(), bipartite="topic")
    B.add_weighted_edges_from(w.itertuples(index=False, name=None))
    return B, w.rename(columns={col: "topic"})


def topic_cooccurrence(posts: pd.DataFrame, col: str = "topics", min_count: int = 3,
                       alpha: float = 0.01) -> tuple[nx.Graph, pd.DataFrame]:
    """Co-occurrence of topics within posts, with association measures:
    lift = P(a,b)/(P(a)P(b)), Jaccard, and a one-sided hypergeometric test
    (Bonferroni-corrected) used to extract a significant backbone."""
    from scipy.stats import hypergeom

    sets = [sorted(set(t)) for t in posts[col] if isinstance(t, list)]
    N = len(sets)
    freq = pd.Series([t for s in sets for t in s]).value_counts()
    pairs = pd.Series([p for s in sets for p in combinations(s, 2)]).value_counts()
    rows = []
    n_tests = max(len(pairs), 1)
    for (a, b), c in pairs.items():
        if c < min_count:
            continue
        na, nb = freq[a], freq[b]
        p = hypergeom.sf(c - 1, N, na, nb)
        rows.append({"topic_a": a, "topic_b": b, "count": int(c),
                     "jaccard": c / (na + nb - c), "lift": c * N / (na * nb),
                     "p_value": p, "p_bonferroni": min(1.0, p * n_tests)})
    df = pd.DataFrame(rows, columns=["topic_a", "topic_b", "count", "jaccard", "lift", "p_value", "p_bonferroni"])
    df["significant"] = df["p_bonferroni"] < alpha
    G = nx.Graph()
    for t, f in freq.items():
        G.add_node(t, freq=int(f), share=f / N if N else 0)
    for r in df.itertuples(index=False):
        G.add_edge(r.topic_a, r.topic_b, weight=r.count, lift=r.lift, jaccard=r.jaccard,
                   significant=bool(r.significant))
    return G, df
