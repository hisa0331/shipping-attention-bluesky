"""Network stage: builds all networks and writes metrics to results/network/.

Private (contains DIDs):  data/processed/edges.parquet, node_table.parquet, *.graphml
Publishable (pseudonymised): results/network/*.csv, *.json
"""
from __future__ import annotations

import logging

import networkx as nx
import pandas as pd

from ..config import Config
from ..io import read_parquet, write_csv, write_json, write_parquet
from ..privacy import public_labels
from .bridging import bridging_table, community_mixing, cross_community_share, ei_index, mixing_matrix
from .build import (diffusion_network, interaction_edges, layer_overlap, multiplex, topic_cooccurrence,
                    undirected, user_topic_bipartite)
from .community import community_profiles, detect, leiden, louvain, modularity, modularity_null
from .diffusion import cascade_summary, cascades
from .metrics import graph_metrics, node_metrics

log = logging.getLogger("shipsense")


def load_inputs(cfg: Config) -> dict:
    p = cfg.path("processed", "posts_nlp.parquet")
    posts = read_parquet(p if p.exists() else cfg.path("processed", "posts.parquet"))
    if "topics" not in posts:
        posts["topics"] = [[] for _ in range(len(posts))]
    out = {"posts": posts, "users": read_parquet(cfg.path("processed", "users.parquet"))}
    for name in ("reposts", "quote_posts"):
        f = cfg.path("processed", f"{name}.parquet")
        out[name] = read_parquet(f) if f.exists() else None
    return out


def core_network_analysis(posts, users, reposts, quote_posts, cfg: Config, null_models: int = 0,
                          min_degree: int = 1, exclude_nodes: set | None = None) -> dict:
    """Aggregate user network -> node metrics, Leiden partition, global metrics.
    Reused by robustness and keyword-sensitivity analyses."""
    seed = cfg["project"]["seed"]
    n = cfg["network"]
    edges = interaction_edges(posts, reposts, quote_posts, n["remove_self_loops"])
    graphs = multiplex(edges, users, n["layers"])
    G = graphs["aggregate"]
    U = undirected(G)
    if exclude_nodes:
        U.remove_nodes_from(exclude_nodes)
    if min_degree > 1:
        U = nx.k_core(U, min_degree).copy()
    U.remove_nodes_from([c for comp in list(nx.connected_components(U)) if len(comp) < n["min_component_size"] for c in comp])
    G = G.subgraph(U.nodes).copy()
    nm = node_metrics(G, n["betweenness_exact_max_nodes"], n["betweenness_k"], seed)
    part, cmp, stab = detect(U, cfg["community"], seed) if U.number_of_edges() else ({}, pd.DataFrame(), {})
    gm = graph_metrics(G)
    if part:
        gm["modularity"] = modularity(U, part)
        gm["n_communities"] = len(set(part.values()))
        gm["cross_community_share"] = cross_community_share(U, part)
    gm["ei_domain"] = ei_index(G, "domain")[0]
    out = {"edges": edges, "graphs": graphs, "G": G, "U": U, "node_metrics": nm, "partition": part,
           "community_comparison": cmp, "stability": stab, "graph_metrics": gm}
    if null_models and part:
        out["modularity_null"] = modularity_null(U, gm["modularity"], null_models, seed, cfg["community"]["resolution"])
    return out


def run_network(cfg: Config, null_models: int = 20) -> dict:
    inp = load_inputs(cfg)
    posts, users = inp["posts"], inp["users"]
    res_dir = cfg.path("results", "network", mkdir=True)
    labels = public_labels(users, cfg)

    r = core_network_analysis(posts, users, inp["reposts"], inp["quote_posts"], cfg, null_models)
    G, U, part, nm = r["G"], r["U"], r["partition"], r["node_metrics"]
    write_parquet(r["edges"], cfg.path("processed", "edges.parquet"))

    # ---- multiplex layers
    layer_rows = [{"layer": l, **graph_metrics(g)} for l, g in r["graphs"].items()]
    write_csv(pd.DataFrame(layer_rows), res_dir / "layer_metrics.csv")
    write_csv(layer_overlap(r["graphs"]), res_dir / "layer_overlap.csv")

    # ---- node table (private) + public version
    comm = pd.Series(part, name="community")
    louv = pd.Series(louvain(U, cfg["community"]["resolution"], cfg["project"]["seed"]) if U.number_of_edges() else {},
                     name="community_louvain", dtype="Int64")
    nodes = (nm.set_index("did").join(comm).join(louv)
             .join(users.set_index("did")[["actor_type", "domain", "is_bot", "bot_score", "high_activity",
                                           "is_organization", "n_posts", "lang_main", "geo"]]))
    nodes.index.name = "did"
    nodes = nodes.reset_index()
    write_parquet(nodes, cfg.path("processed", "node_table.parquet"))
    pub = nodes.assign(label=nodes["did"].map(labels)).drop(columns=["did"])
    write_csv(pub.sort_values("pagerank", ascending=False), res_dir / "node_metrics_public.csv")

    # ---- communities
    write_csv(r["community_comparison"], res_dir / "community_algorithms.csv")
    prof = community_profiles(U, part, users, posts, nm, labels, cfg["community"]["min_community_size"])
    write_csv(prof, res_dir / "community_profiles.csv")
    write_csv(community_mixing(U, part), res_dir / "community_mixing.csv")

    # ---- cross-domain / bridging (RQ4)
    for v in G.nodes:  # attributes for mixing
        G.nodes[v].setdefault("domain", "unknown")
    write_csv(mixing_matrix(G).reset_index(), res_dir / "domain_mixing_matrix.csv")
    ei, ei_per = ei_index(G, "domain")
    write_csv(ei_per, res_dir / "domain_ei_index.csv")
    btab, bsum = bridging_table(U, users, part, nm, labels)
    write_csv(btab.drop(columns=["did"]).head(200), res_dir / "bridging_actors_top200.csv")
    write_parquet(btab, cfg.path("processed", "bridging_table.parquet"))
    write_csv(bsum, res_dir / "bridging_concentration.csv")

    # ---- topic networks (E, F)
    B, ut = user_topic_bipartite(posts)
    write_csv(ut.assign(label=ut["author_did"].map(labels)).drop(columns=["author_did"]), res_dir / "user_topic_edges_public.csv")
    TG, tco = topic_cooccurrence(posts)
    write_csv(tco, res_dir / "topic_cooccurrence.csv")
    tpart = leiden(TG, seed=cfg["project"]["seed"]) if TG.number_of_edges() else {}
    write_csv(pd.DataFrame({"topic": list(TG.nodes), "freq": [TG.nodes[t]["freq"] for t in TG.nodes],
                            "topic_community": [tpart.get(t) for t in TG.nodes]}), res_dir / "topic_nodes.csv")
    if "topic_groups" in posts:
        _, tgco = topic_cooccurrence(posts, col="topic_groups", min_count=1)
        write_csv(tgco, res_dir / "topic_group_cooccurrence.csv")
    nx.write_graphml(TG, res_dir / "topic_cooccurrence.graphml")

    # ---- diffusion (D)
    D = diffusion_network(posts, inp["reposts"], inp["quote_posts"])
    cas = cascades(D, posts)
    write_parquet(cas, cfg.path("processed", "cascades.parquet"))
    cs = cascade_summary(cas)

    # ---- aggregate graph for Gephi (private: node ids are DIDs)
    Gx = nx.relabel_nodes(G, {n: labels.get(n, n) for n in G.nodes}) if cfg["privacy"]["pseudonymize_individuals"] else G
    for v, d in Gx.nodes(data=True):
        for k in list(d):
            if d[k] is None:
                d[k] = ""
    for n_, c in part.items():
        lab = labels.get(n_, n_)
        if lab in Gx:
            Gx.nodes[lab]["community"] = int(c)
    nx.write_graphml(Gx, res_dir / "user_network_public.graphml")

    summary = {"graph_metrics": r["graph_metrics"], "leiden_stability": r["stability"],
               "modularity_null": r.get("modularity_null"), "ei_index_domain": ei,
               "cascades": cs, "topic_network": {"topics": TG.number_of_nodes(), "edges": TG.number_of_edges(),
                                                 "significant_edges": int(tco["significant"].sum()) if len(tco) else 0},
               "user_topic_bipartite": {"users": sum(1 for _, d in B.nodes(data=True) if d["bipartite"] == "user"),
                                        "edges": B.number_of_edges()},
               "config_fingerprint": cfg.fingerprint()}
    write_json(res_dir / "network_summary.json", summary)
    log.info("network: %s", r["graph_metrics"])
    return r
