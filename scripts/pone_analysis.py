"""Main analyses of the paper, following the design of
Quelle & Bovet (2025, PLOS ONE 20(2): e0318034), applied to the
shipping-emission discourse on Bluesky and summarised per calendar year.

  1. activity        weekly active accounts per action (new vs existing), per-year totals
  2. distributions   heavy-tailed engagement distributions, moments and power-law exponents
  3. networks        yearly structure of the like / repost / reply / quote layers
  4. topics          BERTopic (English posts): largest topics per year by posts and by likes
  5. domains         shared domains, news-source bias and factual reporting (Baly et al. 2020)
                     and domain quality (Lin et al. 2023), per year
  6. neighbourhood   user score vs mean score of network neighbours (news bias, issue focus)
Outputs: results/pone/*
    python scripts/pone_analysis.py [section ...]
"""
from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shipsense.config import load_config  # noqa: E402
from shipsense.io import read_parquet, write_csv, write_json  # noqa: E402
from shipsense.network.build import interaction_edges, undirected  # noqa: E402
from shipsense.network.community import leiden  # noqa: E402
from shipsense.nlp.topics import tag_posts  # noqa: E402
from shipsense.preprocessing.filtering import analysis_text  # noqa: E402
from shipsense.preprocessing.parse import domain_of  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("pone")
cfg = load_config()
OUT = cfg.path("results", "pone", mkdir=True)
OUT.mkdir(parents=True, exist_ok=True)
SEED = cfg["project"]["seed"]
LAYERS = ["like", "repost", "reply", "quote"]
YEARS = [2023, 2024, 2025, 2026]


# ------------------------------------------------------------------ loading
def load() -> dict:
    d = {"posts": read_parquet(cfg.path("processed", "posts.parquet"))}
    for name in ("reposts", "likes", "quote_posts", "users", "profiles"):
        p = cfg.path("processed", f"{name}.parquet")
        d[name] = read_parquet(p) if p.exists() else None
    posts = d["posts"]
    posts["year"] = posts["timestamp"].dt.year
    if d["quote_posts"] is not None:
        q = d["quote_posts"]
        q["timestamp"] = pd.to_datetime(q["created_at"], utc=True, errors="coerce", format="ISO8601")
    return d


def actions(d: dict) -> pd.DataFrame:
    """Long table (action, actor, time) of every observed action."""
    p = d["posts"]
    parts = [pd.DataFrame({"action": "post", "actor": p["author_did"], "time": p["timestamp"]}),
             pd.DataFrame({"action": "reply", "actor": p.loc[p["reply_parent"].notna(), "author_did"],
                           "time": p.loc[p["reply_parent"].notna(), "timestamp"]})]
    q = p[p["quote_uri"].notna()][["author_did", "timestamp"]]
    if d["quote_posts"] is not None:
        qp = d["quote_posts"]
        qp = qp[qp["quote_uri"].isin(p["uri"]) & ~qp["uri"].isin(p["uri"])][["author_did", "timestamp"]]
        q = pd.concat([q, qp])
    parts.append(pd.DataFrame({"action": "quote", "actor": q["author_did"], "time": q["timestamp"]}))
    if d["reposts"] is not None:
        r = d["reposts"].merge(p[["uri", "timestamp"]], left_on="subject_uri", right_on="uri")
        parts.append(pd.DataFrame({"action": "repost", "actor": r["reposter_did"], "time": r["timestamp"]}))
    if d["likes"] is not None:
        lk = d["likes"][d["likes"]["subject_uri"].isin(p["uri"])]
        parts.append(pd.DataFrame({"action": "like", "actor": lk["liker_did"], "time": lk["like_time"]}))
    a = pd.concat(parts, ignore_index=True).dropna()
    a["time"] = pd.to_datetime(a["time"], utc=True)
    return a


# ------------------------------------------------------------------ 1. activity
def activity(d: dict) -> dict:
    a = actions(d)
    a["week"] = a["time"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time
    a = a.sort_values("time")
    a["first"] = ~a.duplicated(["action", "actor"])
    wk = (a.groupby(["action", "week"])
            .agg(active=("actor", "nunique"), new=("first", "sum"), n_actions=("actor", "size")).reset_index())
    wk["existing"] = wk["active"] - wk["new"]
    write_csv(wk, OUT / "activity_weekly.csv")
    a["year"] = a["time"].dt.year
    yr = (a.groupby(["action", "year"])
            .agg(actions=("actor", "size"), unique_accounts=("actor", "nunique"), new_accounts=("first", "sum"))
            .reset_index())
    write_csv(yr, OUT / "activity_yearly.csv")
    tot = a.groupby("action").agg(rows=("actor", "size"), unique_users=("actor", "nunique")).reset_index()
    write_csv(tot, OUT / "activity_totals.csv")

    # days with the largest number of accounts posting for the first time (for annotation)
    p = a[a["action"] == "post"].copy()
    p["day"] = p["time"].dt.tz_convert(None).dt.floor("D")
    dd = p.groupby("day").agg(active=("actor", "nunique"), new=("first", "sum"))
    dd["existing"] = dd["active"] - dd["new"]
    top = dd.sort_values("new", ascending=False).head(12).reset_index()
    posts = d["posts"].assign(day=d["posts"]["timestamp"].dt.tz_convert(None).dt.floor("D"))
    rows = []
    for r in top.itertuples():
        pp = posts[posts["day"] == r.day].sort_values("repost_count", ascending=False)
        titles = [t for t in pp["link_title"].dropna().head(5)]
        rows.append({"day": r.day.date(), "new_authors": int(r.new), "active_authors": int(r.active),
                     "posts": len(pp), "top_link_titles": " || ".join(titles)[:600],
                     "top_domains": ", ".join(f"{k} ({v})" for k, v in
                                              Counter(x for ds in pp["url_domains"] for x in ds).most_common(5))})
    write_csv(pd.DataFrame(rows), OUT / "activity_peak_days.csv")
    return {"actions": tot.to_dict("records")}


# ------------------------------------------------------------------ 2. distributions
def powerlaw_alpha(x: np.ndarray, kmin: int = 5) -> float:
    """MLE of the power-law exponent (Clauset et al.), as in Quelle & Bovet (2025):
    alpha = 1 + n [sum ln(k_i / k_min)]^{-1} over k_i >= k_min."""
    k = x[x >= kmin].astype(float)
    return float(1 + len(k) / np.log(k / kmin).sum()) if len(k) > 1 and np.log(k / kmin).sum() > 0 else np.nan


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[x >= 1]  # as in the reference: entities with at least one interaction
    if len(x) < 3:
        return {}
    return {"n": len(x), "mu": x.mean(), "sigma": x.std(ddof=1), "gamma": stats.skew(x),
            "beta": stats.kurtosis(x, fisher=False), "m": x.min(), "M": x.max(),
            "mu_over_M_x1e3": 1e3 * x.mean() / x.max(), "alpha": powerlaw_alpha(x)}


def distributions(d: dict) -> None:
    p, a = d["posts"], actions(d)
    series = {
        "reposts_per_post": p["repost_count"].astype(float), "likes_per_post": p["like_count"].astype(float),
        "quotes_per_post": p["quote_count"].astype(float), "replies_per_post": p["reply_count"].astype(float),
        "posts_per_user": p.groupby("author_did").size(),
        "likes_given_per_user": a[a["action"] == "like"].groupby("actor").size(),
        "reposts_made_per_user": a[a["action"] == "repost"].groupby("actor").size(),
    }
    if d["profiles"] is not None:
        prof = d["profiles"].set_index("did")
        series["followers_of_authors"] = prof.loc[prof.index.intersection(p["author_did"].unique()),
                                                  "followers_count"].astype(float)
    rows = [{"distribution": k, **describe(v.dropna().to_numpy())} for k, v in series.items()]
    write_csv(pd.DataFrame(rows), OUT / "distributions_overall.csv")
    # per year (post-level metrics by post year; user-level by activity year)
    yrows = []
    for y in YEARS:
        py = p[p["year"] == y]
        ay = a[a["time"].dt.year == y]
        s = {"reposts_per_post": py["repost_count"].astype(float), "likes_per_post": py["like_count"].astype(float),
             "quotes_per_post": py["quote_count"].astype(float), "replies_per_post": py["reply_count"].astype(float),
             "posts_per_user": py.groupby("author_did").size(),
             "likes_given_per_user": ay[ay["action"] == "like"].groupby("actor").size(),
             "reposts_made_per_user": ay[ay["action"] == "repost"].groupby("actor").size()}
        for k, v in s.items():
            yrows.append({"year": y, "distribution": k, **describe(v.dropna().to_numpy())})
    write_csv(pd.DataFrame(yrows), OUT / "distributions_yearly.csv")
    # frequency tables for the log-log plots
    freq = []
    for k, v in series.items():
        c = v.dropna().astype(int)
        c = c[c >= 1].value_counts().sort_index()
        freq += [{"distribution": k, "value": int(i), "count": int(n)} for i, n in c.items()]
    write_csv(pd.DataFrame(freq), OUT / "distributions_freq.csv")


# ------------------------------------------------------------------ 3. networks
def layer_graph(e: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_edges_from(e[["src", "dst"]].drop_duplicates().itertuples(index=False, name=None))
    return G


def normalized_clustering(G: nx.DiGraph, n_rand: int = 3) -> tuple[float, float, float]:
    """Average directed clustering (Fagiolo) and its ratio to directed configuration
    models with the same in- and out-degree sequences (multi-edges collapsed,
    self-loops removed)."""
    if G.number_of_edges() == 0:
        return np.nan, np.nan, np.nan
    c = nx.average_clustering(G)
    ind = [d for _, d in G.in_degree()]
    outd = [d for _, d in G.out_degree()]
    rs = []
    for i in range(n_rand):
        R = nx.DiGraph(nx.directed_configuration_model(ind, outd, seed=SEED + i))
        R.remove_edges_from(nx.selfloop_edges(R))
        rs.append(nx.average_clustering(R))
    cr = float(np.mean(rs))
    return c, cr, (c / cr if cr > 0 else np.nan)


def avg_shortest_path(G: nx.DiGraph, n_sources: int = 300) -> float:
    """Mean distance on the largest connected component of the undirected graph,
    estimated from BFS trees of randomly sampled source nodes."""
    if G.number_of_edges() == 0:
        return np.nan
    U = G.to_undirected()
    lcc = U.subgraph(max(nx.connected_components(U), key=len))
    nodes = list(lcc)
    rng = np.random.default_rng(SEED)
    src = rng.choice(nodes, min(n_sources, len(nodes)), replace=False)
    dist = []
    for s in src:
        dist += [v for k, v in nx.single_source_shortest_path_length(lcc, s).items() if k != s]
    return float(np.mean(dist)) if dist else np.nan


def networks(d: dict) -> None:
    e = interaction_edges(d["posts"], d["reposts"], d["quote_posts"], True, likes=d["likes"])
    e = e[e["layer"].isin(LAYERS)].dropna(subset=["timestamp"])
    e["timestamp"] = pd.to_datetime(e["timestamp"], utc=True)
    e["year"] = e["timestamp"].dt.year
    e["month"] = e["timestamp"].dt.tz_convert(None).dt.to_period("M").dt.start_time
    e.to_parquet(cfg.path("processed", "edges_pone.parquet"), index=False)
    # monthly series (Fig. 4 analogue)
    mrows = []
    for (layer, m), g in e.groupby(["layer", "month"]):
        nodes = pd.unique(pd.concat([g["src"], g["dst"]]))
        mrows.append({"layer": layer, "month": m, "nodes": len(nodes), "interactions": len(g),
                      "unique_edges": len(g[["src", "dst"]].drop_duplicates()),
                      "interactions_per_node": len(g) / len(nodes)})
    write_csv(pd.DataFrame(mrows), OUT / "network_monthly.csv")
    # yearly structure (Fig. 5 analogue)
    yrows = []
    for layer in LAYERS:
        for y in YEARS:
            g = e[(e["layer"] == layer) & (e["year"] == y)]
            G = layer_graph(g)
            n, m = G.number_of_nodes(), G.number_of_edges()
            c, cr, cn = normalized_clustering(G)
            yrows.append({"layer": layer, "year": y, "nodes": n, "unique_edges": m, "interactions": len(g),
                          "interactions_per_node": len(g) / n if n else np.nan,
                          "density": m / (n * (n - 1)) if n > 1 else np.nan,
                          "clustering": c, "clustering_random": cr, "clustering_normalized": cn,
                          "reciprocity": nx.reciprocity(G) if m else np.nan,
                          "lcc_share": (max(map(len, nx.weakly_connected_components(G))) / n) if n else np.nan,
                          "avg_shortest_path": avg_shortest_path(G)})
            log.info("network %s %s: n=%d m=%d", layer, y, n, m)
    write_csv(pd.DataFrame(yrows), OUT / "network_yearly.csv")


# ------------------------------------------------------------------ 4. topics
def topics(d: dict) -> None:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    p = d["posts"]
    kw = cfg.keywords()
    text = analysis_text(p, True)
    p = tag_posts(p, text, kw)  # dictionary topics (all posts)
    en = p[p["lang"] == "en"].copy()
    docs = [re.sub(r"https?://\S+|www\.\S+|@\S+", "", t).strip() for t in analysis_text(en, True)]
    keep = [i for i, t in enumerate(docs) if len(t) >= 20]
    en, docs = en.iloc[keep], [docs[i] for i in keep]
    emb_model = SentenceTransformer(cfg["nlp"]["bertopic"]["embedding_model"])
    emb = emb_model.encode(docs, batch_size=64, show_progress_bar=False)
    model = BERTopic(embedding_model=emb_model,
                     umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
                     hdbscan_model=HDBSCAN(min_cluster_size=30, metric="euclidean", cluster_selection_method="eom",
                                           prediction_data=True),
                     vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3))
    t, _ = model.fit_transform(docs, emb)
    en["topic"] = t
    info = model.get_topic_info()
    info["terms"] = info["Topic"].map(lambda k: ", ".join(w for w, _ in (model.get_topic(k) or [])[:5]))
    write_csv(info[["Topic", "Count", "terms"]], OUT / "bertopic_info.csv")
    rows = []
    for y in YEARS:
        g = en[(en["year"] == y) & (en["topic"] >= 0)]
        by_n = g.groupby("topic").size().sort_values(ascending=False).head(10)
        by_l = g.groupby("topic")["like_count"].sum().sort_values(ascending=False).head(10)
        for rank, ((tn, n), (tl, l)) in enumerate(zip(by_n.items(), by_l.items()), 1):
            rows.append({"year": y, "rank": rank, "topic_by_posts": tn, "terms_by_posts": info.set_index("Topic").at[tn, "terms"],
                         "posts": int(n), "topic_by_likes": tl,
                         "terms_by_likes": info.set_index("Topic").at[tl, "terms"], "likes": int(l)})
    write_csv(pd.DataFrame(rows), OUT / "topics_top_by_year.csv")
    en[["uri", "topic"]].to_parquet(cfg.path("processed", "post_bertopic.parquet"), index=False)
    model.save(str(OUT / "bertopic_model"), serialization="safetensors", save_ctfidf=True)
    write_json(OUT / "bertopic_summary.json", {"docs": len(docs), "topics": int((info["Topic"] >= 0).sum()),
                                               "outliers": int((en["topic"] == -1).sum())})

    # dictionary topics: co-occurrence communities -> issue clusters, monthly shares (Fig. 9 analogue)
    from shipsense.network.build import topic_cooccurrence
    TG, co = topic_cooccurrence(p)
    part = leiden(TG, seed=SEED)
    write_csv(pd.DataFrame({"topic": list(part), "cluster": list(part.values()),
                            "freq": [TG.nodes[t]["freq"] for t in part]}), OUT / "topic_clusters.csv")
    write_csv(co, OUT / "topic_cooccurrence.csv")
    cl = pd.Series(part)
    p["clusters"] = p["topics"].map(lambda ts: sorted({int(cl[t]) for t in ts if t in cl.index}))
    p["month"] = p["timestamp"].dt.tz_convert(None).dt.to_period("M").dt.start_time
    long = p[["month", "year", "clusters"]].explode("clusters").dropna()
    write_csv(long.groupby(["month", "clusters"]).size().rename("posts").reset_index(), OUT / "clusters_monthly.csv")
    write_csv(long.groupby(["year", "clusters"]).size().rename("posts").reset_index(), OUT / "clusters_yearly.csv")
    p[["uri", "author_did", "year", "topics", "clusters"]].to_parquet(cfg.path("processed", "post_topics_pone.parquet"),
                                                                       index=False)


# ------------------------------------------------------------------ 5. domains
SHORTENERS = {"bit.ly", "buff.ly", "dlvr.it", "ift.tt", "trib.al", "ow.ly", "t.co", "tinyurl.com", "reut.rs", "aje.io",
              "flip.it", "lnkd.in", "shorturl.at", "tiny.cc", "is.gd", "wp.me", "goo.gl", "apple.news", "cnn.it",
              "nyti.ms", "wapo.st", "bbc.in", "on.ft.com", "econ.st", "trib.al", "fal.cn", "shorturl.gg", "rb.gy",
              "zpr.io", "nature.ly", "politi.co", "ab.co", "abc7.la", "hubs.ly", "spoti.fi", "youtu.be"}


def expand_urls(urls: list[str]) -> dict:
    cache_p = cfg.path("processed", "url_expansions.json")
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    todo = [u for u in dict.fromkeys(urls) if u not in cache and domain_of(u) in SHORTENERS - {"youtu.be"}]
    import requests

    def one(u):
        try:
            r = requests.head(u, allow_redirects=True, timeout=10,
                              headers={"User-Agent": "shipsense-research/0.1 (academic research)"})
            return u, r.url
        except Exception:
            return u, None
    with ThreadPoolExecutor(8) as ex:
        for u, v in ex.map(one, todo):
            cache[u] = v
    cache_p.write_text(json.dumps(cache))
    log.info("expanded %d short URLs (%d cached)", len(todo), len(cache))
    return cache


def domains(d: dict, auto_threshold: int = 100) -> None:
    p = d["posts"]
    long = p[["uri", "author_did", "year", "external_urls"]].explode("external_urls").dropna(subset=["external_urls"])
    cache = expand_urls(long["external_urls"].tolist())
    long["url"] = long["external_urls"].map(lambda u: cache.get(u) or u)
    long["domain"] = long["url"].map(domain_of)
    long["domain"] = long["domain"].map(lambda x: x[2:] if isinstance(x, str) and x.startswith("m.") else x)
    long = long.dropna(subset=["domain"]).drop_duplicates(["uri", "domain"])
    # accounts sharing very many URLs are mostly automated feeds (reference: > 10,000 URLs)
    per_acc = long.groupby("author_did").size()
    auto = set(per_acc[per_acc > auto_threshold].index)
    users = d["users"].set_index("did") if d["users"] is not None else None
    if users is not None and "is_bot" in users:
        auto |= set(users.index[users["is_bot"]])
    long["automated"] = long["author_did"].isin(auto)
    baly = pd.read_csv(ROOT / "data" / "external" / "baly.tsv", sep="\t")
    baly["domain"] = baly["source_url_normalized"].str.replace(r"^www\.", "", regex=True)
    bmap = baly.set_index("domain")[["bias", "fact"]]
    lin = pd.read_csv(ROOT / "data" / "external" / "lin.csv").set_index("domain")["pc1"]

    def match(dom: str, idx) -> str | None:
        parts = dom.split(".")
        for i in range(len(parts) - 1):
            c = ".".join(parts[i:])
            if c in idx:
                return c
        return None
    long["baly"] = long["domain"].map(lambda x: match(x, bmap.index))
    long["bias"] = long["baly"].map(bmap["bias"])
    long["fact"] = long["baly"].map(bmap["fact"])
    long["lin"] = long["domain"].map(lambda x: match(x, lin.index)).map(lin)
    long.to_parquet(cfg.path("processed", "links_pone.parquet"), index=False)
    ok = long[~long["automated"]]
    summ = {"links_total": len(long), "links_excl_automated": len(ok), "automated_accounts": len(auto),
            "automated_share_of_links": float(long["automated"].mean()), "unique_domains": int(ok["domain"].nunique()),
            "rated_share": float(ok["bias"].notna().mean()), "low_fact_share": float((ok["fact"] == "low").mean()),
            "lin_rated_share": float(ok["lin"].notna().mean())}
    rows = []
    for y in ["all"] + YEARS:
        g = ok if y == "all" else ok[ok["year"] == y]
        top_all = g["domain"].value_counts().head(10)
        top_news = g[g["bias"].notna()]["domain"].value_counts().head(10)
        top_low = g[g["fact"] == "low"]["domain"].value_counts().head(10)
        for i in range(10):
            rows.append({"year": y, "rank": i + 1,
                         "overall": top_all.index[i] if i < len(top_all) else "", "overall_n": int(top_all.iloc[i]) if i < len(top_all) else 0,
                         "news": top_news.index[i] if i < len(top_news) else "", "news_n": int(top_news.iloc[i]) if i < len(top_news) else 0,
                         "low_fact": top_low.index[i] if i < len(top_low) else "", "low_fact_n": int(top_low.iloc[i]) if i < len(top_low) else 0})
        summ[f"totals_{y}"] = {"links": len(g), "rated": int(g["bias"].notna().sum()), "low_fact": int((g["fact"] == "low").sum())}
    write_csv(pd.DataFrame(rows), OUT / "domains_top.csv")
    bias = ok[ok["bias"].notna()].groupby(["year", "bias"]).size().rename("links").reset_index()
    fact = ok[ok["fact"].notna()].groupby(["year", "fact"]).size().rename("links").reset_index()
    write_csv(bias, OUT / "domains_bias_yearly.csv")
    write_csv(fact, OUT / "domains_fact_yearly.csv")
    write_csv(ok.groupby("year")["lin"].describe().reset_index(), OUT / "domains_lin_yearly.csv")
    # user-level mean bias score (left -1, center 0, right +1)
    sc = ok[ok["bias"].notna()].assign(score=lambda x: x["bias"].map({"left": -1, "center": 0, "right": 1}))
    ub = sc.groupby("author_did").agg(score=("score", "mean"), n=("score", "size")).reset_index()
    write_csv(ub, OUT / "user_bias.csv")
    for k in (1, 3, 5):
        u = ub[ub["n"] >= k]
        summ[f"users_bias_min{k}"] = {"users": len(u), "left": float((u["score"] < -1 / 3).mean()),
                                      "center": float(u["score"].between(-1 / 3, 1 / 3).mean()),
                                      "right": float((u["score"] > 1 / 3).mean())}
    write_json(OUT / "domains_summary.json", summ)


# ------------------------------------------------------------------ 6. neighbourhood
def neighbourhood(d: dict, min_items: int = 1, min_neigh: int = 1, tag: str = "") -> None:
    """Following Cinelli et al. (2021) as used by Quelle & Bovet (2025): x_i vs the
    mean of x_j over i's out-neighbours in the reply / repost / like / quote layers.
    Two opinions x: (a) mean bias of news domains shared, (b) issue focus =
    (governance posts - local-health posts)/(sum) from dictionary topic clusters."""
    e = read_parquet(cfg.path("processed", "edges_pone.parquet"))
    ub = pd.read_csv(OUT / "user_bias.csv")
    ub = ub[ub["n"] >= min_items].set_index("author_did")["score"]
    tp = read_parquet(cfg.path("processed", "post_topics_pone.parquet"))
    cl = pd.read_csv(OUT / "topic_clusters.csv")
    # identify clusters by content
    def cid(topic):
        return int(cl.set_index("topic").at[topic, "cluster"])
    local, gov = cid("ports"), cid("IMO")
    t = tp.assign(local=tp["clusters"].map(lambda c: local in c), gov=tp["clusters"].map(lambda c: gov in c))
    t = t[t["local"] ^ t["gov"]]
    g = t.groupby("author_did").agg(n=("uri", "size"), gov=("gov", "sum"))
    g = g[g["n"] >= min_items]
    issue = ((2 * g["gov"] - g["n"]) / g["n"]).rename("score")  # -1 local/health ... +1 governance
    rows, summ = [], {"issue_clusters": {"local_health": local, "governance": gov}}
    for oname, x in (("bias", ub), ("issue", issue)):
        for layer in LAYERS:
            el = e[(e["layer"] == layer) & e["src"].isin(x.index) & e["dst"].isin(x.index)]
            el = el[el["src"] != el["dst"]].drop_duplicates(["src", "dst"])
            nb = el.assign(xj=el["dst"].map(x)).groupby("src").agg(xn=("xj", "mean"), k=("xj", "size"))
            nb = nb[nb["k"] >= min_neigh]
            nb["xi"] = nb.index.map(x)
            for i, r in nb.iterrows():
                rows.append({"opinion": oname, "layer": layer, "user": i, "x": r["xi"], "x_neigh": r["xn"], "k": int(r["k"])})
            if len(nb) > 2:
                rho = stats.spearmanr(nb["xi"], nb["xn"])
                summ[f"{oname}_{layer}"] = {"users": len(nb), "spearman": float(rho.statistic), "p": float(rho.pvalue)}
            else:
                summ[f"{oname}_{layer}"] = {"users": len(nb)}
    if tag:  # sensitivity run: summary only
        write_json(OUT / f"neighbourhood_summary{tag}.json", summ)
        return
    write_parquet_private(pd.DataFrame(rows))
    write_json(OUT / "neighbourhood_summary.json", summ)
    log.info("neighbourhood: %s", summ)


def write_parquet_private(df: pd.DataFrame) -> None:
    df.to_parquet(cfg.path("processed", "neighbourhood_pone.parquet"), index=False)
    # public aggregate: 2-D histogram counts only
    hs = []
    for (o, l), g in df.groupby(["opinion", "layer"]):
        H, xe, ye = np.histogram2d(g["x"], g["x_neigh"], bins=20, range=[[-1, 1], [-1, 1]])
        for i in range(20):
            for j in range(20):
                hs.append({"opinion": o, "layer": l, "x_bin": xe[i], "xn_bin": ye[j], "count": int(H[i, j])})
    write_csv(pd.DataFrame(hs), OUT / "neighbourhood_hist2d.csv")


def neighbourhood_all(d: dict) -> None:
    neighbourhood(d)                                   # main: >= 1 item, >= 1 neighbour
    neighbourhood(d, 2, 2, tag="_min2")                # sensitivity
    neighbourhood(d, 5, 5, tag="_min5")                # thresholds of the reference study


SECTIONS = {"activity": activity, "distributions": distributions, "networks": networks, "topics": topics,
            "domains": domains, "neighbourhood": neighbourhood_all}

if __name__ == "__main__":
    d = load()
    for s in (sys.argv[1:] or list(SECTIONS)):
        log.info("== %s", s)
        SECTIONS[s](d)
