"""Paper figures 1–6 (Section 25). Static PNG (300 dpi) + PDF in figures/.

Colour: validated categorical palette in fixed slot order; network plots add
marker shape as secondary encoding (more than three hues on a scatter-like form).
Only public labels (pseudonyms / organisational handles) are drawn.
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from ..config import Config  # noqa: E402
from ..io import read_parquet  # noqa: E402
from ..privacy import public_labels  # noqa: E402

log = logging.getLogger("shipsense")

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
NEUTRAL = "#b9b8b3"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SHAPES = ["o", "s", "^", "D", "v", "P", "X", "*"]
DOMAINS = ["science", "policy", "industry", "environmental", "media"]
DOMAIN_COLOR = {d: SERIES[i] for i, d in enumerate(DOMAINS)} | {"public": NEUTRAL, "other": NEUTRAL}
DOMAIN_SHAPE = {d: SHAPES[i] for i, d in enumerate(DOMAINS)} | {"public": "o", "other": "o"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    })


def _save(fig, cfg: Config, name: str):
    out = cfg.path("figures", mkdir=True)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("figure %s", name)


# ------------------------------------------------------------ Figure 1
def fig1_framework(cfg: Config):
    steps = ["Bluesky public posts\n(AT Protocol)", "Collection\nsearch + Jetstream", "Preprocessing\ndedup · language · bots",
             "NLP\ndictionary topics · BERTopic · stance", "Actor network\nmention · reply · quote · repost",
             "Topic networks\nuser–topic · co-occurrence", "Communities &\nbridging actors",
             "Temporal & event\nanalysis", "Environmental · health ·\ngovernance implications"]
    fig, ax = plt.subplots(figsize=(4.2, 8.2))
    ax.set_axis_off()
    n = len(steps)
    for i, s in enumerate(steps):
        y = n - 1 - i
        last = i == n - 1
        ax.add_patch(FancyBboxPatch((0.05, y + 0.12), 0.9, 0.72, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=SERIES[0] if last else "#eef3fb", ec=SERIES[0], lw=1.2))
        ax.text(0.5, y + 0.48, s, ha="center", va="center", fontsize=8.5, color="white" if last else INK)
        if i < n - 1:
            ax.annotate("", xy=(0.5, y + 0.02 + 0.0), xytext=(0.5, y + 0.12), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, n)
    ax.set_title("Research framework: social sensing of shipping-emission discourse", fontsize=9)
    _save(fig, cfg, "fig1_framework")


# ------------------------------------------------------------ Figure 2
def _domain_legend(ax, present):
    handles = [Line2D([], [], marker=DOMAIN_SHAPE[d], ls="", color=DOMAIN_COLOR[d], markersize=7, label=d)
               for d in DOMAINS + ["public"] if d in present]
    ax.legend(handles=handles, loc="lower left", fontsize=8, title="Actor domain", title_fontsize=8)


def fig2_network(cfg: Config, max_nodes: int = 1500, n_labels: int = 8):
    nodes = read_parquet(cfg.path("processed", "node_table.parquet"))
    edges = read_parquet(cfg.path("processed", "edges.parquet"))
    users = read_parquet(cfg.path("processed", "users.parquet"))
    labels = public_labels(users, cfg)
    keep = set(nodes.nlargest(max_nodes, "degree")["did"])
    e = edges[edges["src"].isin(keep) & edges["dst"].isin(keep)].groupby(["src", "dst"]).size().reset_index(name="w")
    U = nx.Graph()
    U.add_weighted_edges_from(e.itertuples(index=False, name=None))
    if U.number_of_nodes() == 0:
        log.warning("fig2: empty network")
        return
    U = U.subgraph(max(nx.connected_components(U), key=len)).copy()
    pos = nx.spring_layout(U, k=1.5 / np.sqrt(U.number_of_nodes()), iterations=200, seed=cfg["project"]["seed"], weight=None)
    nt = nodes.set_index("did")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_axis_off()
    nx.draw_networkx_edges(U, pos, ax=ax, width=0.3, alpha=0.25, edge_color=INK2)
    pr = nt["pagerank"].reindex(list(U.nodes)).fillna(0)
    size = 6 + 260 * (pr / pr.max()) if pr.max() > 0 else pd.Series(10, index=pr.index)
    dom = nt["domain"].reindex(list(U.nodes)).fillna("other")
    for d in ["public", "other"] + DOMAINS:  # neutral first, focal domains on top
        ns = [n for n in U.nodes if dom[n] == d]
        if ns:
            nx.draw_networkx_nodes(U, pos, nodelist=ns, ax=ax, node_size=size[ns].values, node_color=DOMAIN_COLOR[d],
                                   node_shape=DOMAIN_SHAPE[d], edgecolors=SURFACE, linewidths=0.8)
    top = pr.nlargest(n_labels).index
    for n in top:
        x, y = pos[n]
        ax.text(x, y, " " + str(labels.get(n, "")), fontsize=7, color=INK, va="center")
    _domain_legend(ax, set(dom))
    ax.set_title(f"Shipping-emission discourse network (largest component, {U.number_of_nodes()} accounts)\n"
                 "node size = PageRank", fontsize=10)
    _save(fig, cfg, "fig2_network")


# ------------------------------------------------------------ Figure 3
def fig3_communities(cfg: Config, top_c: int = 10):
    nodes = read_parquet(cfg.path("processed", "node_table.parquet"))
    comp = (nodes.dropna(subset=["community"]).groupby("community")["domain"].value_counts(normalize=True)
            .unstack(fill_value=0))
    sizes = nodes["community"].value_counts()
    order = sizes.index[:top_c]
    comp = comp.reindex(order).fillna(0)
    cols = [d for d in DOMAINS + ["public", "other"] if d in comp]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    left = np.zeros(len(comp))
    ylab = [f"C{int(c)} (n={sizes[c]})" for c in comp.index]
    for d in cols:
        a1.barh(ylab, comp[d], left=left, color=DOMAIN_COLOR[d] if d in DOMAINS else NEUTRAL,
                edgecolor=SURFACE, linewidth=2, label=d, height=0.72,
                hatch="///" if d == "other" else None)
        left += comp[d].to_numpy()
    a1.invert_yaxis()
    a1.set_xlim(0, 1)
    a1.set_xlabel("share of community members")
    a1.set_title("A  Actor-domain composition of the largest communities", loc="left")
    a1.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    a1.grid(axis="y", visible=False)

    bt = read_parquet(cfg.path("processed", "bridging_table.parquet"))
    col = "btw_science_policy" if "btw_science_policy" in bt else "betweenness"
    top = bt.nlargest(12, col)
    colors = [DOMAIN_COLOR.get(d, NEUTRAL) for d in top["domain"].fillna("other")]
    a2.barh(top["label"].astype(str), top[col], color=colors, edgecolor=SURFACE, linewidth=2, height=0.72)
    a2.invert_yaxis()
    a2.set_xlabel("science–policy subset betweenness" if col != "betweenness" else "betweenness")
    a2.set_title("B  Bridging actors between science and policy", loc="left")
    a2.grid(axis="y", visible=False)
    for i, (v, d) in enumerate(zip(top[col], top["domain"].fillna("other"))):
        a2.text(v, i, f"  {d}", va="center", fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, cfg, "fig3_communities")


# ------------------------------------------------------------ Figure 4
def fig4_topic_network(cfg: Config, only_significant: bool = True):
    rn = cfg.path("results", "network")
    co = pd.read_csv(rn / "topic_cooccurrence.csv")
    tn = pd.read_csv(rn / "topic_nodes.csv")
    kw = cfg.keywords()
    groups = list(kw["topic_groups"])
    group_of = {t: g for g, ts in kw["topic_groups"].items() for t in ts}
    if only_significant:
        co = co[co["significant"]]
    G = nx.Graph()
    for r in tn.itertuples():
        G.add_node(r.topic, freq=r.freq)
    for r in co.itertuples():
        G.add_edge(r.topic_a, r.topic_b, weight=r.count, lift=r.lift)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    if G.number_of_nodes() == 0:
        log.warning("fig4: no significant topic edges")
        return
    pos = nx.spring_layout(G, weight="weight", seed=cfg["project"]["seed"], k=0.9)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.set_axis_off()
    w = np.array([d["weight"] for *_, d in G.edges(data=True)], dtype=float)
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.4 + 4 * w / w.max(), alpha=0.35, edge_color=INK2)
    freq = pd.Series(nx.get_node_attributes(G, "freq"), dtype=float)
    for i, g in enumerate(groups):
        ns = [n for n in G if group_of.get(n) == g]
        if ns:
            nx.draw_networkx_nodes(G, pos, nodelist=ns, ax=ax, node_color=SERIES[i % 8], node_shape=SHAPES[i % 8],
                                   node_size=(60 + 1400 * freq[ns] / freq.max()).values, edgecolors=SURFACE, linewidths=1)
    for n, (x, y) in pos.items():
        ax.text(x, y, "  " + n.replace("_", " "), fontsize=7.5, color=INK, va="center")
    handles = [Line2D([], [], marker=SHAPES[i % 8], ls="", color=SERIES[i % 8], markersize=7, label=g.replace("_", " "))
               for i, g in enumerate(groups) if any(group_of.get(n) == g for n in G)]
    ax.legend(handles=handles, loc="lower left", fontsize=8, title="Topic group", title_fontsize=8)
    ax.set_title("Topic co-occurrence network (hypergeometric backbone, Bonferroni p < .01)\n"
                 "node size = posts; edge width = co-occurrences")
    _save(fig, cfg, "fig4_topic_network")


# ------------------------------------------------------------ Figure 5
def fig5_temporal(cfg: Config):
    rt = cfg.path("results", "temporal")
    m = pd.read_csv(rt / "monthly_network_metrics.csv", parse_dates=["period"])
    panels = [("posts", "Posts per month"), ("active_users", "Active users"), ("density", "Network density"),
              ("modularity", "Modularity (Leiden)"), ("cross_community_share", "Cross-community interaction share"),
              ("ei_domain", "E–I index (actor domains)")]
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
    for ax, (c, t) in zip(axes.flat, panels):
        if c in m:
            ax.plot(m["period"], m[c], color=SERIES[0], marker="o", markersize=4)
        ax.set_title(t, loc="left")
    _event_marks(cfg, axes.flat)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, cfg, "fig5_temporal")

    tg = [c for c in m if c.startswith("topic_")]
    if tg:
        fig, axes = plt.subplots(1, len(tg), figsize=(2.3 * len(tg), 2.6), sharey=True)
        for ax, c in zip(np.atleast_1d(axes), tg):
            ax.plot(m["period"], m[c], color=SERIES[0])
            ax.set_title(c.replace("topic_", "").replace("_", " "), loc="left", fontsize=9)
            ax.tick_params(axis="x", labelrotation=90, labelsize=6)
        np.atleast_1d(axes)[0].set_ylabel("share of posts")
        fig.suptitle("Topic-group prevalence by month (small multiples)", x=0.01, ha="left", fontsize=10, weight="bold")
        fig.tight_layout()
        _save(fig, cfg, "fig5b_topic_prevalence")


def _event_marks(cfg, axes):
    p = cfg.path("events")
    if not p.exists():
        return
    ev = pd.read_csv(p, parse_dates=["date"])
    for ax in axes:
        lo, hi = ax.get_xlim()
        for d in ev["date"]:
            x = matplotlib.dates.date2num(d)
            if lo <= x <= hi:
                ax.axvline(d, color=INK2, lw=0.8, ls=":", zorder=0)


# ------------------------------------------------------------ Figure 6
def fig6_events(cfg: Config):
    rt = cfg.path("results", "temporal")
    s = pd.read_csv(rt / "event_study_daily.csv")
    if s.empty:
        log.warning("fig6: no event data")
        return
    metrics = [("posts", "Daily posts (index: pre-event mean = 1)"), ("cross_domain_share", "Cross-domain share of interactions")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (c, t) in zip(axes, metrics):
        if c not in s:
            continue
        piv = s.pivot_table(index="rel_day", columns="event_id", values=c)
        if c == "posts":
            piv = piv / piv[piv.index < 0].mean().replace(0, np.nan)
        for e in piv:
            ax.plot(piv.index, piv[e], color=NEUTRAL, lw=0.8)
        mean = piv.mean(axis=1)
        ax.plot(mean.index, mean.rolling(3, center=True, min_periods=1).mean(), color=SERIES[0], lw=2, label="mean (3-day smoothed)")
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("days relative to event (t = 0)")
        ax.set_title(t, loc="left")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].text(0.99, 0.97, "grey: individual events", transform=axes[0].transAxes, ha="right", va="top", fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, cfg, "fig6_events")


def run_figures(cfg: Config):
    _style()
    for f in (fig1_framework, fig2_network, fig3_communities, fig4_topic_network, fig5_temporal, fig6_events):
        try:
            f(cfg)
        except FileNotFoundError as e:
            log.warning("%s skipped: missing input %s", f.__name__, e.filename)
    return json.dumps({"figures": str(cfg.path("figures"))})
