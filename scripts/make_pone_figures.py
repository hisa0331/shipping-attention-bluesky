"""Figures modelled on Quelle & Bovet (2025, PLOS ONE): capital panel letters,
per-layer small multiples, new/existing stacked areas, log-log frequency plots,
neighbourhood heatmaps and stacked issue proportions.
    python scripts/make_pone_figures.py [en|ja]    -> figures/pone/
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shipsense.config import load_config  # noqa: E402

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"
cfg = load_config()
R = cfg.path("results", "pone")
OUT = ROOT / "figures" / ("pone_ja" if LANG == "ja" else "pone")
MM = 1 / 25.4
W = 174 * MM
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
NEW_C, OLD_C = "#2a78d6", "#e34948"   # reference: blue = new users, red = existing users
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
YEARS = [2023, 2024, 2025, 2026]
YCOL = {y: SERIES[i] for i, y in enumerate(YEARS)}
YMARK = {2023: "o", 2024: "s", 2025: "^", 2026: "D"}
LAYERS = ["like", "repost", "reply", "quote"]
EVENTS = [("2023-07-07", "MEPC 80"), ("2024-02-06", "public"), ("2024-11-05", "US election"),
          ("2025-04-11", "MEPC 83"), ("2025-10-17", "ES.2"), ("2026-05-01", "MEPC 84")]

L = {
    "ja": dict(layer={"like": "いいね", "repost": "再投稿", "reply": "返信", "quote": "引用"},
               action={"post": "投稿", "reply": "返信", "quote": "引用", "repost": "再投稿", "like": "いいね"},
               new="新規アカウント", old="既存アカウント", weekly="週あたりのアカウント数", date="日付",
               events={"public": "Bluesky一般公開", "US election": "米大統領選"},
               count="頻度", nodes="ノード数", edges="固有の辺の数", apn="ノードあたりの相互作用",
               clus="正規化クラスタ係数", dens="密度（対数目盛）", spl="平均最短経路長", year="年",
               base="ランダムグラフと同じ値",
               dist={"reposts_per_post": "投稿あたりの再投稿数", "likes_per_post": "投稿あたりのいいね数",
                     "quotes_per_post": "投稿あたりの引用数", "replies_per_post": "投稿あたりの返信数",
                     "posts_per_user": "アカウントあたりの投稿数", "likes_given_per_user": "アカウントあたりのいいね数",
                     "reposts_made_per_user": "アカウントあたりの再投稿数", "followers_of_authors": "投稿者のフォロワー数"},
               bias={"left": "左派", "center": "中道", "right": "右派"},
               fact={"high": "高い", "mixed": "混在", "low": "低い"},
               share_links="リンクの割合（%）", bias_t="報道の政治的傾向", fact_t="事実報道の信頼性",
               user_op="アカウントの値", neigh_op="近傍の平均",
               bias_axis=("左派", "中道", "右派"), issue_axis=("港湾・健康", "", "気候ガバナンス"),
               issue_axis2=("港湾・\n健康", "", "気候ガバ\nナンス"),
               share="投稿の割合（%）", posts_m="月あたりの投稿数", cluster={},
               dens_lb="確率密度（対数ビン）", ev_leg="イベント（パネルAに名称）", jan1="各年の1月1日", clus_raw="クラスタ係数",
               obs="観測値", rand="同じ次数列のランダムグラフ"),
    "en": dict(layer={"like": "Likes", "repost": "Reposts", "reply": "Replies", "quote": "Quotes"},
               action={"post": "Posts", "reply": "Replies", "quote": "Quotes", "repost": "Reposts", "like": "Likes"},
               new="New accounts", old="Existing accounts", weekly="Accounts per week", date="Date",
               events={"public": "Bluesky public opening", "US election": "US election"},
               count="Count", nodes="Unique nodes", edges="Unique edges", apn="Interactions per node",
               clus="Clustering coefficient\n(normalised)", dens="Density (log scale)", spl="Average shortest path",
               year="Year", base="Equal to random graph",
               dist={"reposts_per_post": "Reposts per post", "likes_per_post": "Likes per post",
                     "quotes_per_post": "Quotes per post", "replies_per_post": "Replies per post",
                     "posts_per_user": "Posts per account", "likes_given_per_user": "Likes per account",
                     "reposts_made_per_user": "Reposts per account", "followers_of_authors": "Followers of authors"},
               bias={"left": "Left", "center": "Center", "right": "Right"},
               fact={"high": "High", "mixed": "Mixed", "low": "Low"},
               share_links="Share of rated links (%)", bias_t="Political bias of news sources",
               fact_t="Factual reporting of news sources", user_op="Account score", neigh_op="Mean of neighbours",
               bias_axis=("Left", "Center", "Right"), issue_axis=("Ports and health", "", "Climate governance"),
               issue_axis2=("Ports,\nhealth", "", "Climate\ngovernance"),
               share="Share of posts (%)", posts_m="Posts per month", cluster={},
               dens_lb="Density (log-binned)", ev_leg="Events (named in panel A)", jan1="1 January", clus_raw="Clustering coefficient",
               obs="Observed", rand="Random graph with same degree sequences"),
}[LANG]


def style():
    fam = ["Hiragino Sans", "Arial", "sans-serif"] if LANG == "ja" else ["Arial", "Helvetica", "sans-serif"]
    plt.rcParams.update({
        "font.family": fam, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
        "axes.edgecolor": "#8a8984", "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.spines.top": True, "axes.spines.right": True,
        "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.1,
    })


def letter(ax, s, x=-0.18, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=250 if LANG == "ja" else 600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


EV_JA = {"MEPC 80": "MEPC 80", "public": "一般公開", "US election": "米大統領選", "MEPC 83": "MEPC 83",
         "ES.2": "MEPC臨時会合", "MEPC 84": "MEPC 84"}
EV_EN = {"public": "Public opening", "US election": "US election", "ES.2": "MEPC ES.2"}


def event_lines(ax, labels=False, ymax=None):
    for d, lab in EVENTS:
        ax.axvline(pd.Timestamp(d), color=INK, lw=0.6, ls="--", zorder=0)
        if labels:
            txt = EV_JA.get(lab, lab) if LANG == "ja" else EV_EN.get(lab, lab)
            ax.text(pd.Timestamp(d), 0.98, " " + txt, transform=ax.get_xaxis_transform(), rotation=90,
                    va="top", ha="right", fontsize=5.8, color=INK2)
    for y in (2024, 2025, 2026):
        ax.axvline(pd.Timestamp(f"{y}-01-01"), color="#8a8984", lw=0.5, ls=":", zorder=0)


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlim(pd.Timestamp("2023-02-01"), pd.Timestamp("2026-10-01"))


# ------------------------------------------------------------------ Fig 1
def fig_activity():
    wk = pd.read_csv(R / "activity_weekly.csv", parse_dates=["week"])
    acts = ["post", "reply", "quote", "repost", "like"]
    fig, axes = plt.subplots(3, 2, figsize=(W, 150 * MM), sharex=True)
    for i, (ax, a) in enumerate(zip(axes.flat, acts)):
        g = wk[wk["action"] == a].set_index("week").sort_index()
        g = g[g.index >= "2023-01-01"]
        ax.stackplot(g.index, g["new"], g["existing"], colors=[NEW_C, OLD_C], alpha=0.85, lw=0)
        ax.set_ylabel(L["weekly"])
        ax.set_title(L["action"][a], fontsize=8)
        event_lines(ax, labels=(i == 0))
        date_axis(ax)
        letter(ax, "ABCDE"[i])
    ax = axes.flat[5]
    ax.axis("off")
    h = [Patch(color=NEW_C, label=L["new"]), Patch(color=OLD_C, label=L["old"]),
         Line2D([], [], color=INK, lw=0.6, ls="--", label=L["ev_leg"]),
         Line2D([], [], color="#8a8984", lw=0.5, ls=":", label=L["jan1"])]
    ax.legend(handles=h, loc="center", fontsize=7)
    fig.tight_layout()
    save(fig, "fig1_activity")


# ------------------------------------------------------------------ Fig 2, 3
def fig_distributions(keys, name, letters):
    fr = pd.read_parquet(cfg.path("processed", "posts.parquet"))  # per-year counts are recomputed below
    freq = pd.read_csv(R / "distributions_freq.csv")
    posts = fr
    posts["year"] = posts["timestamp"].dt.year
    fig, axes = plt.subplots(1, len(keys), figsize=(W, 50 * MM), sharey=False)
    for i, (ax, k) in enumerate(zip(axes, keys)):
        if k.endswith("_per_post"):
            col = {"reposts_per_post": "repost_count", "likes_per_post": "like_count",
                   "quotes_per_post": "quote_count", "replies_per_post": "reply_count"}[k]
            for y in YEARS:
                v = posts.loc[posts["year"] == y, col].dropna().astype(int)
                c = v[v >= 1].value_counts().sort_index()
                ax.scatter(c.index, c.values, s=5, marker=YMARK[y], color=YCOL[y], alpha=0.75, lw=0, label=str(y))
        elif k == "followers_of_authors":
            c = freq[freq["distribution"] == k]
            v = np.repeat(c["value"].to_numpy(), c["count"].to_numpy())
            bins = np.logspace(0, np.log10(v.max()) + 0.01, 30)
            h, e = np.histogram(v, bins=bins)
            dens = h / np.diff(e)  # counts per unit width (log-binned)
            mid = np.sqrt(e[1:] * e[:-1])
            ax.scatter(mid[h > 0], dens[h > 0], s=8, color=SERIES[0], lw=0)
            ax.set_ylabel(L["dens_lb"])
        else:
            c = freq[freq["distribution"] == k]
            ax.scatter(c["value"], c["count"], s=5, color=SERIES[0], alpha=0.8, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(L["dist"][k])
        if i == 0:
            ax.set_ylabel(L["count"])
        letter(ax, letters[i], -0.25)
    if any(k.endswith("_per_post") for k in keys):
        h = [Line2D([], [], marker=YMARK[y], ls="", color=YCOL[y], ms=4, label=str(y)) for y in YEARS]
        fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, name)


# ------------------------------------------------------------------ Fig 4
def fig_network_monthly():
    m = pd.read_csv(R / "network_monthly.csv", parse_dates=["month"])
    m = m[m["month"] >= "2023-01-01"]
    rows = [("nodes", L["nodes"]), ("unique_edges", L["edges"]), ("interactions_per_node", L["apn"])]
    fig, axes = plt.subplots(3, 4, figsize=(W, 125 * MM), sharex=True)
    k = 0
    for r, (col, lab) in enumerate(rows):
        for c, layer in enumerate(LAYERS):
            ax = axes[r, c]
            g = m[m["layer"] == layer].sort_values("month")
            ax.plot(g["month"], g[col], color=SERIES[0], lw=1)
            event_lines(ax)
            date_axis(ax)
            if r == 0:
                ax.set_title(L["layer"][layer], fontsize=8)
            if c == 0:
                ax.set_ylabel(lab)
            letter(ax, "ABCDEFGHIJKL"[k], -0.3)
            k += 1
    fig.tight_layout()
    save(fig, "fig4_network_monthly")


# ------------------------------------------------------------------ Fig 5
def fig_network_yearly():
    y = pd.read_csv(R / "network_yearly.csv")
    rows = [("clustering", L["clus_raw"], False), ("density", L["dens"], True),
            ("avg_shortest_path", L["spl"], False)]
    fig, axes = plt.subplots(3, 4, figsize=(W, 115 * MM), sharex=True)
    k = 0
    for r, (col, lab, logy) in enumerate(rows):
        for c, layer in enumerate(LAYERS):
            ax = axes[r, c]
            g = y[y["layer"] == layer].sort_values("year")
            ax.plot(g["year"], g[col], color=SERIES[0], marker="o", ms=3.5)
            if col == "clustering":
                ax.plot(g["year"], g["clustering_random"], color="#e34948", lw=0.9, ls="--", marker="s", ms=2.5)
            if logy:
                ax.set_yscale("log")
            ax.set_xticks(YEARS, [str(v) for v in YEARS])
            if r == 0:
                ax.set_title(L["layer"][layer], fontsize=8)
            if c == 0:
                ax.set_ylabel(lab)
            letter(ax, "ABCDEFGHIJKL"[k], -0.3)
            k += 1
    fig.legend(handles=[Line2D([], [], color=SERIES[0], marker="o", ms=3.5, label=L["obs"]),
                        Line2D([], [], color="#e34948", ls="--", marker="s", ms=2.5, lw=0.9, label=L["rand"])],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig5_network_yearly")


# ------------------------------------------------------------------ Fig 6
def fig_bias():
    b = pd.read_csv(R / "domains_bias_yearly.csv")
    f = pd.read_csv(R / "domains_fact_yearly.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM))
    for ax, df, col, cats, colors, title, lt in (
            (axes[0], b, "bias", ["left", "center", "right"], ["#2a78d6", "#b9b8b3", "#e34948"], L["bias_t"], "A"),
            (axes[1], f, "fact", ["high", "mixed", "low"], ["#1baf7a", "#eda100", "#e34948"], L["fact_t"], "B")):
        piv = df.pivot(index="year", columns=col, values="links").reindex(index=YEARS, columns=cats).fillna(0)
        sh = piv.div(piv.sum(axis=1), axis=0) * 100
        left = np.zeros(len(sh))
        for cat, colr in zip(cats, colors):
            ax.barh([str(v) for v in sh.index], sh[cat], left=left, color=colr, edgecolor="white", height=0.62,
                    label=L["bias" if col == "bias" else "fact"][cat])
            for i, (lv, v) in enumerate(zip(left, sh[cat])):
                if v >= 6:
                    ax.text(lv + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if cat != "center" else INK)
            left += sh[cat].to_numpy()
        for i, n in enumerate(piv.sum(axis=1)):
            ax.text(101, i, f"n={int(n):,}", va="center", fontsize=6.3, color=INK2)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.set_xlabel(L["share_links"])
        ax.set_title(title, fontsize=8)
        ax.grid(False)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        letter(ax, lt, -0.12)
    fig.tight_layout()
    save(fig, "fig6_bias")


# ------------------------------------------------------------------ Fig 7
def fig_neighbourhood():
    from scipy.stats import gaussian_kde
    pts = pd.read_parquet(cfg.path("processed", "neighbourhood_pone.parquet"))
    panels = [("bias", "like"), ("bias", "repost"), ("issue", "like"), ("issue", "repost")]
    fig, axes = plt.subplots(1, 4, figsize=(W, 52 * MM))
    xx, yy = np.meshgrid(np.linspace(-1.1, 1.1, 120), np.linspace(-1.1, 1.1, 120))
    for i, (ax, (o, l)) in enumerate(zip(axes, panels)):
        g = pts[(pts["opinion"] == o) & (pts["layer"] == l)]
        rng = np.random.default_rng(0)  # tiny jitter: many users sit exactly on -1, 0 or 1
        x = g["x"].to_numpy() + rng.normal(0, 0.02, len(g))
        y = g["x_neigh"].to_numpy() + rng.normal(0, 0.02, len(g))
        kde = gaussian_kde(np.vstack([x, y]), bw_method=0.25)
        z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        ax.imshow(z, origin="lower", extent=[-1.1, 1.1, -1.1, 1.1], cmap="inferno", aspect="equal")
        ax.grid(False)
        lab = L["bias_axis"] if o == "bias" else L["issue_axis2"]
        ax.set_xticks([-1, 0, 1], lab, fontsize=5.8)
        ax.set_yticks([-1, 0, 1], lab if i in (0, 2) else ["", "", ""], fontsize=5.8)
        ax.set_xlabel(L["user_op"])
        if i in (0, 2):
            ax.set_ylabel(L["neigh_op"])
        ax.set_title(f"{L['layer'][l]}（n={len(g):,}）" if LANG == "ja" else f"{L['layer'][l]} (n={len(g):,})",
                     fontsize=7.5)
        letter(ax, "ABCD"[i], -0.35)
    fig.tight_layout()
    save(fig, "fig7_neighbourhood")


# ------------------------------------------------------------------ Fig 8
def fig_issues(labels: dict[int, str]):
    m = pd.read_csv(R / "clusters_monthly.csv", parse_dates=["month"])
    m = m[m["month"] >= "2023-05-01"]
    piv = m.pivot(index="month", columns="clusters", values="posts").fillna(0).sort_index()
    order = sorted(piv.columns)
    cols = {c: SERIES[i] for i, c in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM))
    sh = piv.div(piv.sum(axis=1), axis=0) * 100
    axes[0].stackplot(sh.index, *[sh[c] for c in order], colors=[cols[c] for c in order], alpha=0.9, lw=0)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel(L["share"])
    axes[1].stackplot(piv.index, *[piv[c] for c in order], colors=[cols[c] for c in order], alpha=0.9, lw=0)
    axes[1].set_ylabel(L["posts_m"])
    for i, ax in enumerate(axes):
        event_lines(ax)
        date_axis(ax)
        ax.grid(False)
        letter(ax, "AB"[i], -0.15)
    fig.legend(handles=[Patch(color=cols[c], label=labels.get(c, str(c))) for c in order], loc="lower center",
               ncol=len(order), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig8_issues")


if __name__ == "__main__":
    style()
    fig_activity()
    fig_distributions(["reposts_per_post", "likes_per_post", "quotes_per_post", "replies_per_post"], "fig2_post_dist", "ABCD")
    fig_distributions(["posts_per_user", "likes_given_per_user", "reposts_made_per_user", "followers_of_authors"],
                      "fig3_user_dist", "ABCD")
    fig_network_monthly()
    fig_network_yearly()
    fig_bias()
    fig_neighbourhood()
    cl = pd.read_csv(R / "topic_clusters.csv").set_index("topic")["cluster"]
    names = ({int(cl["ports"]): "港湾・健康", int(cl["LNG"]): "燃料・船種", int(cl["IMO"]): "気候ガバナンス",
              int(cl["ecosystem"]): "海洋生態系"} if LANG == "ja"
             else {int(cl["ports"]): "Ports and health", int(cl["LNG"]): "Fuels and vessels",
                   int(cl["IMO"]): "Climate governance", int(cl["ecosystem"]): "Marine ecosystems"})
    fig_issues(names)
