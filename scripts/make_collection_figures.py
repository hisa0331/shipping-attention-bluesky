"""Main and supplementary figures of the paper.
    python scripts/make_collection_figures.py [en|ja]    -> figures/main/
Reuses the style and data of make_pone_figures.py; panels are combined so the
main text carries only the highest-impact results.
    python paper/make_collection_figures.py [ja|en]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pone_figures as F  # noqa: E402  (sets LANG from argv)

from shipsense.config import load_yaml  # noqa: E402

LANG, R, cfg, L, W, MM = F.LANG, F.R, F.cfg, F.L, F.W, F.MM
OUT = F.ROOT / "figures" / ("main_ja" if LANG == "ja" else "main")
F.OUT = OUT
TH = load_yaml(F.ROOT / "config" / "pressure_themes.yaml")["themes"]
THEMES = ["T1_air_health", "T2_discharges", "T3_physical", "T4_fuels", "T5_governance", "T0_climate"]
TLAB = {k: TH[k]["label_ja" if LANG == "ja" else "label_en"] for k in THEMES}
TSHORT = ({"T1_air_health": "大気・健康", "T2_discharges": "排出水・化学", "T3_physical": "物理的攪乱",
           "T4_fuels": "代替燃料", "T5_governance": "規制・監視", "T0_climate": "気候（GHG）"} if LANG == "ja" else
          {"T1_air_health": "Air & health", "T2_discharges": "Discharges", "T3_physical": "Physical",
           "T4_fuels": "Fuels", "T5_governance": "Governance", "T0_climate": "Climate (GHG)"})
YEARS, YCOL, YMARK, SERIES, INK, INK2 = F.YEARS, F.YCOL, F.YMARK, F.SERIES, F.INK, F.INK2
LAYERS = F.LAYERS
LCOL = {l: SERIES[i] for i, l in enumerate(LAYERS)}
LMARK = {"like": "o", "repost": "s", "reply": "^", "quote": "D"}
J = {"ja": dict(
        fw_nodes=["船舶・港湾\n航路・燃料", "環境圧力\n5つのテーマ", "研究・規制・報道\nIMO・MARPOL・EU",
                  "Blueskyの公開議論\n投稿・いいね・再投稿\n返信・引用", "社会的センシング\n関心・情報源\nネットワーク・論点"],
        fw_side=["T1 大気排出と健康", "T2 排出水・化学汚染", "T3 物理的攪乱", "T4 代替燃料", "T5 監視・規制"],
        fw_fb="モニタリングとガバナンスへの示唆", share_th="投稿に占める割合（%）", likes_mean="投稿あたりの平均いいね数",
        liked="いいねを1件以上得た投稿の割合（%）", lift="共起のリフト", year="年",
        clus="クラスタ係数", dens="密度（対数目盛）", spl="平均最短経路長", obs="観測値", rnd="ランダムグラフ"),
     "en": dict(
        fw_nodes=["Ships, ports,\ncorridors, fuels", "Environmental\npressures\n(five themes)",
                  "Science, regulation,\nnews (IMO,\nMARPOL, EU)", "Public discourse\non Bluesky: posts,\nlikes, reposts,\nreplies, quotes",
                  "Social sensing:\nattention, sources,\nnetworks,\nissue focus"],
        fw_side=["T1 Air emissions & health", "T2 Discharges & chemicals", "T3 Physical disturbance", "T4 Alternative fuels",
                 "T5 Monitoring & regulation"],
        fw_fb="Implications for monitoring and governance", share_th="Share of posts (%)", likes_mean="Mean likes per post",
        liked="Posts with ≥1 like (%)", lift="Co-occurrence lift", year="Year",
        clus="Clustering coefficient", dens="Density (log scale)", spl="Average shortest path", obs="Observed",
        rnd="Random graph")}[LANG]


# ------------------------------------------------------------------ Fig 1 conceptual framework
FW = {"ja": dict(
        head=["発生源", "環境圧力", "伝達経路", "Blueskyの公開議論", "社会的センシング"],
        side=["物理的・制度的な過程", "本研究の観測と分析"],
        src="船舶・港湾\n航路・燃料",
        th=["大気排出と健康", "排出水・化学汚染", "物理的攪乱", "代替燃料", "監視・規制"],
        t0="気候（GHG）は別に扱う",
        ch=[("研究", "論文・報告書"), ("規制", "IMO・MARPOL・EU"), ("報道", "ニュース・解説")],
        act=["いいね", "再投稿", "返信", "引用"], posts="投稿",
        out=["関心", "情報源", "ネットワーク", "論点"],
        fb="モニタリングとガバナンスへの示唆"),
      "en": dict(
        head=["Sources", "Pressures", "Channels", "Bluesky discourse", "Social sensing"],
        side=["Physical and institutional processes", "Observed and analysed in this study"],
        src="Ships, ports,\ncorridors, fuels",
        th=["Air emissions & health", "Discharges & chemicals", "Physical disturbance", "Alternative fuels",
            "Monitoring & regulation"],
        t0="Climate (GHG) treated separately",
        ch=[("Science", "papers, reports"), ("Regulation", "IMO, MARPOL, EU"), ("News", "news, commentary")],
        act=["Like", "Repost", "Reply", "Quote"], posts="Posts",
        out=["Attention", "Sources", "Networks", "Issue focus"],
        fb="Implications for monitoring and governance")}[LANG]


def _ship(ax, cx, cy, s=1.0):
    from matplotlib.patches import Polygon, Rectangle, Circle
    P = lambda pts: [(cx + x * s, cy + y * s) for x, y in pts]
    ax.add_patch(Polygon(P([(-11, -2.6), (9.5, -2.6), (12.5, 1.6), (-12, 1.6)]), fc="#2f4b6e", ec="none", zorder=3))
    ax.add_patch(Rectangle((cx - 9.5 * s, cy + 1.6 * s), 5 * s, 6 * s, fc="#e9edf3", ec="#2f4b6e", lw=0.5, zorder=3))
    for wy in (4.2, 6.0):
        ax.add_patch(Rectangle((cx - 8.6 * s, cy + wy * s), 3.2 * s, 0.7 * s, fc="#2f4b6e", ec="none", zorder=4))
    ax.add_patch(Rectangle((cx - 8.2 * s, cy + 7.6 * s), 2.2 * s, 2.6 * s, fc=SERIES[1], ec="none", zorder=3))
    for k, (dx, dy, r) in enumerate([(-7.0, 11.6, 1.0), (-5.4, 13.4, 1.3), (-3.2, 15.0, 1.6)]):
        ax.add_patch(Circle((cx + dx * s, cy + dy * s), r * s, fc="#9a9993", ec="none", alpha=0.75 - 0.15 * k, zorder=3))
    cols = [SERIES[0], SERIES[2], SERIES[3], SERIES[7], "#7f8fa6"]
    for row in range(2):
        for j in range(5):
            ax.add_patch(Rectangle((cx + (-3.6 + 2.6 * j) * s, cy + (1.6 + 1.9 * row) * s), 2.4 * s, 1.7 * s,
                                   fc=cols[(j + 2 * row) % 5], ec="white", lw=0.3, zorder=3))
    xx = np.linspace(cx - 15 * s, cx + 15 * s, 200)
    for k, dy in enumerate((-3.4, -5.4)):
        ax.plot(xx, cy + dy * s + 0.45 * s * np.sin((xx - cx) / s * 1.1 + k), color=SERIES[0], lw=0.8 - 0.25 * k,
                alpha=0.9 - 0.3 * k, zorder=2)


def _doc(ax, x, y, c):
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(x - 2.2, y - 2.8), (x + 2.2, y - 2.8), (x + 2.2, y + 1.6), (x + 1.0, y + 2.8), (x - 2.2, y + 2.8)],
                         fc="white", ec=c, lw=0.7, zorder=3))
    for dy in (1.2, 0.0, -1.2):
        ax.plot([x - 1.4, x + 1.3], [y + dy, y + dy], color=c, lw=0.5, zorder=4)


def _scales(ax, x, y, c):
    from matplotlib.patches import Polygon, Wedge
    ax.plot([x, x], [y - 2.4, y + 2.6], color=c, lw=0.8, zorder=3)
    ax.plot([x - 2.6, x + 2.6], [y + 1.9, y + 1.9], color=c, lw=0.8, zorder=3)
    ax.plot([x - 1.3, x + 1.3], [y - 2.6, y - 2.6], color=c, lw=1.0, zorder=3)
    for sx in (-2.6, 2.6):
        ax.plot([x + sx - 1.0, x + sx, x + sx + 1.0], [y - 0.2, y + 1.9, y - 0.2], color=c, lw=0.4, zorder=3)
        ax.add_patch(Wedge((x + sx, y - 0.2), 1.2, 180, 360, fc=c, ec="none", zorder=3))


def _news(ax, x, y, c):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x - 2.6, y - 2.4), 5.2, 4.8, fc="white", ec=c, lw=0.7, zorder=3))
    ax.add_patch(Rectangle((x - 2.0, y + 0.8), 4.0, 1.0, fc=c, ec="none", zorder=4))
    ax.add_patch(Rectangle((x - 2.0, y - 1.8), 1.7, 2.0, fc=c, ec="none", alpha=0.35, zorder=4))
    for dy in (-0.1, -0.9, -1.7):
        ax.plot([x + 0.2, x + 2.0], [y + dy + 0.1, y + dy + 0.1], color=c, lw=0.45, zorder=4)


def _mini(ax, k, x, y, c):
    from matplotlib.patches import Rectangle, Circle, Wedge, Ellipse
    if k == 0:    # attention: bars
        for j, h in enumerate([2.0, 3.6, 2.8, 4.8]):
            ax.add_patch(Rectangle((x - 3.0 + 1.6 * j, y - 2.4), 1.2, h, fc=c, ec="none", zorder=3))
        ax.plot([x - 3.4, x + 3.4], [y - 2.4, y - 2.4], color=INK2, lw=0.5, zorder=4)
    elif k == 1:  # sources: globe
        ax.add_patch(Circle((x, y), 2.5, fc="white", ec=c, lw=0.7, zorder=3))
        ax.add_patch(Ellipse((x, y), 2.2, 5.0, fc="none", ec=c, lw=0.5, zorder=4))
        for dy in (-1.1, 0, 1.1):
            w = 2 * np.sqrt(2.5 ** 2 - dy ** 2)
            ax.plot([x - w / 2, x + w / 2], [y + dy, y + dy], color=c, lw=0.45, zorder=4)
    elif k == 2:  # network
        pts = [(x - 2.6, y - 1.6), (x + 2.4, y - 2.0), (x - 0.2, y + 2.2), (x + 2.8, y + 1.6), (x - 3.0, y + 1.2)]
        for a, b in [(0, 1), (0, 2), (1, 2), (2, 3), (1, 3), (0, 4), (2, 4)]:
            ax.plot(*zip(pts[a], pts[b]), color=c, lw=0.5, zorder=3)
        for i, p in enumerate(pts):
            ax.add_patch(Circle(p, 0.75, fc=c if i != 2 else SERIES[1], ec="white", lw=0.3, zorder=4))
    else:         # issue focus: pie
        a0 = 90
        for v, col in zip([0.38, 0.27, 0.2, 0.15], [SERIES[0], SERIES[1], SERIES[2], SERIES[3]]):
            ax.add_patch(Wedge((x, y), 2.5, a0, a0 + 360 * v, fc=col, ec="white", lw=0.4, zorder=3))
            a0 += 360 * v


def fig_framework():
    from matplotlib.patches import Circle, FancyArrowPatch
    WMM, HMM, Y0 = 174, 73, 5.5
    fig = plt.figure(figsize=(WMM * MM, HMM * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, WMM)
    ax.set_ylim(Y0, Y0 + HMM)
    blue, orange = SERIES[0], SERIES[1]
    pw, gap = 30.4, 4.6
    x0 = [1 + i * (pw + gap) for i in range(5)]
    cx = [x + pw / 2 for x in x0]
    yb, yt = 16.5, 68.0
    hh = 6.0
    fs, fs_s = (6.4, 5.6) if LANG == "ja" else (6.2, 5.3)

    # top brackets: physical/institutional side vs. observed side
    for (a, b), t, c in [((x0[0], x0[2] + pw), FW["side"][0], blue), ((x0[3], x0[4] + pw), FW["side"][1], orange)]:
        ax.plot([a + 0.5, a + 0.5, b - 0.5, b - 0.5], [yt + 3.2, yt + 5.0, yt + 5.0, yt + 3.2], color=c, lw=0.7)
        ax.text((a + b) / 2, yt + 6.6, t, ha="center", va="bottom", fontsize=6.6, color=c, fontweight="bold")

    for i in range(5):
        c, fc = (blue, "#f2f6fc") if i < 3 else (orange, "#fdf3ed")
        ax.add_patch(FancyBboxPatch((x0[i], yb), pw, yt - yb, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=fc, ec=c, lw=0.8, zorder=1))
        ax.add_patch(FancyBboxPatch((x0[i], yt - hh), pw, hh, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=c, ec=c, lw=0.8, zorder=2))
        ax.add_patch(plt.Rectangle((x0[i], yt - hh), pw, hh / 2, fc=c, ec="none", zorder=2))
        ax.text(cx[i], yt - hh / 2, FW["head"][i], ha="center", va="center", fontsize=6.8, color="white",
                fontweight="bold", zorder=3)
        if i < 4:
            ym = (yb + yt - hh) / 2
            ax.add_patch(FancyArrowPatch((x0[i] + pw + 0.5, ym), (x0[i + 1] - 0.5, ym), arrowstyle="simple,head_width=7,head_length=6,tail_width=2.6",
                                         fc=INK2 if i != 2 else orange, ec="none", mutation_scale=1, zorder=5))
    # dashed divider between the physical/institutional side and the observed side
    xd = (x0[2] + pw + x0[3]) / 2
    ax.plot([xd, xd], [yb - 2, yt + 2], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)

    body = yt - hh  # top of panel body
    # 1. sources
    _ship(ax, cx[0], 43, 0.95)
    ax.text(cx[0], 26.5, FW["src"], ha="center", va="center", fontsize=fs, linespacing=1.5)

    # 2. five pressure themes
    tc = [SERIES[0], SERIES[2], SERIES[6], SERIES[3], SERIES[7]]
    th_h, th_gap = 5.2, 1.35
    for j, (t, col) in enumerate(zip(FW["th"], tc)):
        y = body - 3.0 - th_h - j * (th_h + th_gap)
        ax.add_patch(FancyBboxPatch((x0[1] + 1.6, y), pw - 3.2, th_h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="white", ec=col, lw=0.6, zorder=3))
        ax.add_patch(FancyBboxPatch((x0[1] + 1.6, y), 5.0, th_h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=col, ec=col, lw=0.6, zorder=4))
        ax.add_patch(plt.Rectangle((x0[1] + 4.6, y), 2.0, th_h, fc=col, ec="none", zorder=4))
        ax.text(x0[1] + 4.1, y + th_h / 2, f"T{j + 1}", ha="center", va="center", fontsize=5.6, color="white",
                fontweight="bold", zorder=5)
        ax.text(x0[1] + 7.6, y + th_h / 2, t, ha="left", va="center", fontsize=fs_s, zorder=5)
    y = body - 3.0 - th_h - 5 * (th_h + th_gap)
    ax.add_patch(FancyBboxPatch((x0[1] + 1.6, y), pw - 3.2, th_h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="none", ec="#9a9993", lw=0.6, ls=(0, (2, 1.5)), zorder=3))
    ax.text(cx[1], y + th_h / 2, FW["t0"], ha="center", va="center", fontsize=fs_s - 0.4, color=INK2, zorder=5)

    # 3. channels: science, regulation, news
    icons = [_doc, _scales, _news]
    for j, ((t, sub), fn) in enumerate(zip(FW["ch"], icons)):
        y = body - 9.0 - j * 13.5
        ax.add_patch(Circle((x0[2] + 6.6, y), 4.6, fc="white", ec=blue, lw=0.6, zorder=2))
        fn(ax, x0[2] + 6.6, y, "#2f4b6e")
        ax.text(x0[2] + 12.2, y + 1.5, t, ha="left", va="center", fontsize=fs, fontweight="bold")
        ax.text(x0[2] + 12.2, y - 1.7, sub, ha="left", va="center", fontsize=fs_s - 0.9, color=INK2)

    # 4. Bluesky discourse: post-interaction network with four edge types
    rng = np.random.default_rng(3)
    ncx, ncy = cx[3], 44.0
    ang = np.linspace(0, 2 * np.pi, 9, endpoint=False) + 0.3
    pts = [(ncx, ncy)] + [(ncx + 10.5 * np.cos(a) * (0.75 + 0.25 * rng.random()),
                          ncy + 8.2 * np.sin(a) * (0.75 + 0.25 * rng.random())) for a in ang]
    edges = [(0, k) for k in range(1, 10)] + [(1, 2), (3, 4), (5, 6), (7, 8), (2, 3), (6, 7), (9, 1)]
    for e, (a, b) in enumerate(edges):
        col = LCOL[LAYERS[e % 4]]
        ax.add_patch(FancyArrowPatch(pts[b], pts[a], arrowstyle="-|>,head_width=0.9,head_length=1.2",
                                     color=col, lw=0.7, shrinkA=3, shrinkB=3.6, mutation_scale=1, zorder=3))
    for k, p in enumerate(pts):
        ax.add_patch(Circle(p, 2.4 if k == 0 else 1.3, fc="#2f4b6e" if k == 0 else "white", ec="#2f4b6e",
                            lw=0.6, zorder=4))
    ax.text(ncx, ncy, FW["posts"], ha="center", va="center", fontsize=4.4 if LANG == "ja" else 4.0,
            color="white", zorder=5, fontweight="bold")
    for j, (lay, t) in enumerate(zip(LAYERS, FW["act"])):
        lx, ly = x0[3] + 2.8 + (j % 2) * 14.2, 25.6 - (j // 2) * 4.6
        ax.plot([lx, lx + 3.4], [ly, ly], color=LCOL[lay], lw=1.4, solid_capstyle="round")
        ax.text(lx + 4.4, ly, t, ha="left", va="center", fontsize=fs_s)

    # 5. social sensing outputs
    for k, t in enumerate(FW["out"]):
        mx, my = x0[4] + 8.2 + (k % 2) * 14.6, body - 11.5 - (k // 2) * 19.5
        ax.add_patch(Circle((mx, my), 5.2, fc="white", ec=orange, lw=0.6, zorder=2))
        _mini(ax, k, mx, my, "#2f4b6e")
        ax.text(mx, my - 8.0, t, ha="center", va="center", fontsize=fs)

    # feedback loop from sensing back to the sources
    ax.add_patch(FancyArrowPatch((cx[4], yb - 0.6), (cx[0], yb - 0.6), connectionstyle="arc3,rad=-0.07",
                                 arrowstyle="-|>,head_width=2.2,head_length=3", color=orange, lw=1.1,
                                 ls=(0, (4, 2.5)), mutation_scale=1, zorder=1))
    ax.text((cx[0] + cx[4]) / 2, 11.0, FW["fb"], ha="center", va="center", fontsize=7, color=orange,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="none"), zorder=6)
    F.save(fig, "fig1_framework")


# ------------------------------------------------------------------ Fig 2 activity (posts and likes)
def fig_activity():
    wk = pd.read_csv(R / "activity_weekly.csv", parse_dates=["week"])
    fig, axes = plt.subplots(2, 1, figsize=(W, 105 * MM), sharex=True)
    for i, (ax, a) in enumerate(zip(axes, ["post", "like"])):
        g = wk[wk["action"] == a].set_index("week").sort_index()
        g = g[g.index >= "2023-01-01"]
        ax.stackplot(g.index, g["new"], g["existing"], colors=[F.NEW_C, F.OLD_C], alpha=0.85, lw=0)
        ax.set_ylabel(L["weekly"] + ("\n（" + L["action"][a] + "）" if LANG == "ja" else f"\n({L['action'][a]})"))
        F.event_lines(ax, labels=(i == 0))
        F.date_axis(ax)
        F.letter(ax, "AB"[i], -0.08)
    axes[0].legend(handles=[Patch(color=F.NEW_C, label=L["new"]), Patch(color=F.OLD_C, label=L["old"])],
                   loc="upper left", bbox_to_anchor=(0.01, 0.62))
    fig.tight_layout()
    F.save(fig, "fig2_activity")


# ------------------------------------------------------------------ Fig 3 pressure themes
def fig_themes():
    ty = pd.read_csv(R / "themes_yearly.csv")
    ty = ty[ty["year"] != "all"].astype({"year": int})
    te = pd.read_csv(R / "themes_engagement.csv").set_index("theme")
    co = pd.read_csv(R / "themes_cooccurrence.csv")
    fig = plt.figure(figsize=(W, 72 * MM))
    a = fig.add_axes([0.08, 0.2, 0.33, 0.72])
    y = np.arange(len(THEMES))
    h = 0.19
    for j, yr in enumerate(YEARS):
        s = ty[ty["year"] == yr].set_index("theme").reindex(THEMES)["share"] * 100
        a.barh(y + (j - 1.5) * h, s, height=h, color=YCOL[yr], label=str(yr), edgecolor="white", lw=0.3)
    a.set_yticks(y, [TSHORT[t] for t in THEMES])
    a.invert_yaxis()
    a.set_xlabel(J["share_th"])
    a.grid(axis="y", visible=False)
    a.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=6.5, handlelength=1)
    F.letter(a, "A", -0.3, 1.02)

    b = fig.add_axes([0.44, 0.2, 0.17, 0.72])
    te = te.reindex(THEMES)
    b.scatter(te["likes_mean"], y, color=SERIES[0], s=22, zorder=3, label=J["likes_mean"])
    b.axvline(pd.read_csv(R / "themes_engagement.csv").set_index("theme").loc["all", "likes_mean"],
              color=INK2, lw=0.6, ls="--")
    b.set_yticks(y, [""] * len(y))
    b.invert_yaxis()
    b.set_xlabel(J["likes_mean"])
    for yi, v, m in zip(y, te["share_liked"] * 100, te["likes_mean"]):
        b.text(m, yi + 0.32, f"{v:.0f}%", ha="center", va="top", fontsize=5.6, color=INK2)
    b.set_xlim(0, te["likes_mean"].max() * 1.25)
    b.grid(axis="y", visible=False)
    F.letter(b, "B", -0.12, 1.02)

    c = fig.add_axes([0.745, 0.2, 0.2, 0.72])
    M = pd.DataFrame(np.nan, index=THEMES, columns=THEMES)
    for r in co.itertuples():
        M.loc[r.a, r.b] = M.loc[r.b, r.a] = r.lift
    lg = np.log2(M.to_numpy(dtype=float))
    cmap = LinearSegmentedColormap.from_list("d", ["#1c5cab", "#cde2fb", "#f0efec", "#f6c7c1", "#b52f2f"])
    im = c.imshow(np.ma.masked_invalid(lg), cmap=cmap, vmin=-1.7, vmax=1.7)
    c.set_xticks(range(6), [TSHORT[t] for t in THEMES], rotation=60, ha="right", fontsize=6)
    c.set_yticks(range(6), [TSHORT[t] for t in THEMES], fontsize=6)
    for i in range(6):
        for j in range(6):
            if i != j:
                c.text(j, i, f"{M.iloc[i, j]:.1f}", ha="center", va="center", fontsize=5.6,
                       color="white" if abs(lg[i, j]) > 1.1 else INK)
    c.grid(False)
    cb = fig.colorbar(im, ax=c, fraction=0.046, pad=0.03, ticks=np.log2([0.5, 1, 2, 3]))
    cb.ax.set_yticklabels(["0.5", "1", "2", "3"], fontsize=6)
    cb.set_label(J["lift"], fontsize=6.5)
    F.letter(c, "C", -0.62, 1.02)
    F.save(fig, "fig3_themes")


# ------------------------------------------------------------------ Fig 4 engagement + network structure
def fig_structure():
    posts = pd.read_parquet(cfg.path("processed", "posts.parquet"))
    posts["year"] = posts["timestamp"].dt.year
    ny = pd.read_csv(R / "network_yearly.csv")
    fig, axes = plt.subplots(1, 4, figsize=(W, 52 * MM))
    ax = axes[0]
    for y in YEARS:
        v = posts.loc[posts["year"] == y, "like_count"].dropna().astype(int)
        c = v[v >= 1].value_counts().sort_index()
        ax.scatter(c.index, c.values, s=4, marker=YMARK[y], color=YCOL[y], alpha=0.75, lw=0, label=str(y))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(L["dist"]["likes_per_post"])
    ax.set_ylabel(L["count"])
    ax.legend(fontsize=6, markerscale=1.6, handletextpad=0.1, loc="upper right")
    F.letter(ax, "A", -0.3)
    for i, (ax, col, lab) in enumerate(zip(axes[1:], ["clustering", "density", "avg_shortest_path"],
                                           [J["clus"], J["dens"], J["spl"]])):
        for l in (["like", "repost"] if col == "clustering" else LAYERS):
            g = ny[ny["layer"] == l].sort_values("year")
            ax.plot(g["year"], g[col], color=LCOL[l], marker=LMARK[l], ms=3.2, lw=1.1, label=L["layer"][l])
            if col == "clustering":
                ax.plot(g["year"], g["clustering_random"], color=LCOL[l], marker=LMARK[l], ms=2.5, lw=0.8, ls="--",
                        mfc="white")
        if col == "density":
            ax.set_yscale("log")
        ax.set_xticks(YEARS, [f"'{str(v)[2:]}" for v in YEARS])
        ax.set_ylabel(lab)
        F.letter(ax, "BCD"[i], -0.3)
    h = [Line2D([], [], color=LCOL[l], marker=LMARK[l], ms=3.5, label=L["layer"][l]) for l in LAYERS]
    h += [Line2D([], [], color=INK2, ls="--", lw=0.8, label=J["rnd"])]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.6, -0.1), fontsize=6.5)
    fig.tight_layout()
    F.save(fig, "fig4_structure")


# ------------------------------------------------------------------ Fig 5 sources + neighbourhoods
def fig_sources_neigh():
    from scipy.stats import gaussian_kde
    b = pd.read_csv(R / "domains_bias_yearly.csv")
    f = pd.read_csv(R / "domains_fact_yearly.csv")
    pts = pd.read_parquet(cfg.path("processed", "neighbourhood_pone.parquet"))
    fig = plt.figure(figsize=(W, 62 * MM))
    specs = [(b, "bias", ["left", "center", "right"], ["#2a78d6", "#b9b8b3", "#e34948"], L["bias_t"]),
             (f, "fact", ["high", "mixed", "low"], ["#1baf7a", "#eda100", "#e34948"], L["fact_t"])]
    for k, (df, col, cats, colors, title) in enumerate(specs):
        ax = fig.add_axes([0.06 + k * 0.215, 0.3, 0.17, 0.58])
        piv = df.pivot(index="year", columns=col, values="links").reindex(index=YEARS, columns=cats).fillna(0)
        sh = piv.div(piv.sum(axis=1), axis=0) * 100
        left = np.zeros(len(sh))
        for cat, colr in zip(cats, colors):
            ax.barh([str(v) for v in sh.index], sh[cat], left=left, color=colr, edgecolor="white", height=0.62,
                    label=L["bias" if col == "bias" else "fact"][cat])
            left += sh[cat].to_numpy()
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        if k == 1:
            ax.set_yticklabels([])
        ax.set_xlabel(L["share_links"], fontsize=6.5)
        ax.set_title(title.replace(" of news", "\nof news"), fontsize=6.8)
        ax.grid(False)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=5.8, handlelength=0.9,
                  columnspacing=0.6)
        F.letter(ax, "AB"[k], -0.3 if k == 0 else -0.08)
    xx, yy = np.meshgrid(np.linspace(-1.1, 1.1, 120), np.linspace(-1.1, 1.1, 120))
    for k, o in enumerate(["bias", "issue"]):
        ax = fig.add_axes([0.575 + k * 0.215, 0.3, 0.16, 0.58])
        g = pts[(pts["opinion"] == o) & (pts["layer"] == "like")]
        rng = np.random.default_rng(0)
        x = g["x"].to_numpy() + rng.normal(0, 0.02, len(g))
        y = g["x_neigh"].to_numpy() + rng.normal(0, 0.02, len(g))
        z = gaussian_kde(np.vstack([x, y]), bw_method=0.25)(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        ax.imshow(z, origin="lower", extent=[-1.1, 1.1, -1.1, 1.1], cmap="inferno", aspect="equal")
        ax.grid(False)
        lab = L["bias_axis"] if o == "bias" else L["issue_axis2"]
        ax.set_xticks([-1, 0, 1], lab, fontsize=5.6)
        ax.set_yticks([-1, 0, 1], lab, fontsize=5.6)
        if k == 1:
            ax.yaxis.tick_right()
        ax.set_xlabel(L["user_op"], fontsize=6.5)
        if k == 0:
            ax.set_ylabel(L["neigh_op"], fontsize=6.5)
        ttl = (("政治的傾向" if LANG == "ja" else "News-source bias") if o == "bias"
               else ("論点の焦点" if LANG == "ja" else "Issue focus"))
        ax.set_title(f"{ttl}（n={len(g):,}）" if LANG == "ja" else f"{ttl} (n={len(g):,})", fontsize=7)
        F.letter(ax, "CD"[k], -0.45 if k == 0 else -0.12)
    F.save(fig, "fig5_sources_neigh")


# ------------------------------------------------------------------ supplementary figures
def supplementary():
    F.OUT = OUT / "supp"
    F.fig_activity()
    F.fig_distributions(["reposts_per_post", "likes_per_post", "quotes_per_post", "replies_per_post"], "figS2_post_dist", "ABCD")
    F.fig_distributions(["posts_per_user", "likes_given_per_user", "reposts_made_per_user", "followers_of_authors"],
                        "figS3_user_dist", "ABCD")
    F.fig_network_monthly()
    F.fig_network_yearly()
    F.fig_neighbourhood()
    cl = pd.read_csv(R / "topic_clusters.csv").set_index("topic")["cluster"]
    names = ({int(cl["ports"]): "港湾・健康", int(cl["LNG"]): "燃料・船種", int(cl["IMO"]): "気候ガバナンス",
              int(cl["ecosystem"]): "海洋生態系"} if LANG == "ja"
             else {int(cl["ports"]): "Ports and health", int(cl["LNG"]): "Fuels and vessels",
                   int(cl["IMO"]): "Climate governance", int(cl["ecosystem"]): "Marine ecosystems"})
    F.fig_issues(names)


if __name__ == "__main__":
    F.style()
    fig_framework()
    fig_activity()
    fig_themes()
    fig_structure()
    fig_sources_neigh()
    supplementary()
