"""Temporal network analysis (Section 16) and event windows (Section 17, H3)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from .bridging import cross_community_share, ei_index
from .build import to_digraph, undirected
from .community import leiden, modularity
from .metrics import freeman_centralization

log = logging.getLogger("shipsense")


def _naive(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(None) if getattr(ts.dt, "tz", None) is not None else ts


def snapshot_metrics(edges: pd.DataFrame, users: pd.DataFrame, part: dict, seed: int = 42) -> dict:
    G = to_digraph(edges, users)
    U = undirected(G)
    n = G.number_of_nodes()
    out = {"nodes": n, "edges": G.number_of_edges(), "interactions": len(edges),
           "density": (G.number_of_edges() / (n * (n - 1))) if n > 1 else np.nan,
           "degree_centralization": freeman_centralization(U),
           "cross_community_share": cross_community_share(U, part) if U.number_of_edges() else np.nan}
    out["ei_domain"] = ei_index(G, "domain")[0] if G.number_of_edges() else np.nan
    if U.number_of_edges() >= 3:
        p = leiden(U, seed=seed)
        out["modularity"] = modularity(U, p)
        out["n_communities"] = len(set(p.values()))
    else:
        out["modularity"], out["n_communities"] = np.nan, np.nan
    return out


def monthly_snapshots(posts: pd.DataFrame, edges: pd.DataFrame, users: pd.DataFrame, part: dict,
                      freq: str = "MS", seed: int = 42) -> pd.DataFrame:
    pfreq = {"MS": "M", "M": "M", "W": "W", "W-MON": "W", "D": "D", "QS": "Q"}.get(freq, "M")
    posts = posts.assign(_p=_naive(posts["timestamp"]).dt.to_period(pfreq))
    edges = edges.assign(_p=_naive(edges["timestamp"]).dt.to_period(pfreq))
    dom = users.set_index("did")["domain"]
    tg_cols = [c for c in posts if c.startswith("tg_")]
    rows = []
    for period, pp in posts.groupby("_p"):
        ee = edges[edges["_p"] == period]
        r = {"period": period.to_timestamp(), "posts": len(pp), "active_users": pp["author_did"].nunique()}
        r.update(snapshot_metrics(ee, users, part, seed))
        comp = pp["author_did"].drop_duplicates().map(dom).value_counts(normalize=True)
        r.update({f"authors_{k}": v for k, v in comp.items()})
        r.update({f"topic_{c[3:]}": pp[c].mean() for c in tg_cols})
        if "stance" in pp:
            r.update({f"stance_{k}": v for k, v in pp["stance"].value_counts(normalize=True).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def daily_series(posts: pd.DataFrame, edges: pd.DataFrame, users: pd.DataFrame, part: dict) -> pd.DataFrame:
    dom = users.set_index("did")["domain"]
    p = posts.assign(day=_naive(posts["timestamp"]).dt.floor("D"))
    e = edges.assign(day=_naive(edges["timestamp"]).dt.floor("D"))
    e["cross_domain"] = e["src"].map(dom).fillna("unknown") != e["dst"].map(dom).fillna("unknown")
    e["cross_comm"] = e["src"].map(part) != e["dst"].map(part)
    tg_cols = [c for c in p if c.startswith("tg_")]
    d = p.groupby("day").agg(posts=("uri", "size"), users=("author_did", "nunique"),
                             **{f"topic_{c[3:]}": (c, "mean") for c in tg_cols})
    de = e.groupby("day").agg(interactions=("src", "size"), cross_domain_share=("cross_domain", "mean"),
                              cross_community_share=("cross_comm", "mean"))
    idx = pd.date_range(min(d.index.min(), de.index.min() if len(de) else d.index.min()),
                        max(d.index.max(), de.index.max() if len(de) else d.index.max()), freq="D")
    out = d.join(de, how="outer").reindex(idx)
    out[["posts", "users", "interactions"]] = out[["posts", "users", "interactions"]].fillna(0)
    out.index.name = "day"
    return out.reset_index()


def load_events(path) -> pd.DataFrame:
    ev = pd.read_csv(path, comment="#")
    ev["date"] = pd.to_datetime(ev["date"])
    return ev


def event_windows(events: pd.DataFrame, posts: pd.DataFrame, edges: pd.DataFrame, users: pd.DataFrame,
                  part: dict, daily: pd.DataFrame, window: int = 30, period=None, seed: int = 42
                  ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per-event pre/post comparison. Returns (per-event table, event-study
    long frame, pooled test results across events)."""
    pts, ets = _naive(posts["timestamp"]), _naive(edges["timestamp"])
    dly = daily.set_index("day")
    rows, study = [], []
    start, end = (period[0].tz_convert(None), period[1].tz_convert(None)) if period else (pts.min(), pts.max())
    for ev in events.itertuples(index=False):
        t0 = pd.Timestamp(ev.date)
        pre = (t0 - pd.Timedelta(days=window), t0)
        post = (t0, t0 + pd.Timedelta(days=window + 1))
        complete = pre[0] >= start and post[1] <= end
        r = {"event_id": ev.event_id, "date": t0.date(), "label": ev.label, "event_type": ev.event_type,
             "window_complete": complete}
        for tag, (a, b) in (("pre", pre), ("post", post)):
            pp = posts[(pts >= a) & (pts < b)]
            ee = edges[(ets >= a) & (ets < b)]
            m = snapshot_metrics(ee, users, part, seed)
            r.update({f"{tag}_posts": len(pp), f"{tag}_users": pp["author_did"].nunique(),
                      **{f"{tag}_{k}": v for k, v in m.items()}})
        for k in ("posts", "users", "interactions", "density", "cross_community_share", "ei_domain", "modularity"):
            r[f"delta_{k}"] = r[f"post_{k}"] - r[f"pre_{k}"]
        # daily-level test (pre vs post daily values)
        for col in ("posts", "interactions", "cross_domain_share"):
            a = dly.loc[pre[0]:pre[1] - pd.Timedelta(days=1), col].dropna() if col in dly else pd.Series(dtype=float)
            b = dly.loc[post[0]:post[1] - pd.Timedelta(days=1), col].dropna() if col in dly else pd.Series(dtype=float)
            if len(a) >= 3 and len(b) >= 3:
                r[f"mwu_p_{col}"] = stats.mannwhitneyu(b, a, alternative="greater").pvalue
        rows.append(r)
        seg = dly.loc[pre[0]:post[1] - pd.Timedelta(days=1)].copy()
        seg["rel_day"] = (seg.index - t0).days
        seg["event_id"] = ev.event_id
        study.append(seg.reset_index())
    table = pd.DataFrame(rows)
    pooled = {}
    ok = table[table["window_complete"]] if len(table) else table
    for k in ("posts", "interactions", "density", "cross_community_share", "ei_domain"):
        d = ok[f"delta_{k}"].dropna() if len(ok) else pd.Series(dtype=float)
        if len(d) >= 3 and (d != 0).any():
            w = stats.wilcoxon(d, alternative="greater")
            pooled[k] = {"n_events": len(d), "median_delta": float(d.median()), "wilcoxon_p_greater": float(w.pvalue)}
        else:
            pooled[k] = {"n_events": len(d), "median_delta": float(d.median()) if len(d) else np.nan,
                         "wilcoxon_p_greater": np.nan, "note": "fewer than 3 complete events"}
    return table, pd.concat(study, ignore_index=True) if study else pd.DataFrame(), pooled
