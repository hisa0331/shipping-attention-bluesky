"""Burden-theme analysis (config/pressure_themes.yaml; Table 1, Fig. 2 of the paper).

Outputs (results/pone/):
  themes_yearly.csv        share of posts per theme per year (+ posts, authors)
  themes_engagement.csv    likes / reposts per post by theme (mean, median, share with >=1 like)
  themes_cooccurrence.csv  pairwise co-occurrence (count, lift) of themes within posts
  themes_multi.json        share of posts that mention >= 2 pressure themes, per year
    python scripts/collection_analysis.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shipsense.config import load_config, load_yaml  # noqa: E402
from shipsense.io import read_parquet, write_csv  # noqa: E402
from shipsense.preprocessing.filtering import analysis_text  # noqa: E402
from shipsense.terms import TermMatcher  # noqa: E402

cfg = load_config()
OUT = cfg.path("results", "pone")
TH = load_yaml(ROOT / "config" / "pressure_themes.yaml")["themes"]
YEARS = [2023, 2024, 2025, 2026]
PRESSURE = ["T1_air_health", "T2_discharges", "T3_physical", "T4_fuels", "T5_governance"]


def main():
    p = read_parquet(cfg.path("processed", "posts.parquet"))
    p = p[p["year"].isin(YEARS)].copy()
    text = analysis_text(p, True)
    for k, spec in TH.items():
        m = TermMatcher(spec["terms"])
        p[k] = [m.search(t) for t in text]
    p["n_pressure"] = p[PRESSURE].sum(axis=1)
    p[["uri", "year"] + list(TH) + ["n_pressure"]].to_parquet(cfg.path("processed", "post_themes.parquet"), index=False)

    rows = []
    for y in YEARS + ["all"]:
        g = p if y == "all" else p[p["year"] == y]
        for k in TH:
            rows.append({"year": y, "theme": k, "posts": int(g[k].sum()), "share": float(g[k].mean()),
                         "authors": int(g.loc[g[k], "author_did"].nunique()), "n_year": len(g)})
    write_csv(pd.DataFrame(rows), OUT / "themes_yearly.csv")

    eng = []
    for k in TH:
        g = p[p[k]]
        lk, rp = g["like_count"].astype(float), g["repost_count"].astype(float)
        eng.append({"theme": k, "posts": len(g), "likes_mean": lk.mean(), "likes_median": lk.median(),
                    "likes_p90": lk.quantile(0.9), "share_liked": float((lk > 0).mean()),
                    "reposts_mean": rp.mean(), "reposts_median": rp.median(), "likes_total": lk.sum()})
    base = p["like_count"].astype(float)
    eng.append({"theme": "all", "posts": len(p), "likes_mean": base.mean(), "likes_median": base.median(),
                "likes_p90": base.quantile(0.9), "share_liked": float((base > 0).mean()),
                "reposts_mean": p["repost_count"].astype(float).mean(),
                "reposts_median": p["repost_count"].astype(float).median(), "likes_total": base.sum()})
    write_csv(pd.DataFrame(eng), OUT / "themes_engagement.csv")

    co = []
    N = len(p)
    for a, b in combinations(list(TH), 2):
        n_ab = int((p[a] & p[b]).sum())
        co.append({"a": a, "b": b, "count": n_ab,
                   "lift": n_ab * N / (p[a].sum() * p[b].sum()) if p[a].sum() and p[b].sum() else np.nan,
                   "jaccard": n_ab / int((p[a] | p[b]).sum()) if (p[a] | p[b]).any() else np.nan})
    write_csv(pd.DataFrame(co), OUT / "themes_cooccurrence.csv")

    multi = {str(y): {"any_pressure": float((p.loc[p["year"] == y, "n_pressure"] >= 1).mean()),
                      "multi_pressure": float((p.loc[p["year"] == y, "n_pressure"] >= 2).mean()),
                      "multi_among_any": float((p.loc[p["year"] == y, "n_pressure"] >= 2).sum()
                                               / max((p.loc[p["year"] == y, "n_pressure"] >= 1).sum(), 1))}
             for y in YEARS}
    multi["all"] = {"any_pressure": float((p["n_pressure"] >= 1).mean()),
                    "multi_pressure": float((p["n_pressure"] >= 2).mean()),
                    "multi_among_any": float((p["n_pressure"] >= 2).sum() / max((p["n_pressure"] >= 1).sum(), 1)),
                    "no_theme_incl_climate": float((p[list(TH)].sum(axis=1) == 0).mean())}
    (OUT / "themes_multi.json").write_text(json.dumps(multi, indent=1))
    t = pd.DataFrame(rows)
    print(t.pivot(index="theme", columns="year", values="share").round(3))
    print(pd.DataFrame(eng).round(2).to_string())
    print(pd.DataFrame(co).sort_values("lift", ascending=False).round(2).to_string())
    print(json.dumps(multi, indent=1))


if __name__ == "__main__":
    main()
