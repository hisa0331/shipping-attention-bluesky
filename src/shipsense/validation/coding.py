"""Validation 1 (Section 21): manual coding sample, inter-coder reliability and
accuracy of the automatic classifiers against the human gold standard.

Workflow
  1. `shipsense validate sample`  -> data/validation/coder_<k>.csv (blind) + master
  2. coders fill columns relevance / actor_type / topic_group / stance
  3. optional: adjudicate disagreements in data/validation/adjudicated.csv
  4. `shipsense validate score`   -> results/validation/*
"""
from __future__ import annotations

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)

from ..config import Config
from ..io import read_parquet, write_csv, write_json
from ..nlp.stance import STANCE_LABELS

log = logging.getLogger("shipsense")

CODE_VARS = ["relevance", "actor_type", "topic_group", "stance"]

CODEBOOK = """# Coding instructions (codebook v1)

Code each post independently; do not consult other coders or the automatic labels.

relevance   1 = the post substantively concerns emissions / pollution from ships,
                shipping or ports (incl. regulation, technology, health, climate);
            0 = irrelevant (fandom "shipping", parcel shipping, unrelated "port", ...)
actor_type  account type of the AUTHOR (see profile description):
            researcher | health_professional | ngo | activist | media | government |
            maritime_industry | port | energy_industry | general_user | other
topic_group main theme of the post (one):
            pollutant | health | climate_env | technology | governance |
            place_justice | vessel_type | none
stance      stance toward mitigating shipping emissions:
            supportive | critical | neutral_informational | uncertain
            (criticism of *weak* regulation, e.g. "watered down", = supportive)
"""


# ------------------------------------------------------------------ sampling
def primary_topic_group(groups: list, topics: list, group_of: dict) -> str:
    if not topics:
        return "none"
    counts = pd.Series([group_of.get(t, "other") for t in topics]).value_counts()
    return counts.index[0]


def export_sample(cfg: Config) -> pd.DataFrame:
    v = cfg["validation"]
    seed = cfg["project"]["seed"]
    allp = read_parquet(cfg.path("processed", "posts_all.parquet"))
    lang = cfg["language"]["primary"]
    nlp_p = cfg.path("processed", "posts_nlp.parquet")
    pos = read_parquet(nlp_p) if nlp_p.exists() else read_parquet(cfg.path("processed", "posts.parquet"))
    users = read_parquet(cfg.path("processed", "users.parquet")).set_index("did")
    kw = cfg.keywords()
    group_of = {t: g for g, ts in kw["topic_groups"].items() for t in ts}

    s_pos = pos.sample(min(v["sample_size"], len(pos)), random_state=seed)
    neg_pool = allp[~allp["in_core"] & (allp["lang"] == lang)]
    s_neg = neg_pool.sample(min(v["include_negative_candidates"], len(neg_pool)), random_state=seed)
    s = pd.concat([s_pos.assign(sample_stratum="core"), s_neg.assign(sample_stratum="rejected_candidate")],
                  ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

    master = pd.DataFrame({
        "code_id": [f"V{i:04d}" for i in range(len(s))], "uri": s["uri"], "sample_stratum": s["sample_stratum"],
        "auto_relevance": s["in_core"].astype(int),
        "auto_actor_type": s["author_did"].map(users["actor_type"]) if "actor_type" in users else None,
        "auto_topic_group": [primary_topic_group(g, t, group_of) if isinstance(t, list) else None
                             for g, t in zip(s.get("topic_groups", [None] * len(s)), s.get("topics", [None] * len(s)))],
        "auto_stance": s["stance"] if "stance" in s else None,
    })
    blind = pd.DataFrame({
        "code_id": master["code_id"], "uri": s["uri"],
        "post_url": s["uri"].map(_web_url), "author_handle": s["handle"],
        "author_description": s["author_did"].map(users["description"]) if "description" in users else "",
        "text": s["text"], "link_title": s["link_title"],
        **{c: "" for c in CODE_VARS}, "notes": "",
    })
    vd = cfg.path("validation", mkdir=True)
    vd.mkdir(parents=True, exist_ok=True)
    write_csv(master, vd / "sample_master.csv")
    for k in range(1, v["n_coders"] + 1):
        write_csv(blind, vd / f"coder_{k}.csv")
    (vd / "CODEBOOK.md").write_text(CODEBOOK, encoding="utf-8")
    return master


def _web_url(uri: str) -> str:
    try:
        did, _, rkey = uri[5:].split("/")
        return f"https://bsky.app/profile/{did}/post/{rkey}"
    except ValueError:
        return ""


# ----------------------------------------------------------- reliability
def krippendorff_alpha_nominal(data: np.ndarray) -> float:
    """data: coders x units array (object), NaN/None = missing."""
    units = []
    for j in range(data.shape[1]):
        vals = [x for x in data[:, j] if x is not None and not (isinstance(x, float) and np.isnan(x)) and x != ""]
        if len(vals) >= 2:
            units.append(vals)
    if not units:
        return np.nan
    cats = sorted({v for u in units for v in u}, key=str)
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        m = len(u)
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[idx[u[a]], idx[u[b]]] += 1 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return np.nan
    d_o = n - np.trace(o)
    d_e = (n * n - (n_c ** 2).sum()) / (n - 1)
    return float(1 - d_o / d_e) if d_e > 0 else 1.0


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().replace({"": np.nan, "nan": np.nan, "none": np.nan})


def reliability(coders: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    merged = coders[0][["code_id"]]
    for k, c in enumerate(coders):
        merged = merged.merge(c[["code_id"] + CODE_VARS].rename(columns={v: f"{v}_{k}" for v in CODE_VARS}),
                              on="code_id", how="outer")
    for var in CODE_VARS:
        cols = [f"{var}_{k}" for k in range(len(coders))]
        vals = merged[cols].apply(_norm)
        kappas = []
        for a, b in combinations(cols, 2):
            d = vals[[a, b]].dropna()
            if len(d):
                kappas.append(cohen_kappa_score(d[a], d[b]))
        d_all = vals.dropna()
        rows.append({"variable": var, "n_units": int(vals.notna().sum(axis=1).ge(2).sum()),
                     "percent_agreement": float((d_all.nunique(axis=1) == 1).mean()) if len(d_all) else np.nan,
                     "cohen_kappa_mean": float(np.mean(kappas)) if kappas else np.nan,
                     "krippendorff_alpha": krippendorff_alpha_nominal(vals.T.to_numpy(dtype=object))})
    return pd.DataFrame(rows)


def gold_standard(coders: list[pd.DataFrame], adjudicated: pd.DataFrame | None) -> pd.DataFrame:
    """Adjudicated labels where present, else labels on which all coders agree."""
    base = coders[0][["code_id", "uri"]].copy()
    for var in CODE_VARS:
        vals = pd.concat([_norm(c.set_index("code_id")[var]) for c in coders], axis=1)
        agree = vals.nunique(axis=1, dropna=True).eq(1) & vals.notna().all(axis=1)
        base[var] = base["code_id"].map(vals.iloc[:, 0].where(agree))
    if adjudicated is not None and len(adjudicated):
        adj = adjudicated.set_index("code_id") if "code_id" in adjudicated else adjudicated.set_index("uri")
        key = "code_id" if "code_id" in adjudicated else "uri"
        for var in CODE_VARS:
            if var in adj:
                a = base[key].map(_norm(adj[var]))
                base[var] = a.fillna(base[var])
    return base


def auto_vs_gold(master: pd.DataFrame, gold: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    m = master.merge(gold, on=["code_id", "uri"])
    rows, reports = [], {}
    for var in CODE_VARS:
        auto = f"auto_{var}"
        if auto not in m:
            continue
        sub = m if var == "relevance" else m[m["relevance"].astype(str).isin(["1", "1.0"])]
        d = sub[[auto, var]].dropna()
        if d.empty:
            continue
        y_true, y_pred = d[var].astype(str).str.replace(".0", "", regex=False), \
            d[auto].astype(str).str.lower().str.replace(".0", "", regex=False)
        rows.append({"variable": var, "n": len(d), "accuracy": accuracy_score(y_true, y_pred),
                     "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                     "cohen_kappa_auto_gold": cohen_kappa_score(y_true, y_pred)})
        labels = sorted(set(y_true) | set(y_pred))
        reports[var] = {"report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
                        "labels": labels, "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
    # relevance filter precision and (estimated) recall
    if "relevance" in m:
        rel = m.dropna(subset=["relevance"])
        core = rel[rel["sample_stratum"] == "core"]
        rej = rel[rel["sample_stratum"] == "rejected_candidate"]
        reports["relevance_filter"] = {
            "precision_core": float((core["relevance"].astype(str).str[0] == "1").mean()) if len(core) else np.nan,
            "relevant_share_among_rejected": float((rej["relevance"].astype(str).str[0] == "1").mean()) if len(rej) else np.nan,
            "note": "recall is estimated from the rejected-candidate stratum; weight by stratum sizes for population estimates",
        }
    return pd.DataFrame(rows), reports


def score(cfg: Config) -> dict:
    vd = cfg.path("validation")
    coder_files = sorted(vd.glob("coder_*.csv"))
    coders = [pd.read_csv(f, dtype=str) for f in coder_files]
    if len(coders) < 2:
        raise SystemExit("need at least two coded files data/validation/coder_*.csv")
    out = cfg.path("results", "validation", mkdir=True)
    rel = reliability(coders)
    write_csv(rel, out / "intercoder_reliability.csv")
    adj_p = vd / "adjudicated.csv"
    gold = gold_standard(coders, pd.read_csv(adj_p, dtype=str) if adj_p.exists() else None)
    write_csv(gold, vd / "gold_standard.csv")
    master = pd.read_csv(vd / "sample_master.csv", dtype=str)
    perf, reports = auto_vs_gold(master, gold)
    write_csv(perf, out / "auto_vs_human.csv")
    write_json(out / "auto_vs_human_detail.json", reports)
    return {"reliability": rel.to_dict("records"), "performance": perf.to_dict("records")}
