"""Tests for hypotheses H1–H5 (Section 18). Requires the network, nlp and
temporal stages. Writes results/hypotheses/hypotheses.json and a Markdown summary.

Each hypothesis is operationalised with a pre-specified statistic; the
decision rules below should be pre-registered together with events.csv.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score

from ..config import Config
from ..io import read_parquet, write_json
from ..network.pipeline import load_inputs

log = logging.getLogger("shipsense")
ALPHA = 0.05
FOCAL_DOMAINS = ["science", "policy", "industry", "environmental", "media"]


def _read_json(p):
    return json.loads(p.read_text()) if p.exists() else {}


def cramers_v(ct: pd.DataFrame) -> tuple[float, float, int]:
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan, int(ct.to_numpy().sum())
    chi2, p, *_ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), float(p), int(n)


# ------------------------------------------------------------------- H1
def h1(nodes: pd.DataFrame, summary: dict, n_perm: int = 1000, seed: int = 42) -> dict:
    """Communities correspond to actor domains.
    Stats: NMI(community, domain) among classified focal-domain nodes, with a
    label-permutation p-value; domain assortativity; modularity z vs null."""
    d = nodes[nodes["domain"].isin(FOCAL_DOMAINS) & nodes["community"].notna()]
    res = {"n_classified_nodes": len(d)}
    if len(d) >= 10 and d["domain"].nunique() > 1:
        obs = normalized_mutual_info_score(d["community"], d["domain"])
        rng = np.random.default_rng(seed)
        perm = np.array([normalized_mutual_info_score(d["community"], rng.permutation(d["domain"].to_numpy()))
                         for _ in range(n_perm)])
        res.update(nmi_community_domain=obs, nmi_perm_mean=float(perm.mean()),
                   p_perm=float((np.sum(perm >= obs) + 1) / (n_perm + 1)))
        purity = d.groupby("community")["domain"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
        res["mean_domain_purity_of_communities"] = float(purity.mean())
    gm = summary.get("graph_metrics", {})
    res["domain_assortativity"] = gm.get("domain_assortativity")
    res["modularity"] = gm.get("modularity")
    res["modularity_null"] = summary.get("modularity_null")
    mn = res["modularity_null"] or {}
    # z-score rather than the empirical p: with n null graphs p cannot fall below 1/(n+1)
    res["supported"] = bool(res.get("p_perm", 1) < ALPHA and (mn.get("z") or 0) > 1.96
                            and (res["domain_assortativity"] or 0) > 0)
    res["rule"] = "NMI(community, domain) > permutation null (p<.05) AND modularity z > 1.96 vs rewired null AND domain assortativity > 0"
    return res


# ------------------------------------------------------------------- H2
def h2(bridging: pd.DataFrame, conc: pd.DataFrame) -> dict:
    """Science–policy connection concentrated in few high-betweenness actors.
    Stats: share of science–policy subset betweenness held by the top 1% / top 10
    nodes, Gini, and number of nodes needed to reach 50% of it."""
    col = "btw_science_policy"
    res = {}
    if col not in bridging or bridging[col].sum() == 0:
        return {"supported": None, "note": "no shortest paths between science and policy nodes"}
    v = np.sort(bridging[col].to_numpy())[::-1]
    cum = np.cumsum(v) / v.sum()
    row = conc[conc["pair"] == "science_policy"].iloc[0].to_dict() if len(conc) else {}
    res.update(row)
    res["n_nodes_for_50pct"] = int(np.searchsorted(cum, 0.5) + 1)
    res["share_of_path_nodes_for_50pct"] = res["n_nodes_for_50pct"] / max(int((v > 0).sum()), 1)
    top = bridging.sort_values(col, ascending=False).head(10)
    res["top_bridges"] = top[["label", "actor_type", "domain", col, "betweenness"]].to_dict("records")
    res["top_bridges_actor_types"] = top["actor_type"].value_counts().to_dict()
    res["supported"] = bool(row.get("top1pct_share", 0) >= 0.5)
    res["rule"] = "top 1% of nodes hold >= 50% of science-policy subset betweenness"
    return res


# ------------------------------------------------------------------- H3
def h3(pooled: dict, events: pd.DataFrame | None) -> dict:
    res = {"pooled_tests": pooled}
    d, c = pooled.get("density", {}), pooled.get("cross_community_share", {})
    pd_, pc = d.get("wilcoxon_p_greater"), c.get("wilcoxon_p_greater")
    res["supported"] = None if pd_ is None or pc is None or np.isnan(pd_) or np.isnan(pc) else bool(pd_ < ALPHA and pc < ALPHA)
    if events is not None and len(events):
        res["per_event"] = events[["event_id", "label", "window_complete", "delta_posts", "delta_density",
                                   "delta_cross_community_share"]].to_dict("records")
    res["rule"] = "post-event > pre-event density AND cross-community share (Wilcoxon signed-rank over events, p<.05)"
    return res


# ------------------------------------------------------------------- H4
def h4(cooc: pd.DataFrame, topic_nodes: pd.DataFrame, group_of: dict) -> dict:
    """Health topics: distinct (higher within-health association than
    health–other) but partially connected (>=1 significant health–port/pollutant edge)."""
    if cooc.empty:
        return {"supported": None, "note": "no topic co-occurrence edges"}
    c = cooc.copy()
    c["ga"], c["gb"] = c["topic_a"].map(group_of), c["topic_b"].map(group_of)
    hh = c[(c["ga"] == "health") & (c["gb"] == "health")]
    ho = c[(c["ga"] == "health") ^ (c["gb"] == "health")]
    other = np.where(ho["ga"] == "health", ho["topic_b"], ho["topic_a"])
    ho = ho.assign(other=other, other_group=[group_of.get(t) for t in other])
    res = {"n_health_health_edges": len(hh), "n_health_other_edges": len(ho),
           "mean_log_lift_within_health": float(np.log(hh["lift"]).mean()) if len(hh) else np.nan,
           "mean_log_lift_health_other": float(np.log(ho["lift"]).mean()) if len(ho) else np.nan}
    if len(hh) >= 2 and len(ho) >= 2:
        res["mwu_p_within_gt_between"] = float(stats.mannwhitneyu(np.log(hh["lift"]), np.log(ho["lift"]),
                                                                  alternative="greater").pvalue)
    link = ho[ho["significant"] & (ho["other"].isin(["ports", "coastal_communities"]) | (ho["other_group"] == "pollutant"))]
    res["significant_health_port_or_pollutant_edges"] = link[["topic_a", "topic_b", "count", "lift"]].to_dict("records")
    hn = topic_nodes[topic_nodes["topic"].map(group_of) == "health"]
    res["health_topic_communities"] = hn.set_index("topic")["topic_community"].to_dict()
    if len(hn):
        dom = hn["topic_community"].mode().iat[0]
        comm = topic_nodes[topic_nodes["topic_community"] == dom]
        res["health_share_of_its_main_topic_community"] = float((comm["topic"].map(group_of) == "health").mean())
    distinct = res.get("mwu_p_within_gt_between", 1) < ALPHA
    res["supported"] = bool(distinct and len(link) > 0)
    res["rule"] = "within-health lift > health-other lift (MWU p<.05) AND >=1 significant health–port/pollutant edge"
    return res


# ------------------------------------------------------------------- H5
def h5(posts: pd.DataFrame, nodes: pd.DataFrame, min_comm_posts: int = 30) -> dict:
    """Mitigation-technology talk is structurally associated with communities /
    actor domains and co-occurs with governance topics."""
    if "tg_technology" not in posts:
        return {"supported": None, "note": "run nlp stage first"}
    n = nodes.set_index("did")
    p = posts.assign(community=posts["author_did"].map(n["community"]),
                     domain=posts["author_did"].map(n["domain"]))
    res = {}
    big = p["community"].value_counts()
    big = big[big >= min_comm_posts].index
    ct = pd.crosstab(p.loc[p["community"].isin(big), "community"], p.loc[p["community"].isin(big), "tg_technology"])
    res["community_x_technology"] = dict(zip(("cramers_v", "p_value", "n"), cramers_v(ct)))
    ct2 = pd.crosstab(p["domain"].fillna("unknown"), p["tg_technology"])
    res["domain_x_technology"] = dict(zip(("cramers_v", "p_value", "n"), cramers_v(ct2)))
    if True in ct2:
        res["technology_share_by_domain"] = (ct2[True] / ct2.sum(axis=1)).round(3).to_dict()
    if "tg_governance" in p:
        tech, gov = p["tg_technology"], p["tg_governance"]
        tab = pd.crosstab(tech, gov)
        odds, pval = stats.fisher_exact(tab.reindex(index=[False, True], columns=[False, True], fill_value=0))
        res["technology_governance"] = {"odds_ratio": float(odds), "fisher_p": float(pval),
                                        "lift": float((tech & gov).mean() / (tech.mean() * gov.mean()))
                                        if tech.mean() * gov.mean() else np.nan}
    # which specific technologies are concentrated in which domain (standardised residuals)
    long = p[["domain", "topics"]].explode("topics").dropna().reset_index(drop=True)
    tech_topics = {"LNG", "methanol", "ammonia", "hydrogen", "alternative_fuels", "biofuels",
                   "electrification_shore_power", "scrubbers", "slow_steaming", "wind_propulsion"}
    long = long[long["topics"].isin(tech_topics)]
    if len(long):
        ct3 = pd.crosstab(long["topics"], long["domain"].fillna("unknown"))
        if ct3.shape[0] > 1 and ct3.shape[1] > 1:
            exp = stats.contingency.expected_freq(ct3)
            resid = (ct3 - exp) / np.sqrt(exp)
            res["technology_x_domain_std_residuals"] = resid.round(2).to_dict()
    cv, pv = res["community_x_technology"]["cramers_v"], res["community_x_technology"]["p_value"]
    tg = res.get("technology_governance", {})
    res["supported"] = bool(pv is not None and pv < ALPHA and (cv or 0) >= 0.1 and tg.get("fisher_p", 1) < ALPHA and tg.get("odds_ratio", 0) > 1)
    res["rule"] = "community x technology chi2 p<.05 with Cramér's V >= .10 AND technology-governance OR > 1 (Fisher p<.05)"
    return res


def run_hypotheses(cfg: Config) -> dict:
    inp = load_inputs(cfg)
    posts = inp["posts"]
    nodes = read_parquet(cfg.path("processed", "node_table.parquet"))
    rn, rt = cfg.path("results", "network"), cfg.path("results", "temporal")
    summary = _read_json(rn / "network_summary.json")
    kw = cfg.keywords()
    group_of = {t: g for g, ts in kw["topic_groups"].items() for t in ts}

    bridging = read_parquet(cfg.path("processed", "bridging_table.parquet"))
    conc = pd.read_csv(rn / "bridging_concentration.csv") if (rn / "bridging_concentration.csv").exists() else pd.DataFrame()
    ev = pd.read_csv(rt / "event_windows.csv") if (rt / "event_windows.csv").exists() else None
    cooc = pd.read_csv(rn / "topic_cooccurrence.csv")
    tnodes = pd.read_csv(rn / "topic_nodes.csv")

    res = {"H1": h1(nodes, summary, seed=cfg["project"]["seed"]), "H2": h2(bridging, conc),
           "H3": h3(_read_json(rt / "event_pooled_tests.json"), ev),
           "H4": h4(cooc, tnodes, group_of), "H5": h5(posts, nodes),
           "config_fingerprint": cfg.fingerprint()}
    out = cfg.path("results", "hypotheses", mkdir=True)
    write_json(out / "hypotheses.json", res)
    lines = ["# Hypothesis tests", ""]
    for h in ("H1", "H2", "H3", "H4", "H5"):
        s = res[h].get("supported")
        lines += [f"## {h}: {'supported' if s else ('not supported' if s is False else 'not testable')}",
                  f"Rule: {res[h].get('rule', res[h].get('note', ''))}", ""]
    (out / "hypotheses.md").write_text("\n".join(lines), encoding="utf-8")
    return res
