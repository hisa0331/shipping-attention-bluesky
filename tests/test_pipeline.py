"""End-to-end run on synthetic data (offline)."""
import json

import pandas as pd
import pytest

from shipsense.cli import analyze
from shipsense.config import load_config
from shipsense.preprocessing.pipeline import run_preprocess
from shipsense.synthetic import make_demo_project
from shipsense.validation.coding import export_sample, score


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    cfg = load_config(make_demo_project(root, n_users=150, n_posts=1500))
    run_preprocess(cfg)
    analyze(cfg, bertopic=False, null_models=3)
    return cfg


def test_outputs_exist(cfg):
    for rel in ["network/network_summary.json", "network/community_profiles.csv", "network/bridging_concentration.csv",
                "network/topic_cooccurrence.csv", "temporal/monthly_network_metrics.csv", "temporal/event_windows.csv",
                "validation/network_robustness.csv", "validation/keyword_sensitivity.json",
                "hypotheses/hypotheses.json", "links/source_types.csv"]:
        assert cfg.path("results", rel).exists(), rel
    for f in ["fig2_network.png", "fig3_communities.png", "fig4_topic_network.png", "fig5_temporal.png", "fig6_events.png"]:
        assert cfg.path("figures", f).exists(), f


def test_public_outputs_have_no_dids(cfg):
    pub = pd.read_csv(cfg.path("results", "network", "node_metrics_public.csv"))
    assert "did" not in pub.columns
    assert not pub["label"].astype(str).str.startswith("did:").any()


def test_hypotheses_structure(cfg):
    h = json.loads(cfg.path("results", "hypotheses", "hypotheses.json").read_text())
    assert set(["H1", "H2", "H3", "H4", "H5"]) <= set(h)


def test_validation_roundtrip(cfg):
    master = export_sample(cfg)
    vd = cfg.path("validation")
    auto = master.set_index("code_id")
    for k in (1, 2):
        c = pd.read_csv(vd / f"coder_{k}.csv", dtype=str)
        c["relevance"] = c["code_id"].map(auto["auto_relevance"]).astype(str)
        c["actor_type"] = c["code_id"].map(auto["auto_actor_type"])
        c["topic_group"] = c["code_id"].map(auto["auto_topic_group"])
        c["stance"] = c["code_id"].map(auto["auto_stance"])
        if k == 2:  # introduce some disagreement
            c.loc[c.index[:10], "stance"] = "uncertain"
        c.to_csv(vd / f"coder_{k}.csv", index=False)
    res = score(cfg)
    rel = {r["variable"]: r for r in res["reliability"]}
    assert rel["relevance"]["krippendorff_alpha"] == pytest.approx(1.0)
    assert rel["stance"]["krippendorff_alpha"] < 1.0
    perf = {r["variable"]: r for r in res["performance"]}
    assert perf["relevance"]["accuracy"] == pytest.approx(1.0)
