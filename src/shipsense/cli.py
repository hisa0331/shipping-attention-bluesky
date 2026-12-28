"""Command-line interface.

    shipsense explore                 Phase A: first page per query/month, hit counts
    shipsense collect                 Phase B: full keyword collection (resumable)
    shipsense jetstream               real-time collection (runs until stopped)
    shipsense preprocess              raw -> posts.parquet (dedup, language, filters)
    shipsense enrich                  profiles, reposts, quotes (then re-run preprocess)
    shipsense users                   actor classification + bot scores
    shipsense nlp [--no-bertopic]     topics, BERTopic, stance
    shipsense network                 networks, centrality, communities, bridging, diffusion
    shipsense temporal                monthly snapshots, event windows
    shipsense links                   external-source analysis (Option A)
    shipsense external --csv ...      physical time series (Option B)
    shipsense validate sample|score|robustness|sensitivity
    shipsense hypotheses              H1–H5
    shipsense figures                 Figures 1–6
    shipsense analyze                 users -> nlp -> network -> temporal -> links -> validate -> hypotheses -> figures
    shipsense demo --out DIR          full pipeline on synthetic data
"""
from __future__ import annotations

import argparse
import logging
import sys

from .config import load_config


def _setup_logging(verbose: bool):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")


def analyze(cfg, bertopic=None, null_models=20):
    from .actors.classify import build_users
    from .analysis.hypotheses import run_hypotheses
    from .analysis.links import run_links
    from .analysis.temporal_stage import run_temporal
    from .network.pipeline import run_network
    from .nlp.pipeline import run_nlp
    from .validation.robustness import run_keyword_sensitivity, run_robustness
    from .visualization.figures import run_figures

    build_users(cfg)
    run_nlp(cfg, bertopic=bertopic)
    run_network(cfg, null_models=null_models)
    run_temporal(cfg)
    run_links(cfg)
    run_robustness(cfg)
    run_keyword_sensitivity(cfg)
    run_hypotheses(cfg)
    run_figures(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shipsense", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: config/config.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("explore")
    c = sub.add_parser("collect")
    c.add_argument("--query", action="append", help="run only these queries (repeatable)")
    c.add_argument("--max-pages", type=int)
    j = sub.add_parser("jetstream")
    j.add_argument("--no-resume", action="store_true")
    j.add_argument("--max-records", type=int)
    sub.add_parser("preprocess")
    sub.add_parser("enrich")
    sub.add_parser("users")
    n = sub.add_parser("nlp")
    n.add_argument("--no-bertopic", action="store_true")
    nw = sub.add_parser("network")
    nw.add_argument("--null-models", type=int, default=20, help="rewired null graphs for modularity test")
    sub.add_parser("temporal")
    sub.add_parser("links")
    e = sub.add_parser("external")
    e.add_argument("--csv", required=True)
    e.add_argument("--date-col", required=True)
    e.add_argument("--value-col", action="append", required=True)
    e.add_argument("--freq", default="W")
    e.add_argument("--topic-group")
    e.add_argument("--max-lag", type=int, default=8)
    v = sub.add_parser("validate")
    v.add_argument("what", choices=["sample", "score", "robustness", "sensitivity"])
    sub.add_parser("hypotheses")
    sub.add_parser("figures")
    a = sub.add_parser("analyze")
    a.add_argument("--no-bertopic", action="store_true")
    a.add_argument("--null-models", type=int, default=20)
    d = sub.add_parser("demo")
    d.add_argument("--out", required=True)
    d.add_argument("--users", type=int, default=400)
    d.add_argument("--posts", type=int, default=5000)
    d.add_argument("--bertopic", action="store_true")
    args = ap.parse_args(argv)
    _setup_logging(args.verbose)

    if args.cmd == "demo":
        from .preprocessing.pipeline import run_preprocess
        from .synthetic import make_demo_project
        cfg_path = make_demo_project(args.out, n_users=args.users, n_posts=args.posts)
        cfg = load_config(cfg_path)
        run_preprocess(cfg)
        analyze(cfg, bertopic=args.bertopic, null_models=5)
        print(f"demo outputs in {cfg.root}/results and {cfg.root}/figures")
        return

    cfg = load_config(args.config)
    if args.cmd in ("explore", "collect"):
        from .collection.search import explore_summary, run_search
        run_search(cfg, queries=getattr(args, "query", None), explore=args.cmd == "explore",
                   max_pages=getattr(args, "max_pages", None))
        if args.cmd == "explore":
            from .io import write_csv
            write_csv(explore_summary(cfg), cfg.path("metadata", "explore_summary.csv"))
    elif args.cmd == "jetstream":
        from .collection.jetstream import run_jetstream
        run_jetstream(cfg, resume=not args.no_resume, max_records=args.max_records)
    elif args.cmd == "preprocess":
        from .preprocessing.pipeline import run_preprocess
        run_preprocess(cfg)
    elif args.cmd == "enrich":
        from .collection.enrich import run_enrichment
        from .io import read_parquet
        run_enrichment(cfg, read_parquet(cfg.path("processed", "posts.parquet")))
    elif args.cmd == "users":
        from .actors.classify import build_users
        build_users(cfg)
    elif args.cmd == "nlp":
        from .nlp.pipeline import run_nlp
        run_nlp(cfg, bertopic=False if args.no_bertopic else None)
    elif args.cmd == "network":
        from .network.pipeline import run_network
        run_network(cfg, null_models=args.null_models)
    elif args.cmd == "temporal":
        from .analysis.temporal_stage import run_temporal
        run_temporal(cfg)
    elif args.cmd == "links":
        from .analysis.links import run_links
        run_links(cfg)
    elif args.cmd == "external":
        from .analysis.external import run_external
        print(run_external(cfg, args.csv, args.date_col, args.value_col, args.freq, topic_group=args.topic_group,
                           max_lag=args.max_lag))
    elif args.cmd == "validate":
        if args.what == "sample":
            from .validation.coding import export_sample
            export_sample(cfg)
        elif args.what == "score":
            from .validation.coding import score
            print(score(cfg))
        elif args.what == "robustness":
            from .validation.robustness import run_robustness
            print(run_robustness(cfg).to_string())
        else:
            from .validation.robustness import run_keyword_sensitivity
            print(run_keyword_sensitivity(cfg))
    elif args.cmd == "hypotheses":
        from .analysis.hypotheses import run_hypotheses
        run_hypotheses(cfg)
    elif args.cmd == "figures":
        from .visualization.figures import run_figures
        run_figures(cfg)
    elif args.cmd == "analyze":
        analyze(cfg, bertopic=False if args.no_bertopic else None, null_models=args.null_models)


if __name__ == "__main__":
    sys.exit(main())
