"""Temporal stage: monthly snapshots, daily series, event windows (RQ5, H3)."""
from __future__ import annotations

import pandas as pd

from ..config import Config
from ..io import read_parquet, write_csv, write_json
from ..network.temporal import daily_series, event_windows, load_events, monthly_snapshots
from ..network.pipeline import load_inputs


def run_temporal(cfg: Config) -> dict:
    inp = load_inputs(cfg)
    posts, users = inp["posts"], inp["users"]
    edges = read_parquet(cfg.path("processed", "edges.parquet"))
    nodes = read_parquet(cfg.path("processed", "node_table.parquet"))
    part = dict(zip(nodes["did"], nodes["community"].fillna(-1).astype(int)))
    out = cfg.path("results", "temporal", mkdir=True)
    seed = cfg["project"]["seed"]
    t = cfg["temporal"]

    monthly = monthly_snapshots(posts, edges, users, part, t["frequency"], seed)
    write_csv(monthly, out / "monthly_network_metrics.csv")
    daily = daily_series(posts, edges, users, part)
    daily["posts_rolling"] = daily["posts"].rolling(t["rolling_days"], min_periods=1).mean()
    write_csv(daily, out / "daily_series.csv")

    ev_path = cfg.path("events")
    result = {"monthly_periods": len(monthly)}
    if ev_path.exists():
        events = load_events(ev_path)
        table, study, pooled = event_windows(events, posts, edges, users, part, daily,
                                             t["event_window_days"], cfg.period, seed)
        write_csv(table, out / "event_windows.csv")
        write_csv(study, out / "event_study_daily.csv")
        write_json(out / "event_pooled_tests.json", pooled)
        result["events"] = len(table)
        result["pooled"] = pooled
    return result
