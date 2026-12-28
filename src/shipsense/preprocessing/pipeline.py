"""Raw JSONL -> processed parquet tables.

Outputs (data/processed/):
  posts_all.parquet   every collected candidate post (deduplicated), with flags
  posts.parquet       posts in the core dataset, primary language only
  reposts.parquet     (subject_uri, reposter_did) pairs
  quote_posts.parquet posts quoting corpus posts (diffusion only)
  profiles.parquet    account profiles
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import Config
from ..io import read_jsonl, read_jsonl_dir, write_json, write_parquet, utcnow
from .filtering import apply_filters, sensitivity_flags
from .language import assign_language
from .parse import parse_jetstream, parse_post_view, to_frame

log = logging.getLogger("shipsense")


def _timestamp(df: pd.DataFrame, max_gap_h: float) -> pd.Series:
    created = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="ISO8601")
    indexed = pd.to_datetime(df["indexed_at"], utc=True, errors="coerce", format="ISO8601")
    gap = (created - indexed).abs() > pd.Timedelta(hours=max_gap_h)
    ts = created.where(~(gap.fillna(False) | created.isna()), indexed)
    return ts


def load_raw_posts(cfg: Config) -> pd.DataFrame:
    rows = []
    for phase in ("search", "explore"):
        d = cfg.path("raw", phase)
        if d.exists():
            rows += [{**parse_post_view(pv, source=phase), "_collected_at": pv.get("_collected_at")}
                     for pv in read_jsonl_dir(d)]
    js = cfg.path("raw", "jetstream")
    if js.exists():
        rows += [parse_jetstream(ev) for ev in read_jsonl_dir(js) if ev.get("collection") == "app.bsky.feed.post"]
    df = to_frame(rows)
    df["_collected_at"] = [r.get("_collected_at") for r in rows]
    return df


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Primary key = AT URI. Keeps the most recently collected copy (latest
    engagement counts) and records every query that retrieved the post."""
    n0 = len(df)
    queries = df.groupby("uri")["query"].agg(lambda s: sorted({q for q in s if q}))
    df = (df.sort_values("_collected_at", na_position="first")
            .drop_duplicates("uri", keep="last")
            .drop(columns=["query", "_collected_at"]))
    df["queries"] = df["uri"].map(queries)
    return df.reset_index(drop=True), {"rows_raw": n0, "unique_posts": len(df), "duplicates_removed": n0 - len(df)}


def parse_profiles(cfg: Config) -> pd.DataFrame:
    p = cfg.path("raw", "enrich", "profiles.jsonl.gz")
    if not p.exists():
        return pd.DataFrame(columns=["did", "handle", "display_name", "description", "followers_count",
                                     "follows_count", "posts_count", "account_created_at", "self_labels", "missing"])
    recs = {}
    for r in read_jsonl(p):
        recs[r["did"]] = r  # last write wins
    rows = [{
        "did": r["did"], "handle": r.get("handle"), "display_name": r.get("displayName"),
        "description": r.get("description"), "followers_count": r.get("followersCount"),
        "follows_count": r.get("followsCount"), "posts_count": r.get("postsCount"),
        "account_created_at": r.get("createdAt"),
        "self_labels": [l["val"] for l in r.get("labels") or [] if l.get("src") == r["did"]],
        "missing": bool(r.get("_missing")),
    } for r in recs.values()]
    return pd.DataFrame(rows)


def parse_reposts(cfg: Config) -> pd.DataFrame:
    p = cfg.path("raw", "enrich", "reposts.jsonl.gz")
    rows = [r for r in read_jsonl(p) if r.get("reposter_did")] if p.exists() else []
    df = pd.DataFrame(rows, columns=["subject_uri", "reposter_did"]).drop_duplicates()
    js = cfg.path("raw", "jetstream")
    if js.exists():
        extra = [{"subject_uri": ev["record"]["subject"]["uri"], "reposter_did": ev["did"],
                  "repost_time": pd.Timestamp(ev["time_us"], unit="us", tz="UTC")}
                 for ev in read_jsonl_dir(js) if ev.get("collection") == "app.bsky.feed.repost"]
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True).drop_duplicates(["subject_uri", "reposter_did"])
    return df


def parse_likes(cfg: Config) -> pd.DataFrame:
    p = cfg.path("raw", "enrich", "likes.jsonl.gz")
    rows = [r for r in read_jsonl(p) if r.get("liker_did")] if p.exists() else []
    df = pd.DataFrame(rows, columns=["subject_uri", "liker_did", "like_created_at", "like_indexed_at"])
    created = pd.to_datetime(df["like_created_at"], utc=True, errors="coerce", format="ISO8601")
    indexed = pd.to_datetime(df["like_indexed_at"], utc=True, errors="coerce", format="ISO8601")
    df["like_time"] = created.where(created.notna(), indexed)
    return df.drop_duplicates(["subject_uri", "liker_did"])[["subject_uri", "liker_did", "like_time"]]


def parse_quotes(cfg: Config) -> pd.DataFrame:
    p = cfg.path("raw", "enrich", "quotes.jsonl.gz")
    if not p.exists():
        return to_frame([])
    rows = [parse_post_view(r, source="quotes") for r in read_jsonl(p) if not r.get("_sentinel")]
    return to_frame(rows).drop_duplicates("uri").drop(columns=["query"])


def run_preprocess(cfg: Config) -> pd.DataFrame:
    df = load_raw_posts(cfg)
    if df.empty:
        raise SystemExit("no raw posts found; run `shipsense collect` first")
    df, report = deduplicate(df)
    df["timestamp"] = _timestamp(df, cfg["preprocessing"]["max_created_indexed_gap_hours"])
    start, end = cfg.period
    in_period = df["timestamp"].between(start, end, inclusive="left")
    report["outside_period"] = int((~in_period).sum())
    df = df[in_period].copy()

    lang = cfg["language"]
    df = assign_language(df, lang["identify"], lang["use_langdetect_fallback"])
    kw = cfg.keywords()
    link = cfg["preprocessing"]["include_link_card_text"]
    df = apply_filters(df, kw, link)
    df["in_minimal"] = sensitivity_flags(df, kw, link)
    df["month"] = df["timestamp"].dt.tz_convert(None).dt.to_period("M").dt.to_timestamp()
    df["year"] = df["timestamp"].dt.year

    write_parquet(df, cfg.path("processed", "posts_all.parquet"))
    keep = df["in_core"] & ((df["lang"] == lang["primary"]) | (not lang.get("restrict_primary", True)))
    posts = df[keep].reset_index(drop=True)
    write_parquet(posts, cfg.path("processed", "posts.parquet"))
    for name, fn in (("reposts", parse_reposts), ("likes", parse_likes), ("quote_posts", parse_quotes),
                     ("profiles", parse_profiles)):
        t = fn(cfg)
        if len(t):
            write_parquet(t, cfg.path("processed", f"{name}.parquet"))

    report.update({
        "in_period": len(df),
        "excluded_false_positive_rules": int(df["excluded"].sum()),
        **{f"n_{c}": int(df[c].sum()) for c in df.columns if c.startswith("in_")},
        "language_counts": df["lang_group"].value_counts().to_dict(),
        "primary_language_core_posts": len(posts),
        "primary_language_core_users": int(posts["author_did"].nunique()),
        "period": [str(start.date()), str(end.date())],
        "generated_at": utcnow(),
        "config_fingerprint": cfg.fingerprint(),
    })
    write_json(cfg.path("metadata", "preprocess_report.json"), report)
    log.info("preprocess: %s", {k: v for k, v in report.items() if isinstance(v, (int, np.integer))})
    return posts
