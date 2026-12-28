"""Phase A / B keyword collection via app.bsky.feed.searchPosts.

The boolean concept query (ship terms AND emission terms) is expanded into
pairwise queries and each query is run per time slice (month/week) so that
per-query result caps do not truncate the corpus. Raw post views are stored
unchanged (gzipped JSONL) together with a collection log for reproducibility.
"""
from __future__ import annotations

import hashlib
import logging
from itertools import product
from pathlib import Path

import pandas as pd

from ..config import Config
from ..io import read_jsonl, utcnow, write_jsonl
from .client import BlueskyClient, XrpcError

log = logging.getLogger("shipsense.collection")


def build_queries(keywords: dict) -> list[str]:
    s = keywords["search"]
    q = [_q(a) + " " + _q(b) for a, b in product(s["ship_terms"], s["emission_terms"])]
    q += [_q(x) for x in s.get("extra_queries", [])]
    return list(dict.fromkeys(q))  # de-duplicate, keep order


def _q(term: str) -> str:
    return f'"{term}"' if " " in term and not term.startswith('"') else term


def time_slices(start: pd.Timestamp, end: pd.Timestamp, freq: str = "month") -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    alias = {"month": "MS", "week": "W-MON", "day": "D"}[freq]
    edges = list(pd.date_range(start, end, freq=alias, tz="UTC"))
    edges = sorted({start, *[e for e in edges if start < e < end], end})
    return list(zip(edges[:-1], edges[1:]))


def _slug(query: str) -> str:
    return hashlib.md5(query.encode()).hexdigest()[:10]


def search_slice(client: BlueskyClient, query: str, since: pd.Timestamp, until: pd.Timestamp,
                 lang: str | None, page_limit: int, max_pages: int) -> tuple[list[dict], bool]:
    """Return (posts, truncated). truncated=True if more results exist than were
    fetched (page cap hit, or cursor pagination refused - the public AppView
    currently answers 403 to unauthenticated cursor requests)."""
    posts, pages, cursor = [], 0, None
    while pages < max_pages:
        try:
            data = client.get("app.bsky.feed.searchPosts", q=query, sort="latest", limit=page_limit,
                              since=since.strftime("%Y-%m-%dT%H:%M:%SZ"),
                              until=until.strftime("%Y-%m-%dT%H:%M:%SZ"),
                              lang=lang, cursor=cursor)
        except XrpcError as e:
            if cursor is not None and e.status == 403:
                return posts, True
            raise
        batch = data.get("posts", [])
        posts.extend(batch)
        pages += 1
        cursor = data.get("cursor")
        if not cursor or not batch:
            return posts, False
    return posts, True


def run_search(cfg: Config, queries: list[str] | None = None, explore: bool = False,
               max_pages: int | None = None) -> pd.DataFrame:
    """Collect posts for all queries x time slices.

    explore=True (Phase A) fetches only the first page per query/slice and
    reports hit counts, to calibrate keywords before the full run.
    Already-completed (query, slice) pairs are skipped, so the run is resumable.
    """
    kw = cfg.keywords()
    queries = queries or build_queries(kw)
    start, end = cfg.period
    mf = cfg["period"].get("monthly_from")
    if mf and pd.Timestamp(mf, tz="UTC") > start:
        mf = pd.Timestamp(mf, tz="UTC")
        slices = [(start, mf)] + time_slices(mf, end, cfg["period"]["search_slice"])
    else:
        slices = time_slices(start, end, cfg["period"]["search_slice"])
    client = BlueskyClient.from_config(cfg)
    phase = "explore" if explore else "search"
    raw_dir = cfg.path("raw", phase, mkdir=True)
    log_path = cfg.path("metadata", f"{phase}_log.jsonl", mkdir=True)
    # key includes the window end: the first sub-window of a split shares its parent's start
    done = {(r["query"], r["since"], r["until"]) for r in read_jsonl(log_path)} if log_path.exists() else set()
    max_pages = 1 if explore else (max_pages or cfg["api"]["max_pages_per_query"])

    min_slice = pd.Timedelta(cfg["api"].get("min_slice_hours", 1), "h")
    if not client.authenticated and not explore:
        log.warning("unauthenticated: only the first page per request is served; truncated slices are "
                    "split adaptively. Set BSKY_HANDLE / BSKY_APP_PASSWORD for complete, faster collection.")
    rows = []
    for query in queries:
        queue = list(slices)
        while queue:
            since, until = queue.pop(0)
            if (query, since.isoformat(), until.isoformat()) in done:
                continue
            posts, truncated = search_slice(client, query, since, until, kw["search"].get("lang"),
                                            cfg["api"]["page_limit"], max_pages)
            split = truncated and not explore and (until - since) / 4 >= min_slice
            if split:  # re-query the window in 4 sub-windows; overlap is removed at dedup
                step = (until - since) / 4
                queue[:0] = [(since + i * step, since + (i + 1) * step) for i in range(4)]
            fn = raw_dir / f"{_slug(query)}_{since:%Y%m%dT%H%M}_{until:%Y%m%dT%H%M}.jsonl.gz"
            for p in posts:
                p["_query"] = query
                p["_collected_at"] = utcnow()
            write_jsonl(fn, posts)
            entry = {"query": query, "since": since.isoformat(), "until": until.isoformat(),
                     "n_posts": len(posts), "truncated": truncated, "split": split, "file": fn.name,
                     "host": client.host, "authenticated": client.authenticated,
                     "collected_at": utcnow(), "config_fingerprint": cfg.fingerprint()}
            write_jsonl(log_path, [entry], append=True)
            rows.append(entry)
            log.info("%-40s %s  %5d posts%s", query[:40], since.date(), len(posts),
                     "  [TRUNCATED]" if truncated else "")
    df = pd.DataFrame(rows)
    if len(df):
        unresolved = df["truncated"] & ~df["split"]
        if unresolved.any():
            log.warning("%d query-windows remain truncated at the minimum window size; "
                        "authenticate or lower api.min_slice_hours", int(unresolved.sum()))
    return df


def explore_summary(cfg: Config) -> pd.DataFrame:
    """Phase A report: hits per query (first page only => lower bound)."""
    log_path = cfg.path("metadata", "explore_log.jsonl")
    df = pd.DataFrame(list(read_jsonl(log_path)))
    return (df.groupby("query")
              .agg(slices=("since", "count"), posts_first_page=("n_posts", "sum"),
                   saturated_slices=("n_posts", lambda s: int((s >= cfg["api"]["page_limit"]).sum())))
              .sort_values("posts_first_page", ascending=False).reset_index())


def raw_files(cfg: Config, phase: str = "search") -> list[Path]:
    return sorted(cfg.path("raw", phase).glob("*.jsonl.gz"))
