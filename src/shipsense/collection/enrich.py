"""Enrichment: profiles (actor classification), reposts, quotes and likes (for
the repost, quote and like layers and the information-diffusion network).

Per-post calls run in a small thread pool (one client per thread); results are
written from the main thread so the gzipped JSONL files stay consistent. Runs
are resumable: posts already processed are skipped.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import pandas as pd

from ..config import Config
from ..io import read_jsonl, utcnow, write_jsonl
from .client import BlueskyClient, XrpcError

log = logging.getLogger("shipsense.collection")
_local = threading.local()


def _done(path) -> set[str]:
    return {r["_key"] for r in read_jsonl(path)} if path.exists() else set()


def _client(cfg: Config) -> BlueskyClient:
    if not hasattr(_local, "client"):
        _local.client = BlueskyClient.from_config(cfg)
    return _local.client


def _parallel(cfg: Config, keys: list[str], fn: Callable[[BlueskyClient, str], list[dict]], out, label: str) -> int:
    workers = cfg["enrichment"].get("workers", 4)
    n, batch = 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(lambda k: fn(_client(cfg), k), k): k for k in keys}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            try:
                recs = fut.result()
            except XrpcError as e:
                log.warning("%s %s: %s", label, k, e)
                continue
            batch += [{**r, "_key": k, "_collected_at": utcnow()} for r in recs]
            if len(batch) >= 2000 or i == len(futs):
                n += write_jsonl(out, batch, append=True)
                batch = []
            if i % 1000 == 0:
                log.info("%s: %d/%d posts", label, i, len(futs))
    if batch:
        n += write_jsonl(out, batch, append=True)
    log.info("%s: %d new records", label, n)
    return n


def fetch_profiles(cfg: Config, client: BlueskyClient, dids: list[str]) -> int:
    out = cfg.path("raw", "enrich", "profiles.jsonl.gz", mkdir=True)
    done = _done(out)
    todo = [d for d in dict.fromkeys(dids) if d not in done]
    chunks = [",".join(todo[i:i + 25]) for i in range(0, len(todo), 25)]  # getProfiles: max 25 actors

    def one(c: BlueskyClient, key: str) -> list[dict]:
        chunk = key.split(",")
        data = c.get("app.bsky.actor.getProfiles", actors=chunk)
        found = {p["did"] for p in data.get("profiles", [])}
        recs = [dict(p) for p in data.get("profiles", [])]
        # missing (deleted / deactivated) accounts are recorded so they are not refetched
        recs += [{"did": d, "_missing": True} for d in chunk if d not in found]
        return recs

    # profile records are keyed by DID, not by chunk
    workers = cfg["enrichment"].get("workers", 4)
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(lambda k: one(_client(cfg), k), k) for k in chunks]):
            try:
                recs = fut.result()
            except XrpcError as e:
                log.warning("getProfiles failed: %s", e)
                continue
            n += write_jsonl(out, [{**r, "_key": r["did"], "_collected_at": utcnow()} for r in recs], append=True)
    log.info("profiles: %d new records", n)
    return n


def fetch_reposts(cfg: Config, client: BlueskyClient, posts: pd.DataFrame) -> int:
    """One record per (post, reposter). The API returns no repost timestamp."""
    out = cfg.path("raw", "enrich", "reposts.jsonl.gz", mkdir=True)
    done = _done(out)
    sel = posts[(posts["repost_count"] >= cfg["enrichment"]["min_reposts_to_fetch"]) & ~posts["uri"].isin(done)]

    def one(c: BlueskyClient, uri: str) -> list[dict]:
        recs = [{"subject_uri": uri, "reposter_did": a["did"], "reposter_handle": a.get("handle")}
                for a in c.paginate("app.bsky.feed.getRepostedBy", "repostedBy", uri=uri, limit=100)]
        # sentinel marks the post as processed even with 0 visible reposters
        return recs + [{"subject_uri": uri, "reposter_did": None, "_sentinel": True}]

    return _parallel(cfg, list(sel["uri"]), one, out, "reposts")


def fetch_likes(cfg: Config, client: BlueskyClient, posts: pd.DataFrame) -> int:
    """One record per (post, liker) with the like's createdAt timestamp."""
    out = cfg.path("raw", "enrich", "likes.jsonl.gz", mkdir=True)
    done = _done(out)
    sel = posts[(posts["like_count"] >= cfg["enrichment"].get("min_likes_to_fetch", 1)) & ~posts["uri"].isin(done)]

    def one(c: BlueskyClient, uri: str) -> list[dict]:
        recs = [{"subject_uri": uri, "liker_did": (l.get("actor") or {}).get("did"),
                 "like_created_at": l.get("createdAt"), "like_indexed_at": l.get("indexedAt")}
                for l in c.paginate("app.bsky.feed.getLikes", "likes", uri=uri, limit=100)]
        return recs + [{"subject_uri": uri, "liker_did": None, "_sentinel": True}]

    return _parallel(cfg, list(sel["uri"]), one, out, "likes")


def fetch_quotes(cfg: Config, client: BlueskyClient, posts: pd.DataFrame) -> int:
    """Quoting posts (full post views) for posts with quoteCount > 0. Quoting posts
    need not contain the keywords; they are used for the quote layer and cascades."""
    out = cfg.path("raw", "enrich", "quotes.jsonl.gz", mkdir=True)
    done = _done(out)
    sel = posts[(posts["quote_count"] >= cfg["enrichment"]["min_quotes_to_fetch"]) & ~posts["uri"].isin(done)]

    def one(c: BlueskyClient, uri: str) -> list[dict]:
        recs = [{**p, "_quoted_uri": uri} for p in c.paginate("app.bsky.feed.getQuotes", "posts", uri=uri, limit=100)]
        return recs + [{"_quoted_uri": uri, "_sentinel": True}]

    return _parallel(cfg, list(sel["uri"]), one, out, "quotes")


def run_enrichment(cfg: Config, posts: pd.DataFrame) -> None:
    client = BlueskyClient.from_config(cfg)
    e = cfg["enrichment"]
    if e["fetch_reposts"]:
        fetch_reposts(cfg, client, posts)
    if e["fetch_quotes"]:
        fetch_quotes(cfg, client, posts)
    if e.get("fetch_likes", True):
        fetch_likes(cfg, client, posts)
    if e["fetch_profiles"]:
        dids = list(posts["author_did"]) + [d for m in posts["mention_dids"] for d in m]
        for name, col in (("reposts", "reposter_did"), ("likes", "liker_did")):
            p = cfg.path("raw", "enrich", f"{name}.jsonl.gz")
            if p.exists():
                dids += [r[col] for r in read_jsonl(p) if r.get(col)]
        fetch_profiles(cfg, client, dids)
