"""Flatten Bluesky post views / Jetstream records into the analysis schema (Section 8)."""
from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlparse

import pandas as pd

POST_COLUMNS = [
    "post_id", "uri", "cid", "author_did", "handle", "display_name", "created_at", "indexed_at",
    "text", "link_title", "link_description", "langs", "reply_parent", "reply_root",
    "reply_parent_did", "reply_root_did", "quote_uri", "quote_did", "mention_dids", "hashtags",
    "external_urls", "url_domains", "embed_type", "like_count", "reply_count", "repost_count",
    "quote_count", "labels", "query", "source",
]

_HASHTAG_RX = re.compile(r"(?<!\w)#([^\s#.,;:!?()\[\]{}\"']+)")


def did_from_uri(uri: str | None) -> str | None:
    """at://did:plc:xyz/app.bsky.feed.post/rkey -> did:plc:xyz"""
    if not uri or not uri.startswith("at://"):
        return None
    return uri[5:].split("/", 1)[0]


def post_id_from_uri(uri: str) -> str:
    return hashlib.sha1(uri.encode()).hexdigest()[:16]


def domain_of(url: str) -> str | None:
    try:
        host = urlparse(url).netloc.lower()
    except ValueError:
        return None
    host = host.split("@")[-1].split(":")[0]
    return host[4:] if host.startswith("www.") else host or None


def _quote_uri(embed: dict | None) -> str | None:
    if not embed:
        return None
    t = embed.get("$type", "")
    if t.startswith("app.bsky.embed.recordWithMedia"):
        return ((embed.get("record") or {}).get("record") or {}).get("uri")
    if t.startswith("app.bsky.embed.record"):
        return (embed.get("record") or {}).get("uri")
    return None


def parse_record(record: dict, uri: str, cid: str | None, did: str, author: dict | None = None,
                 counts: dict | None = None, indexed_at: str | None = None, query: str | None = None,
                 source: str = "search", labels: list | None = None) -> dict[str, Any]:
    author = author or {}
    counts = counts or {}
    text = record.get("text", "") or ""
    embed = record.get("embed") or {}
    external = embed.get("external") or (embed.get("media") or {}).get("external") or {}

    mentions, links, tags = [], [], []
    for facet in record.get("facets") or []:
        for feat in facet.get("features") or []:
            t = feat.get("$type", "")
            if t.endswith("#mention") and feat.get("did"):
                mentions.append(feat["did"])
            elif t.endswith("#link") and feat.get("uri"):
                links.append(feat["uri"])
            elif t.endswith("#tag") and feat.get("tag"):
                tags.append(feat["tag"])
    tags += record.get("tags") or []
    tags += _HASHTAG_RX.findall(text)
    if external.get("uri"):
        links.append(external["uri"])
    links = list(dict.fromkeys(links))

    reply = record.get("reply") or {}
    parent = (reply.get("parent") or {}).get("uri")
    root = (reply.get("root") or {}).get("uri")
    quote = _quote_uri(embed)
    return {
        "post_id": post_id_from_uri(uri),
        "uri": uri,
        "cid": cid,
        "author_did": did,
        "handle": author.get("handle"),
        "display_name": author.get("displayName"),
        "created_at": record.get("createdAt"),
        "indexed_at": indexed_at,
        "text": text,
        "link_title": external.get("title"),
        "link_description": external.get("description"),
        "langs": list(record.get("langs") or []),
        "reply_parent": parent,
        "reply_root": root,
        "reply_parent_did": did_from_uri(parent),
        "reply_root_did": did_from_uri(root),
        "quote_uri": quote,
        "quote_did": did_from_uri(quote),
        "mention_dids": list(dict.fromkeys(mentions)),
        "hashtags": list(dict.fromkeys(t.lower() for t in tags)),
        "external_urls": links,
        "url_domains": list(dict.fromkeys(d for d in map(domain_of, links) if d)),
        "embed_type": (embed.get("$type") or "").replace("app.bsky.embed.", "") or None,
        "like_count": counts.get("likeCount"),
        "reply_count": counts.get("replyCount"),
        "repost_count": counts.get("repostCount"),
        "quote_count": counts.get("quoteCount"),
        "labels": [l.get("val") for l in (labels or []) if isinstance(l, dict)],
        "query": query,
        "source": source,
    }


def parse_post_view(pv: dict, source: str = "search") -> dict[str, Any]:
    """Parse an app.bsky.feed.defs#postView (searchPosts / getQuotes / getPosts)."""
    return parse_record(pv.get("record") or {}, pv["uri"], pv.get("cid"),
                        (pv.get("author") or {}).get("did") or did_from_uri(pv["uri"]),
                        author=pv.get("author"), counts=pv, indexed_at=pv.get("indexedAt"),
                        query=pv.get("_query"), source=source, labels=pv.get("labels"))


def parse_jetstream(ev: dict) -> dict[str, Any]:
    ts = pd.Timestamp(ev["time_us"], unit="us", tz="UTC").isoformat()
    return parse_record(ev["record"], ev["uri"], ev.get("cid"), ev["did"],
                        indexed_at=ts, source="jetstream")


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=POST_COLUMNS)
    for c in ("like_count", "reply_count", "repost_count", "quote_count"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df
