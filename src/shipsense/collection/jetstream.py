"""Prospective (real-time) collection from Jetstream.

Keeps posts that satisfy the local relevance rule (datasets.core) and reposts
whose subject is a kept post. Jetstream only replays a short recent window, so
this complements (does not replace) the retrospective search collection.
Run e.g. under `nohup` or a service manager for continuous capture.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

from ..config import Config
from ..io import write_jsonl
from ..preprocessing.filtering import RelevanceFilter

log = logging.getLogger("shipsense.collection")


async def _stream(cfg: Config, cursor_us: int | None, max_records: int | None) -> None:
    import websockets  # optional dependency

    js = cfg["jetstream"]
    params = "&".join(f"wantedCollections={c}" for c in js["collections"])
    if cursor_us:
        params += f"&cursor={cursor_us}"
    url = f"{js['url']}?{params}"
    filt = RelevanceFilter(cfg.keywords())
    out_dir = cfg.path("raw", "jetstream", mkdir=True)
    state_path = cfg.path("metadata", "jetstream_cursor.txt", mkdir=True)
    kept_uris: set[str] = set()
    buf, n_written, file_idx = [], 0, 0
    fn = out_dir / f"jetstream_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{file_idx:04d}.jsonl.gz"

    async for ws in websockets.connect(url, max_size=2 ** 22):
        try:
            async for msg in ws:
                ev = json.loads(msg)
                if ev.get("kind") != "commit" or ev["commit"].get("operation") != "create":
                    continue
                c, did = ev["commit"], ev["did"]
                uri = f"at://{did}/{c['collection']}/{c['rkey']}"
                rec = c.get("record", {})
                if c["collection"] == "app.bsky.feed.post":
                    text = rec.get("text", "")
                    ext = (rec.get("embed") or {}).get("external") or {}
                    full = " ".join([text, ext.get("title", ""), ext.get("description", "")])
                    if not filt.is_relevant(full):
                        continue
                    kept_uris.add(uri)
                elif c["collection"] == "app.bsky.feed.repost":
                    if (rec.get("subject") or {}).get("uri") not in kept_uris:
                        continue
                buf.append({"uri": uri, "did": did, "cid": c.get("cid"), "collection": c["collection"],
                            "record": rec, "time_us": ev["time_us"]})
                if len(buf) >= 100:
                    n_written += write_jsonl(fn, buf, append=True)
                    state_path.write_text(str(ev["time_us"]))
                    buf.clear()
                    if n_written >= js["rotate_every"] * (file_idx + 1):
                        file_idx += 1
                        fn = fn.with_name(fn.name.rsplit("_", 1)[0] + f"_{file_idx:04d}.jsonl.gz")
                    if max_records and n_written >= max_records:
                        return
        except websockets.ConnectionClosed:
            log.warning("jetstream connection closed; reconnecting")
            continue


def run_jetstream(cfg: Config, resume: bool = True, max_records: int | None = None) -> None:
    state = cfg.path("metadata", "jetstream_cursor.txt")
    cursor = int(state.read_text()) if resume and state.exists() else None
    asyncio.run(_stream(cfg, cursor, max_records))
