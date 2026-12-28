"""Small I/O helpers: gzipped JSONL, parquet, JSON with provenance."""
from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

log = logging.getLogger("shipsense")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open(path: Path, mode: str):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def write_jsonl(path: str | Path, records: Iterable[dict], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open(path, "a" if append else "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with _open(Path(path), "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_dir(directory: str | Path, pattern: str = "*.jsonl*") -> Iterator[dict]:
    for p in sorted(Path(directory).rglob(pattern)):
        yield from read_jsonl(p)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o: Any):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))
    return path


def read_parquet(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    # parquet round-trips list columns as numpy arrays; normalise to lists
    for c in df.columns[df.dtypes == object]:
        df[c] = df[c].map(lambda v: v.tolist() if hasattr(v, "tolist") else v)
    return df


def write_csv(df: pd.DataFrame, path: str | Path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=kw.pop("index", False), **kw)
    log.info("wrote %s (%d rows)", path, len(df))
    return path
