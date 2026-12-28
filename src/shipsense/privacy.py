"""Pseudonymisation for publishable outputs (Section 22).

Individuals are replaced by stable salted-hash pseudonyms (e.g. "researcher_3f9a1c");
organisational accounts (NGOs, agencies, media, companies) may keep their handle.
The salt is read from an environment variable and must not be published.
"""
from __future__ import annotations

import hashlib
import os

import pandas as pd


def _salt(cfg) -> str:
    return os.environ.get(cfg["privacy"]["salt_env"], "shipsense-default-salt-CHANGE-ME")


def pseudonym(did: str, prefix: str, salt: str) -> str:
    return f"{prefix}_{hashlib.sha256((salt + did).encode()).hexdigest()[:6]}"


def public_labels(users: pd.DataFrame, cfg) -> pd.Series:
    """Map did -> label safe for figures / tables in results/."""
    salt = _salt(cfg)
    publishable = set(cfg["privacy"]["publishable_actor_types"])
    pseudo = cfg["privacy"]["pseudonymize_individuals"]

    def label(row) -> str:
        if not pseudo or (row.actor_type in publishable and isinstance(row.handle, str)):
            return row.handle if isinstance(row.handle, str) else row.did
        return pseudonym(row.did, row.actor_type, salt)

    return pd.Series([label(r) for r in users.itertuples()], index=users["did"].values)


def drop_identifiers(df: pd.DataFrame, labels: pd.Series, did_cols=("did",)) -> pd.DataFrame:
    df = df.copy()
    for c in did_cols:
        if c in df:
            df[c.replace("did", "label") if c != "did" else "label"] = df[c].map(labels)
            df = df.drop(columns=c)
    return df.drop(columns=[c for c in ("handle", "display_name", "description") if c in df])
