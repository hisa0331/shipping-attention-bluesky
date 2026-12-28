"""Local boolean relevance rules, dataset subsets and exclusion of false positives."""
from __future__ import annotations

import pandas as pd

from ..terms import TermMatcher


class RelevanceFilter:
    """Evaluates the concept rules of keywords.yaml on text."""

    def __init__(self, keywords: dict, categories: dict[str, list[str]] | None = None):
        cats = categories or keywords["categories"]
        self.cat = {k: TermMatcher(v) for k, v in cats.items()}
        self.datasets = keywords.get("datasets", {"core": ["A_ship", "B_emission"]})
        ex = keywords.get("exclusions", {})
        self.exclude = TermMatcher(ex.get("patterns", []))
        self.rescue = TermMatcher(ex.get("rescue_terms", []))
        self.hard = TermMatcher(ex.get("hard_patterns", []))

    def categories_hit(self, text: str) -> dict[str, bool]:
        return {k: m.search(text) for k, m in self.cat.items()}

    def excluded(self, text: str) -> bool:
        if self.hard.search(text):
            return True
        return bool(self.exclude) and self.exclude.search(text) and not self.rescue.search(text)

    def in_dataset(self, text: str, name: str = "core", hits: dict | None = None) -> bool:
        hits = hits or self.categories_hit(text)
        return all(hits[c] for c in self.datasets[name]) and not self.excluded(text)

    def is_relevant(self, text: str) -> bool:
        return self.in_dataset(text, "core")


def analysis_text(df: pd.DataFrame, include_link_card: bool = True) -> pd.Series:
    if not include_link_card:
        return df["text"].fillna("")
    return (df["text"].fillna("") + " " + df["link_title"].fillna("") + " "
            + df["link_description"].fillna("")).str.strip()


def apply_filters(df: pd.DataFrame, keywords: dict, include_link_card: bool = True) -> pd.DataFrame:
    """Add cat_* flags, `excluded`, and in_<dataset> flags."""
    f = RelevanceFilter(keywords)
    text = analysis_text(df, include_link_card)
    hits = pd.DataFrame([f.categories_hit(t) for t in text], index=df.index)
    df = df.copy()
    for c in hits:
        df[f"cat_{c}"] = hits[c]
    df["excluded"] = [bool(f.excluded(t)) for t in text]
    for name, cats in f.datasets.items():
        df[f"in_{name}"] = hits[cats].all(axis=1) & ~df["excluded"]
    return df


def sensitivity_flags(df: pd.DataFrame, keywords: dict, include_link_card: bool = True) -> pd.Series:
    """Validation 2: flag for the *minimal* keyword rule."""
    minimal = keywords["sensitivity"]["minimal"]
    f = RelevanceFilter({**keywords, "categories": minimal, "datasets": {"core": list(minimal)}})
    return pd.Series([f.is_relevant(t) for t in analysis_text(df, include_link_card)], index=df.index)
