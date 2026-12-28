"""Dictionary-based topic tagging (RQ3). Produces the topic sets used for the
user-topic bipartite network (E) and the topic co-occurrence network (F).
Dictionary topics are transparent and reproducible; BERTopic complements them
with data-driven topics."""
from __future__ import annotations

import pandas as pd

from ..terms import TermMatcher


class TopicTagger:
    def __init__(self, keywords: dict):
        self.matchers = {t: TermMatcher(terms) for t, terms in keywords["topics"].items()}
        self.group_of = {t: g for g, ts in keywords["topic_groups"].items() for t in ts}

    def tag(self, text: str) -> list[str]:
        return [t for t, m in self.matchers.items() if m.search(text)]

    def groups(self, topics: list[str]) -> list[str]:
        return sorted({self.group_of.get(t, "other") for t in topics})


def tag_posts(posts: pd.DataFrame, text: pd.Series, keywords: dict) -> pd.DataFrame:
    tagger = TopicTagger(keywords)
    posts = posts.copy()
    posts["topics"] = [tagger.tag(t) for t in text]
    posts["topic_groups"] = posts["topics"].map(tagger.groups)
    for g in keywords["topic_groups"]:
        posts[f"tg_{g}"] = posts["topic_groups"].map(lambda gs, g=g: g in gs)
    return posts


def topic_prevalence(posts: pd.DataFrame, by: str | None = None, col: str = "topics") -> pd.DataFrame:
    """Share of posts mentioning each topic (overall or per `by`)."""
    long = posts[[col] + ([by] if by else [])].explode(col).dropna(subset=[col]).reset_index(drop=True)
    if by is None:
        return (long[col].value_counts() / len(posts)).rename("share").reset_index().rename(columns={col: "topic"})
    denom = posts.groupby(by).size()
    t = long.groupby([by, col]).size().div(denom, level=by).rename("share").reset_index()
    return t.rename(columns={col: "topic"})
