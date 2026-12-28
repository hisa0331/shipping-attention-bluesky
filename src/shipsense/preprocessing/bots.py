"""Heuristic identification of automated / feed / cross-posting accounts (Section 9.2).

Accounts are *flagged*, not removed: downstream analyses are run on the full
network and on a human-dominated network (flag excluded) as a sensitivity check.
The score is a transparent weighted sum of indicators so it can be reported and
validated against the manually coded sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..terms import TermMatcher

NAME_TERMS = TermMatcher(["bot", "bots", "re:bot\\b", "feed", "rss", "news feed", "newsfeed",
                          "auto", "automated", "headlines", "alerts", "mirror", "unofficial feed"])
DESC_TERMS = TermMatcher(["bot", "automated", "automatic", "auto-post*", "autopost*", "rss", "feed",
                          "not monitored", "unmonitored", "mirror of", "cross-post*", "crosspost*",
                          "bridged from", "posts every", "latest headlines"])
TEXT_TEMPLATES = TermMatcher(["re:^feed:", "re:^\\[rss\\]", "re:^new post:", "re:^#?breaking:",
                              "re:^by: .+ on (?:mon|tues|wednes|thurs|fri|satur|sun)day"])
BRIDGE_HANDLE_SUFFIXES = (".ap.brid.gy", ".brid.gy", ".bsky.brid.gy", ".mostr.pub")

WEIGHTS = {
    "self_label_bot": 1.0,       # account self-labelled as bot
    "bridge_account": 0.6,       # bridged from fediverse / nostr (cross-posting)
    "name_signal": 0.35,
    "description_signal": 0.35,
    "template_text": 0.3,
    "high_link_share": 0.2,      # >= 90% of posts carry an external link
    "regular_timing": 0.2,       # very regular inter-post intervals
    "no_interaction": 0.15,      # never replies / mentions / quotes
}


def _cv_interval(ts: pd.Series) -> float:
    t = ts.sort_values().astype("int64").to_numpy() / 1e9
    if len(t) < 5:
        return np.nan
    d = np.diff(t)
    return float(d.std() / d.mean()) if d.mean() > 0 else 0.0


def bot_scores(posts: pd.DataFrame, profiles: pd.DataFrame | None = None, threshold: float = 0.5) -> pd.DataFrame:
    """Return one row per author_did with indicator columns, bot_score in [0,1], is_bot."""
    g = posts.groupby("author_did")
    feats = pd.DataFrame({
        "n_posts": g.size(),
        "link_share": g["external_urls"].agg(lambda s: float(np.mean([len(x) > 0 for x in s]))),
        "template_share": g["text"].agg(lambda s: float(np.mean([TEXT_TEMPLATES.search(t or "") for t in s]))),
        "interaction_share": g.apply(lambda d: float(np.mean(
            d["reply_parent"].notna() | d["quote_uri"].notna() | d["mention_dids"].map(len).gt(0))),
            include_groups=False),
        "interval_cv": g["timestamp"].agg(_cv_interval),
        "handle": g["handle"].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else ""),
    })
    if profiles is not None and len(profiles):
        prof = profiles.set_index("did")
        feats = feats.join(prof[["display_name", "description", "self_labels"]], how="left")
    else:
        feats["display_name"], feats["description"], feats["self_labels"] = "", "", [[] for _ in range(len(feats))]
    feats["description"] = feats["description"].fillna("")
    feats["display_name"] = feats["display_name"].fillna("")

    ind = pd.DataFrame(index=feats.index)
    ind["self_label_bot"] = feats["self_labels"].map(lambda l: isinstance(l, list) and "bot" in l)
    ind["bridge_account"] = feats["handle"].fillna("").str.endswith(BRIDGE_HANDLE_SUFFIXES)
    ind["name_signal"] = [NAME_TERMS.search(f"{h} {n}") for h, n in zip(feats["handle"].fillna(""), feats["display_name"])]
    ind["description_signal"] = feats["description"].map(DESC_TERMS.search)
    ind["template_text"] = feats["template_share"] >= 0.5
    ind["high_link_share"] = (feats["link_share"] >= 0.9) & (feats["n_posts"] >= 5)
    ind["regular_timing"] = feats["interval_cv"] < 0.3
    ind["no_interaction"] = (feats["interaction_share"] == 0) & (feats["n_posts"] >= 5)

    score = sum(ind[k].astype(float) * w for k, w in WEIGHTS.items())
    out = feats.drop(columns=["description", "display_name", "self_labels"]).join(ind)
    out["bot_score"] = score.clip(0, 1)
    out["is_bot"] = out["bot_score"] >= threshold
    return out.reset_index().rename(columns={"index": "author_did"})
