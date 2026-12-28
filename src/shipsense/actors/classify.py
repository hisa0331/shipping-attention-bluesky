"""Actor classification (RQ1) and the users table.

Rule-based classification on handle + display name + profile description,
with manual overrides (config/actor_overrides.csv). Accuracy must be reported
against the human-coded validation sample.
"""
from __future__ import annotations

import logging

import pandas as pd

from ..config import Config
from ..io import read_parquet, write_parquet
from ..preprocessing.bots import bot_scores
from ..terms import TermMatcher

log = logging.getLogger("shipsense")

# Coarse geographic indicators from handle TLD and profile text
TLD_COUNTRY = {".de": "DE", ".nl": "NL", ".se": "SE", ".jp": "JP", ".fr": "FR", ".es": "ES",
               ".uk": "GB", ".ca": "CA", ".au": "AU", ".no": "NO", ".dk": "DK", ".fi": "FI",
               ".be": "BE", ".it": "IT", ".nz": "NZ", ".ie": "IE", ".at": "AT", ".ch": "CH"}
PLACE_TERMS = {
    "US": ["USA", "United States", "California", "Los Angeles", "Long Beach", "New York", "Seattle", "Texas", "Houston"],
    "GB": ["United Kingdom", "London", "Scotland", "England", "Southampton"],
    "DE": ["Germany", "Deutschland", "Berlin", "Hamburg"],
    "NL": ["Netherlands", "Nederland", "Rotterdam", "Amsterdam"],
    "SE": ["Sweden", "Sverige", "Stockholm", "Gothenburg", "Göteborg"],
    "JP": ["Japan", "日本", "Tokyo", "東京", "Yokohama", "Kobe", "神戸"],
    "FR": ["France", "Paris", "Marseille"],
    "ES": ["Spain", "España", "Barcelona", "Madrid"],
    "BE": ["Belgium", "Antwerp", "Brussels"],
    "DK": ["Denmark", "Copenhagen"],
    "NO": ["Norway", "Oslo"],
    "CA": ["Canada", "Vancouver", "Montreal", "Toronto"],
    "AU": ["Australia", "Sydney", "Melbourne"],
    "SG": ["Singapore"],
}
_PLACE = {c: TermMatcher(t) for c, t in PLACE_TERMS.items()}


def geo_indicator(handle: str | None, text: str | None) -> str | None:
    handle = handle if isinstance(handle, str) else ""
    for tld, c in TLD_COUNTRY.items():
        if handle.endswith(tld) and not handle.endswith(".bsky.social"):
            return c
    for c, m in _PLACE.items():
        if m.search(text or ""):
            return c
    return None


class ActorClassifier:
    def __init__(self, rules_cfg: dict, overrides: pd.DataFrame | None = None):
        self.priority = rules_cfg["priority"]
        self.rules = {k: TermMatcher(v) for k, v in rules_cfg["rules"].items() if v}
        self.domains = rules_cfg["domains"]
        self.org_types = set(rules_cfg.get("organizational_types", []))
        self.overrides = dict(zip(overrides["did"], overrides["actor_type"])) if overrides is not None and len(overrides) else {}

    def classify_text(self, text: str) -> tuple[str, str]:
        """Return (actor_type, matched_terms)."""
        for t in self.priority:
            m = self.rules.get(t)
            if m is not None:
                hits = m.findall(text)
                if hits:
                    return t, "; ".join(sorted(set(hits)))[:200]
        return "general_user", ""

    def classify(self, users: pd.DataFrame) -> pd.DataFrame:
        users = users.copy()
        text = (users["handle"].fillna("") + " | " + users["display_name"].fillna("") + " | "
                + users["description"].fillna(""))
        res = [self.classify_text(t) for t in text]
        users["actor_type_rule"] = [r[0] for r in res]
        users["actor_rule_terms"] = [r[1] for r in res]
        ov = users["did"].map(self.overrides)
        users["actor_type"] = ov.fillna(users["actor_type_rule"])
        users["actor_type_source"] = ov.notna().map({True: "manual", False: "rule"})
        users.loc[users["missing"].fillna(False).astype(bool) & ov.isna(), "actor_type"] = "other"
        users["domain"] = users["actor_type"].map(self.domains).fillna("other")
        users["is_organization"] = users["actor_type"].isin(self.org_types)
        users["geo"] = [geo_indicator(h, d) for h, d in zip(users["handle"], users["description"])]
        return users


def build_users(cfg: Config) -> pd.DataFrame:
    posts = read_parquet(cfg.path("processed", "posts.parquet"))
    prof_path = cfg.path("processed", "profiles.parquet")
    profiles = read_parquet(prof_path) if prof_path.exists() else pd.DataFrame(
        columns=["did", "handle", "display_name", "description", "self_labels", "missing"])

    # every account that appears anywhere in the networks
    dids = set(posts["author_did"]) | {d for m in posts["mention_dids"] for d in m}
    dids |= set(posts["reply_parent_did"].dropna()) | set(posts["quote_did"].dropna())
    rp = cfg.path("processed", "reposts.parquet")
    if rp.exists():
        dids |= set(read_parquet(rp)["reposter_did"])
    lk = cfg.path("processed", "likes.parquet")
    if lk.exists():
        dids |= set(read_parquet(lk)["liker_did"])
    users = pd.DataFrame({"did": sorted(dids)}).merge(profiles, on="did", how="left")
    # fall back to handle seen in posts
    seen = posts.drop_duplicates("author_did").set_index("author_did")
    users["handle"] = users["handle"].fillna(users["did"].map(seen["handle"]))
    users["display_name"] = users["display_name"].fillna(users["did"].map(seen["display_name"]))
    users["missing"] = users["missing"].astype("boolean").fillna(False)

    ov_path = cfg.path("actor_overrides")
    overrides = pd.read_csv(ov_path, comment="#") if ov_path.exists() else None
    users = ActorClassifier(cfg.actor_rules(), overrides).classify(users)

    act = posts.groupby("author_did").agg(n_posts=("uri", "size"), first_post=("timestamp", "min"),
                                          last_post=("timestamp", "max"),
                                          lang_main=("lang", lambda s: s.mode().iat[0] if s.notna().any() else None))
    users = users.merge(act, left_on="did", right_index=True, how="left")
    users["n_posts"] = users["n_posts"].fillna(0).astype(int)
    users["in_corpus_author"] = users["n_posts"] > 0

    b = bot_scores(posts, profiles if len(profiles) else None, cfg["bots"]["threshold"])
    bcols = ["author_did", "bot_score", "is_bot", "self_label_bot", "bridge_account", "name_signal",
             "description_signal", "template_text", "high_link_share", "regular_timing", "no_interaction"]
    users = users.merge(b[bcols].rename(columns={"author_did": "did"}), on="did", how="left")
    users["is_bot"] = users["is_bot"].astype("boolean").fillna(False).astype(bool)
    users["bot_score"] = users["bot_score"].fillna(0.0)
    q = cfg["bots"]["high_activity_quantile"]
    thr = users.loc[users["in_corpus_author"], "n_posts"].quantile(q) if users["in_corpus_author"].any() else 0
    users["high_activity"] = users["n_posts"] > max(thr, 1)

    write_parquet(users, cfg.path("processed", "users.parquet"))
    log.info("users: %d accounts; actor types: %s", len(users), users["actor_type"].value_counts().to_dict())
    return users
