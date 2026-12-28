"""Stance toward shipping-emission mitigation (Section 15).

Labels: supportive | critical | neutral_informational | uncertain

Two methods:
  lexicon     transparent baseline (weak; must be validated)
  supervised  TF-IDF + logistic regression trained on the human-coded sample
              (data/validation/gold_standard.csv from `shipsense validate score`)
Performance on the coded sample is reported by `shipsense validate score`.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..terms import TermMatcher

log = logging.getLogger("shipsense")

STANCE_LABELS = ["supportive", "critical", "neutral_informational", "uncertain"]

SUPPORTIVE = TermMatcher([
    "must cut", "need to cut", "needs to cut", "must reduce", "need to reduce", "should reduce",
    "cut emissions", "cut shipping emissions", "clean up shipping", "clean up ports",
    "phase out", "phase-out", "zero-emission ship*", "zero emission port*", "ambitious",
    "welcome*", "support*", "urge*", "call* on", "call* for", "demand*", "stronger rules",
    "stronger regulation*", "tighter", "enforce*", "levy now", "polluter pays", "#cleanshipping",
    "breakthrough", "historic agreement", "landmark", "good news", "great news",
])
CRITICAL = TermMatcher([
    "too expensive", "too costly", "cost of living", "job killer", "tax grab", "scam", "hoax",
    "overreach", "unrealistic", "won't work", "will not work", "pointless", "virtue signal*",
    "scrap the", "oppose*", "opposition to", "block*", "blocked", "delay*", "watered down",
    "water down", "weaken*", "undermine*", "greenwash*", "loophole*", "not enough", "too little",
    "failure", "failed", "backslid*", "betray*",
])
HEDGES = TermMatcher(["maybe", "unclear", "uncertain", "not sure", "might", "could be", "debate*", "question*"])

# NB: "greenwashing", "watered down", "not enough" criticise *weak* mitigation,
# i.e. often a pro-mitigation stance. The lexicon cannot resolve this; this is
# precisely why the supervised model + human validation are required.


def lexicon_stance(text: str) -> str:
    s, c = len(SUPPORTIVE.findall(text)), len(CRITICAL.findall(text))
    if s == 0 and c == 0:
        return "uncertain" if HEDGES.search(text) and "?" in text else "neutral_informational"
    if s > c:
        return "supportive"
    if c > s:
        return "critical"
    return "uncertain"


def supervised_stance(text: pd.Series, train: pd.DataFrame, seed: int = 42) -> tuple[pd.Series, dict]:
    """Train on coded data (columns: text, stance); return predictions and CV report."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    train = train.dropna(subset=["stance", "text"])
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    n_splits = int(min(5, train["stance"].value_counts().min()))
    report = {}
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pred = cross_val_predict(pipe, train["text"], train["stance"], cv=cv)
        report = classification_report(train["stance"], pred, output_dict=True, zero_division=0)
    pipe.fit(train["text"], train["stance"])
    return pd.Series(pipe.predict(text.fillna("")), index=text.index), report


def sentiment(text: pd.Series, model: str) -> pd.Series:
    """Optional auxiliary sentiment (negative/neutral/positive) with a transformer model."""
    from transformers import pipeline

    clf = pipeline("sentiment-analysis", model=model, truncation=True, max_length=256)
    out = clf(text.fillna("").tolist(), batch_size=32)
    return pd.Series([o["label"].lower() for o in out], index=text.index)


def assign_stance(posts: pd.DataFrame, text: pd.Series, method: str, coded_path=None, seed: int = 42):
    report = {}
    if method == "supervised":
        if coded_path is None or not coded_path.exists():
            raise SystemExit(f"supervised stance needs coded data at {coded_path}")
        coded = pd.read_csv(coded_path).merge(
            pd.DataFrame({"uri": posts["uri"], "text": text.values}), on="uri", how="inner")
        pred, report = supervised_stance(text, coded, seed)
    else:
        pred = text.map(lexicon_stance)
    return pred.values, report
