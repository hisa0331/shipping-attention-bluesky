"""NLP stage: dictionary topics, BERTopic, stance (+ optional sentiment).
Writes data/processed/posts_nlp.parquet and results/nlp/*."""
from __future__ import annotations

import logging

from ..config import Config
from ..io import read_parquet, write_csv, write_json, write_parquet
from ..preprocessing.filtering import analysis_text
from .stance import assign_stance, sentiment
from .topics import tag_posts, topic_prevalence

log = logging.getLogger("shipsense")


def run_nlp(cfg: Config, bertopic: bool | None = None):
    posts = read_parquet(cfg.path("processed", "posts.parquet"))
    kw = cfg.keywords()
    text = analysis_text(posts, cfg["preprocessing"]["include_link_card_text"])
    out = cfg.path("results", "nlp", mkdir=True)

    posts = tag_posts(posts, text, kw)
    write_csv(topic_prevalence(posts), out / "topic_prevalence.csv")
    write_csv(topic_prevalence(posts, by="month"), out / "topic_prevalence_monthly.csv")
    write_csv(topic_prevalence(posts, col="topic_groups"), out / "topic_group_prevalence.csv")
    write_csv(topic_prevalence(posts, by="month", col="topic_groups"), out / "topic_group_prevalence_monthly.csv")

    nlp = cfg["nlp"]
    posts["stance"], report = assign_stance(posts, posts["text"].fillna(""), nlp["stance"]["method"],
                                            cfg.path("validation", "gold_standard.csv"), cfg["project"]["seed"])
    if report:
        write_json(out / "stance_cv_report.json", report)
    write_csv(posts["stance"].value_counts().rename_axis("stance").reset_index(), out / "stance_counts.csv")

    if nlp["sentiment"]["enabled"]:
        posts["sentiment"] = sentiment(posts["text"], nlp["sentiment"]["model"])

    use_bt = nlp["bertopic"]["enabled"] if bertopic is None else bertopic
    if use_bt:
        model, assign, info, tot = fit_bertopic_safe(posts, text, nlp, cfg["project"]["seed"])
        if model is not None:
            posts = posts.merge(assign, on="uri", how="left")
            write_csv(info.drop(columns=[c for c in ("Representative_Docs",) if c in info]), out / "bertopic_topic_info.csv")
            write_csv(tot, out / "bertopic_topics_over_time.csv")
            model.save(str(out / "bertopic_model"), serialization="safetensors", save_ctfidf=True)

    write_parquet(posts, cfg.path("processed", "posts_nlp.parquet"))
    return posts


def fit_bertopic_safe(posts, text, nlp, seed):
    try:
        from .bertopic_model import fit_bertopic
        return fit_bertopic(posts, text, nlp, seed)
    except ImportError as e:
        log.warning("BERTopic unavailable (%s); skipped", e)
        return None, None, None, None
