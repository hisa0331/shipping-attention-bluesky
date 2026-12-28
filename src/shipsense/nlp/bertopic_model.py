"""BERTopic topic model (Section 14) with topics-over-time."""
from __future__ import annotations

import logging
import re

import pandas as pd

log = logging.getLogger("shipsense")

_URL = re.compile(r"https?://\S+")
_MENTION = re.compile(r"@[\w.\-]+")


def clean_for_embedding(text: str) -> str:
    return _MENTION.sub("", _URL.sub("", text or "")).strip()


def fit_bertopic(posts: pd.DataFrame, text: pd.Series, cfg_nlp: dict, seed: int = 42):
    """Returns (model, assignments DataFrame, topic_info, topics_over_time)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    bt = cfg_nlp["bertopic"]
    docs = [clean_for_embedding(t) for t in text]
    keep = [i for i, d in enumerate(docs) if len(d) >= 20]
    docs_k = [docs[i] for i in keep]
    if len(docs_k) < 5 * bt["min_topic_size"]:
        log.warning("BERTopic skipped: only %d usable documents", len(docs_k))
        return None, None, None, None

    embedder = SentenceTransformer(bt["embedding_model"])
    emb = embedder.encode(docs_k, show_progress_bar=False, batch_size=64)
    model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=bt["min_topic_size"], metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2),
        nr_topics=bt.get("nr_topics"),
        calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(docs_k, emb)
    # reduce outliers so that more posts receive a topic (reported separately)
    try:
        topics_red = model.reduce_outliers(docs_k, topics, strategy="embeddings", embeddings=emb)
    except Exception:
        topics_red = topics
    sub = posts.iloc[keep]
    assign = pd.DataFrame({"uri": sub["uri"].values, "bertopic": topics, "bertopic_reduced": topics_red})
    info = model.get_topic_info()
    ts = sub["timestamp"].dt.tz_convert(None).dt.to_period("M").dt.to_timestamp().tolist()
    tot = model.topics_over_time(docs_k, ts, global_tuning=True, evolution_tuning=True)
    return model, assign, info, tot
