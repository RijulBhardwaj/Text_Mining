"""NMF topic modelling on TF-IDF with top words, representative documents and NPMI coherence."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .terms import STOP


@dataclass
class TopicModel:
    top_words: list  # list[list[str]]
    doc_topic: np.ndarray  # n_docs x k weights
    assignment: np.ndarray  # argmax topic per doc
    coherence: float
    vectorizer: TfidfVectorizer


def fit_topics(clean_texts, k: int = 6, n_top: int = 10, seed: int = 0, min_df: int = 3) -> TopicModel:
    texts = list(clean_texts)
    if len(texts) < max(10, k):
        raise ValueError("Need at least 10 reviews (and more than k) for topic modelling.")
    vec = TfidfVectorizer(
        stop_words=STOP,
        min_df=min_df if len(texts) >= 50 else 1,
        max_df=0.5,
        token_pattern=r"(?u)\b[a-z][a-z]+\b",
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    if X.shape[1] < k:
        raise ValueError("Vocabulary too small for that many topics; lower k.")
    nmf = NMF(n_components=k, init="nndsvd", random_state=seed, max_iter=400)
    W = nmf.fit_transform(X)
    vocab = vec.get_feature_names_out()
    top = [[vocab[i] for i in comp.argsort()[::-1][:n_top]] for comp in nmf.components_]
    return TopicModel(top, W, W.argmax(axis=1), npmi_coherence(top, texts), vec)


def npmi_coherence(top_words, texts, n: int = 10) -> float:
    """Mean NPMI over word pairs in each topic's top words, document co-occurrence on the same corpus.
    Range -1..1, higher = words co-occur more than chance. Intrinsic measure (no external reference corpus)."""
    words = sorted({w for t in top_words for w in t[:n]})
    cv = CountVectorizer(vocabulary=words, binary=True, token_pattern=r"(?u)\b[a-z][a-z]+\b")
    B = cv.transform(texts).tocsc().astype(np.float64)
    N = B.shape[0]
    idx = {w: i for i, w in enumerate(cv.get_feature_names_out())}
    co = (B.T @ B).toarray()
    df = np.diag(co)
    eps = 1e-12
    scores = []
    for t in top_words:
        vals = []
        ws = t[:n]
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                i, j = idx[ws[a]], idx[ws[b]]
                pij, pi, pj = co[i, j] / N, df[i] / N, df[j] / N
                if pij <= 0:
                    vals.append(-1.0)
                else:
                    vals.append(np.log(pij / (pi * pj) + eps) / -np.log(pij + eps))
        scores.append(np.mean(vals) if vals else 0.0)
    return float(np.mean(scores))


def topic_table(model: TopicModel, df: pd.DataFrame, n_docs: int = 3) -> pd.DataFrame:
    """One row per topic: label, size, top words, mean sentiment/rating, representative reviews."""
    rows = []
    for t, words in enumerate(model.top_words):
        members = np.where(model.assignment == t)[0]
        order = members[np.argsort(model.doc_topic[members, t])[::-1]][:n_docs]
        row = {
            "topic": t,
            "label": ", ".join(words[:3]),
            "reviews": int(len(members)),
            "share": len(members) / max(len(df), 1),
            "top_words": ", ".join(words),
            "examples": [df["text"].iloc[i] for i in order],
        }
        if "sentiment" in df:
            row["mean_sentiment"] = (
                float(df["sentiment"].iloc[members].mean()) if len(members) else float("nan")
            )
        if "rating" in df:
            row["mean_rating"] = float(df["rating"].iloc[members].mean()) if len(members) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def coherence_by_k(clean_texts, ks=(3, 4, 5, 6, 8, 10), seed: int = 0) -> pd.DataFrame:
    out = []
    for k in ks:
        try:
            out.append({"k": k, "npmi_coherence": fit_topics(clean_texts, k=k, seed=seed).coherence})
        except ValueError:
            pass
    return pd.DataFrame(out)
