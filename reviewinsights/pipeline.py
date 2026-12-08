"""End-to-end analysis and CSV export."""

from dataclasses import dataclass

import pandas as pd

from . import aspects, language, risk, sentiment, sentiment_onnx, textprep, topics


@dataclass
class Analysis:
    df: pd.DataFrame
    model: topics.TopicModel
    topic_table: pd.DataFrame


def analyse(
    raw: pd.DataFrame,
    text_col: str,
    rating_col=None,
    date_col=None,
    k: int = 6,
    max_rows: int = 20000,
    engine: str = "vader",
    progress=None,
) -> Analysis:
    """engine: 'vader' (instant, lexicon) or 'transformer' (DistilBERT-SST2 ONNX, downloads ~65 MB once)."""
    df = textprep.prepare(raw, text_col, rating_col, date_col)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).reset_index(drop=True)
    sc = (
        sentiment_onnx.score(df["text"], progress=progress)
        if engine == "transformer"
        else sentiment.score(df["text"])
    )
    df = pd.concat([df, sc], axis=1)
    df["language"] = language.detect_all(df["text"]).to_numpy()
    df = pd.concat([df, aspects.score_aspects(df["text"])], axis=1)
    df = pd.concat(
        [df, risk.score_risk(df["text"], df["sentiment"], df["rating"] if "rating" in df else None)], axis=1
    )
    model = topics.fit_topics(df["clean"], k=k)
    df["topic"] = model.assignment
    df["topic_label"] = [", ".join(model.top_words[t][:3]) for t in model.assignment]
    return Analysis(df, model, topics.topic_table(model, df))


def export_csv(a: Analysis) -> bytes:
    cols = [c for c in a.df.columns if c != "clean"]
    return a.df[cols].to_csv(index=False).encode("utf-8")
