"""End-to-end analysis and CSV export."""
from dataclasses import dataclass

import pandas as pd

from . import sentiment, textprep, topics


@dataclass
class Analysis:
    df: pd.DataFrame
    model: topics.TopicModel
    topic_table: pd.DataFrame


def analyse(raw: pd.DataFrame, text_col: str, rating_col=None, date_col=None, k: int = 6, max_rows: int = 20000) -> Analysis:
    df = textprep.prepare(raw, text_col, rating_col, date_col)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).reset_index(drop=True)
    df = pd.concat([df, sentiment.score(df["text"])], axis=1)
    model = topics.fit_topics(df["clean"], k=k)
    df["topic"] = model.assignment
    df["topic_label"] = [", ".join(model.top_words[t][:3]) for t in model.assignment]
    return Analysis(df, model, topics.topic_table(model, df))


def export_csv(a: Analysis) -> bytes:
    cols = [c for c in a.df.columns if c != "clean"]
    return a.df[cols].to_csv(index=False).encode("utf-8")
