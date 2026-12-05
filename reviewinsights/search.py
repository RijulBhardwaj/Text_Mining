"""Keyword search and time trend."""

import re

import pandas as pd


def keyword_search(df: pd.DataFrame, query: str, whole_word: bool = True) -> pd.DataFrame:
    """Rows containing ALL whitespace-separated query terms (case-insensitive). Quote-free, no regex injection."""
    terms = [t for t in query.lower().split() if t]
    if not terms:
        return df.iloc[0:0]
    mask = pd.Series(True, index=df.index)
    for t in terms:
        pat = rf"\b{re.escape(t)}\b" if whole_word else re.escape(t)
        mask &= df["text"].str.contains(pat, case=False, regex=True, na=False)
    return df[mask]


def trend(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Per-period review count, mean sentiment and (if present) mean rating. Needs a parsed `date` column."""
    if "date" not in df or df["date"].notna().sum() == 0:
        return pd.DataFrame()
    d = df.dropna(subset=["date"]).copy()
    d["period"] = d["date"].dt.to_period(freq).dt.to_timestamp()
    agg = {"reviews": ("text", "size"), "mean_sentiment": ("sentiment", "mean")}
    if "rating" in d:
        agg["mean_rating"] = ("rating", "mean")
    return d.groupby("period").agg(**agg).reset_index()
