"""Cleaning (ported from the notebook's clean_text: lowercase, strip URLs, punctuation, digits, whitespace)."""

import re
import string

import pandas as pd

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_PUNCT = str.maketrans({c: " " for c in string.punctuation if c != "'"})


def clean_text(text) -> str:
    """Lowercase, remove URLs/HTML/digits/punctuation, collapse whitespace. Apostrophes kept for contractions."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    t = str(text).lower()
    t = _URL.sub(" ", t)
    t = _HTML.sub(" ", t)
    t = re.sub(r"\d+", " ", t)
    t = t.translate(_PUNCT)
    t = re.sub(r"'s\b", "", t)
    t = t.replace("'", "")
    return re.sub(r"\s+", " ", t).strip()


def prepare(df: pd.DataFrame, text_col: str, rating_col=None, date_col=None) -> pd.DataFrame:
    """Return a normalised frame: text, clean, [rating], [date]. Drops empty texts and exact duplicates."""
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found.")
    out = pd.DataFrame({"text": df[text_col].astype("string").fillna("").str.strip()})
    if rating_col:
        out["rating"] = pd.to_numeric(df[rating_col], errors="coerce")
    if date_col:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    for c in df.columns:  # keep the user's other columns for export
        if c not in (text_col, rating_col, date_col):
            out[c] = df[c]
    out = out[out["text"].str.len() > 0].drop_duplicates(subset="text").reset_index(drop=True)
    out["clean"] = out["text"].map(clean_text)
    out = out[out["clean"].str.len() > 0].reset_index(drop=True)
    return out
