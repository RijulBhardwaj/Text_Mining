"""Aspect-based sentiment: price, quality, delivery, support (keyword lexicon + sentence-level VADER)."""

import re

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ASPECTS = {
    "price": r"\b(price[sd]?|pricey|cost[s]?|expensive|cheap(?:er|ly)?|afford\w*|overpriced|value|money|worth|bargain|deal|refund\w*)\b",
    "quality": r"\b(quality|well made|well-made|poorly made|durab\w+|flimsy|sturdy|broke\w*|broken|cheaply made|material|stitching|"
    r"build|construction|defect\w*|stopped working|works? (?:great|well|perfectly)|fell apart|last(?:s|ed|ing)?)\b",
    "delivery": r"\b(deliver\w*|ship\w*|arriv\w*|packag\w*|packed|shipping|late|courier|tracking|damaged in transit|box)\b",
    "support": r"\b(support|customer service|customer care|service|seller|response|responded|replacement|warranty|"
    r"contact(?:ed)?|helpful|rude|refund\w*|return\w*)\b",
}
_RX = {k: re.compile(v, re.I) for k, v in ASPECTS.items()}
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_an = SentimentIntensityAnalyzer()


def sentences(text) -> list:
    return [s.strip() for s in _SPLIT.split(str(text)) if s.strip()]


def score_aspects(texts) -> pd.DataFrame:
    """Per review and aspect: mean VADER compound of sentences mentioning the aspect (NaN if not mentioned)."""
    rows = []
    for t in texts:
        acc = {a: [] for a in ASPECTS}
        for s in sentences(t):
            hits = [a for a, rx in _RX.items() if rx.search(s)]
            if hits:
                c = _an.polarity_scores(s)["compound"]
                for a in hits:
                    acc[a].append(c)
        rows.append({f"aspect_{a}": (sum(v) / len(v) if v else float("nan")) for a, v in acc.items()})
    return pd.DataFrame(rows)


def aspect_summary(df: pd.DataFrame, thr: float = 0.05) -> pd.DataFrame:
    """One row per aspect: reviews mentioning it, share, mean score, positive/negative share among mentions."""
    out = []
    for a in ASPECTS:
        s = df[f"aspect_{a}"].dropna()
        out.append(
            {
                "aspect": a,
                "mentions": int(len(s)),
                "share_of_reviews": len(s) / max(len(df), 1),
                "mean_sentiment": float(s.mean()) if len(s) else float("nan"),
                "positive_share": float((s >= thr).mean()) if len(s) else float("nan"),
                "negative_share": float((s <= -thr).mean()) if len(s) else float("nan"),
            }
        )
    return pd.DataFrame(out)
