"""VADER lexicon sentiment (the notebook's technique, via the dependency-free vaderSentiment package)."""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_an = SentimentIntensityAnalyzer()


def label_from_compound(c: float, thr: float = 0.05) -> str:
    return "positive" if c >= thr else "negative" if c <= -thr else "neutral"


def score(texts) -> pd.DataFrame:
    """Score raw (uncleaned) texts; VADER uses punctuation, caps and negations, so do not pre-clean."""
    comp = [_an.polarity_scores(t)["compound"] for t in texts]
    return pd.DataFrame({"sentiment": comp, "sentiment_label": [label_from_compound(c) for c in comp]})


def evaluate_vs_stars(compound, stars) -> dict:
    """Agreement of VADER with star ratings. Positive = 4-5 stars, negative = 1-2, 3-star excluded for accuracy."""
    from scipy.stats import spearmanr

    d = pd.DataFrame({"c": list(compound), "s": list(stars)}).dropna()
    polar = d[d.s != 3]
    truth = polar.s >= 4
    pred = polar.c >= 0.05
    # restrict to reviews VADER calls non-neutral for a second figure
    decided = polar[(polar.c >= 0.05) | (polar.c <= -0.05)]
    rho = spearmanr(d.c, d.s).statistic
    return {
        "n": int(len(d)),
        "n_polar": int(len(polar)),
        "binary_accuracy": float((truth == pred).mean()) if len(polar) else float("nan"),
        "binary_accuracy_decided_only": float(((decided.s >= 4) == (decided.c > 0)).mean())
        if len(decided)
        else float("nan"),
        "spearman_rho": float(rho),
        "mean_compound_by_star": {int(k): round(float(v), 3) for k, v in d.groupby("s").c.mean().items()},
    }
