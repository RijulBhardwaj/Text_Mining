"""Urgent / churn-risk review detector: transparent rules combined with sentiment and rating."""

import re

import numpy as np
import pandas as pd

CHURN = {
    "cancel": r"\bcancel(?:l?ed|l?ing|lation)?\b|\bunsubscrib\w+",
    "switching": r"\b(switch(?:ed|ing)? to|moving to|going to (?:buy|use|try)|competitor|alternative|found (?:a )?better)\b",
    "refund/return": r"\brefund\w*|\bmoney back\b|\bchargeback\b|\bsend (?:it )?back\b|\breturn(?:ed|ing)?\b",
    "never again": r"\bnever (?:again|buy|buying|order|use)\b|\bwill not (?:buy|order|use)\b|\bwon't (?:buy|order|use)\b"
    r"|\bnot (?:buying|ordering) again\b|\bdo(?:n't| not) (?:buy|bother|waste)\b|\bstay away\b",
    "waste/ripoff": r"\bwaste of (?:money|time)\b|\brip[- ]?off\b|\bscam\b|\bfraud\b|\bworst\b",
}
URGENT = {
    "safety": r"\b(fire|burn(?:ed|t|ing)?|smok(?:e|ing)|sparks?|explod\w*|shock(?:ed)?|injur\w*|hospital|unsafe|dangerous|"
    r"overheat\w*|choking|allergic|rash|poison\w*)\b",
    "legal/public": r"\b(lawyer|lawsuit|sue|attorney|legal action|bbb|report(?:ing)? (?:you|this|them)|consumer protection|"
    r"fraud|scam|counterfeit|fake)\b",
}
_C = {k: re.compile(v, re.I) for k, v in CHURN.items()}
_U = {k: re.compile(v, re.I) for k, v in URGENT.items()}


def flag(text) -> dict:
    t = str(text)
    churn = [k for k, rx in _C.items() if rx.search(t)]
    urgent = [k for k, rx in _U.items() if rx.search(t)]
    return {"churn_flags": churn, "urgent_flags": urgent}


def score_risk(texts, sentiment, rating=None) -> pd.DataFrame:
    """risk_score 0..1 = 0.35*negativity + 0.15*low rating + 0.12 per churn phrase (max 0.5); `urgent` = safety/legal hit
    on a non-positive review. `at_risk` = risk_score >= 0.5 or urgent."""
    sent = np.asarray(sentiment, dtype=float)
    neg = np.clip(-sent, 0, 1)
    low = np.zeros(len(sent))
    if rating is not None:
        r = pd.to_numeric(pd.Series(list(rating)), errors="coerce").to_numpy()
        low = np.where(np.isnan(r), 0.0, np.clip((3 - r) / 2, 0, 1))
    fl = [flag(t) for t in texts]
    n_churn = np.array([len(f["churn_flags"]) for f in fl])
    score = np.clip(0.35 * neg + 0.15 * low + np.minimum(0.12 * n_churn, 0.5), 0, 1)
    # a churn phrase alone in an otherwise positive review is weak evidence
    score = np.where(sent > 0.3, score * 0.6, score)
    urgent = np.array([bool(f["urgent_flags"]) for f in fl]) & (sent <= 0.3)
    flags = ["; ".join(f["churn_flags"] + f["urgent_flags"]) for f in fl]
    out = pd.DataFrame({"risk_score": score.round(3), "risk_flags": flags, "urgent": urgent})
    out["at_risk"] = (out.risk_score >= 0.5) | out.urgent
    return out
