"""Language detection per review (langdetect, pure Python, deterministic seed)."""

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0


def detect_lang(text) -> str:
    t = str(text or "")[:400]
    if sum(c.isalpha() for c in t) < 3:
        return "unknown"
    try:
        return detect(t)
    except LangDetectException:
        return "unknown"


def detect_all(texts) -> pd.Series:
    return pd.Series([detect_lang(t) for t in texts], name="language")


def non_english_share(langs) -> float:
    s = pd.Series(list(langs))
    known = s[s != "unknown"]
    return float((known != "en").mean()) if len(known) else 0.0
