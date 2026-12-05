"""Compute the README metrics on the bundled sample. Run: python scripts/evaluate.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reviewinsights import data, sentiment, textprep, topics  # noqa: E402

raw = data.load_sample()
df = textprep.prepare(raw, "review", "stars")
sc = sentiment.score(df["text"])
res = {
    "dataset": "data/sample_reviews.csv (2000 Amazon reviews, 400 per star)",
    "n_reviews": len(df),
    "sentiment_vs_stars": sentiment.evaluate_vs_stars(sc.sentiment, df.rating),
}
res["npmi_coherence_by_k"] = topics.coherence_by_k(df["clean"]).round(4).to_dict("records")
# baseline: random words of same frequency band is overkill; use top-frequency words as a reference topic set
m = topics.fit_topics(df["clean"], k=6)
res["npmi_k6"] = m.coherence
import numpy as np  # noqa: E402

rng = np.random.default_rng(0)
X = m.vectorizer.transform(df["clean"])
dfreq = np.asarray((X > 0).sum(axis=0)).ravel()
vocab = m.vectorizer.get_feature_names_out()[np.argsort(dfreq)[::-1][:300]]  # 300 most frequent terms
rand = [list(rng.choice(vocab, 10, replace=False)) for _ in range(6)]
res["npmi_random_frequent_word_baseline_k6"] = topics.npmi_coherence(rand, list(df["clean"]))
out = Path(__file__).resolve().parent.parent / "data" / "metrics.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
