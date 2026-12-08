"""Before/after: VADER vs DistilBERT-SST2 (ONNX int8) against star ratings. Run: python scripts/evaluate_sentiment.py"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reviewinsights import data, risk, sentiment, sentiment_onnx, textprep  # noqa: E402

df = textprep.prepare(data.load_sample(), "review", "stars")
res = {"dataset": "data/sample_reviews.csv (2000 Amazon reviews, 400 per star)"}
t = time.time()
v = sentiment.score(df["text"])
res["vader"] = {**sentiment.evaluate_vs_stars(v.sentiment, df.rating), "seconds": round(time.time() - t, 2)}
t = time.time()
o = sentiment_onnx.score(df["text"])
res["distilbert_sst2_onnx_int8"] = {
    **sentiment.evaluate_vs_stars(o.sentiment, df.rating),
    "seconds_cpu": round(time.time() - t, 1),
}
r = risk.score_risk(df["text"], o.sentiment, df.rating)
r["stars"] = df.rating.to_numpy()
res["risk_at_risk_share_by_star"] = {
    int(k): round(float(x), 3) for k, x in r.groupby("stars").at_risk.mean().items()
}
res["urgent_share_by_star"] = {
    int(k): round(float(x), 3) for k, x in r.groupby("stars").urgent.mean().items()
}
out = Path(__file__).resolve().parent.parent / "data" / "metrics_sentiment.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
