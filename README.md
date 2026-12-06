<div align="center">

<img src="assets/mascot.svg" width="120" alt="Mole miner mascot">

# Review Insights

**Live app:** [https://rijulbhardwaj-text-mining-streamlit-app-ccr-89469e25-qxf-ommjmj.streamlit.app/](https://rijulbhardwaj-text-mining-streamlit-app-ccr-89469e25-qxf-ommjmj.streamlit.app/)

**Turn a pile of customer reviews, survey answers or support tickets into themes and sentiment, with no API key.**

[![CI](https://github.com/RijulBhardwaj/text_mining/actions/workflows/ci.yml/badge.svg?branch=ccr-89469e25-qxfhkm)](https://github.com/RijulBhardwaj/text_mining/actions/workflows/ci.yml) [![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/text_mining&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)

</div>

## Screenshots
![Sentiment tab](docs/screenshots/sentiment.png)
![Topics tab with share and top words](docs/screenshots/topics.png)
![At-risk triage tab](docs/screenshots/at-risk.png)

## Quick start
```
pip install -r requirements.txt
streamlit run streamlit_app.py
# open http://localhost:8501; the bundled 2,000-review sample loads by default
```

## Problem and audience
Product, support and research teams have thousands of free-text comments and no time to read them. Upload a CSV, pick the text column, and get top terms, sentiment, topics with representative quotes, keyword search, a time trend and a per-row CSV export.

## Who it's for
A support or CX lead who gets hundreds of reviews or tickets a week. In one upload they see which themes move, how
customers feel about price, quality, delivery and support, and a short triage queue of likely-to-churn or
safety/legal reviews, instead of reading everything. Comparable commercial tools (MonkeyLearn, Thematic, Chattermill)
are paid SaaS; this runs free on a laptop or Streamlit Community Cloud and keeps data in your session.

## Features
- Sentiment engine switch: VADER (instant) or quantised DistilBERT-SST2 on CPU via ONNX (pinned revision, ~65 MB download once).
- Aspect-based sentiment for price, quality, delivery, support (sentence-level).
- At-risk / urgent tab: rule-based churn phrases, safety and legal terms, plus negativity and low rating; transparent flags.
- Theme-trend alerts (volume spike / sentiment drop in the latest period vs baseline) when a date column exists.
- Language detection per review with a warning when more than 10% is non-English.
- Input: bundled sample, your own CSV (choose text, optional rating and date columns), or a runtime download from huggingface.co.
- Cleaning (from the original notebook): lowercase, strip URLs/HTML/digits/punctuation.
- Top words, bigrams, trigrams (by number of reviews mentioning them) and a word cloud.
- Sentiment with the VADER lexicon (no torch, no downloads).
- Topics: NMF on TF-IDF (scikit-learn), top words, share, mean sentiment/rating, and the 3 most representative reviews per topic.
- Keyword search (all terms must match), sentiment/volume trend by day/week/month/quarter when dates exist.
- CSV export with `sentiment`, `sentiment_label`, `topic`, `topic_label` per row, plus your original columns.
- Optional AI summary per topic: paste an Anthropic (default `claude-sonnet-5-5`, cheap `claude-haiku-5-5`) or OpenAI key in the sidebar, or set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` in Streamlit secrets. Without a key the button shows a message and nothing else changes. Keys are never stored.

## How it works
`reviewinsights/` holds the logic (`textprep`, `terms`, `sentiment`, `topics`, `search`, `pipeline`, `data`, `llm`); `streamlit_app.py` is a thin UI. The original `text_mining.ipynb` (NLTK/spaCy walkthrough on toy text) is kept for reference and is not needed to run the app.

## Metrics (reproduce: `python scripts/evaluate.py`, output in `data/metrics.json`)
Measured on the bundled sample: 2,000 Amazon product reviews, 400 per star rating.
- VADER vs star ratings: Spearman rho 0.56 between compound score and stars. Positive (4-5 stars) vs negative (1-2 stars) classification accuracy 75.3% on the 1,600 non-3-star reviews (chance is 50%). Mean compound by star: 1: -0.14, 2: +0.04, 3: +0.22, 4: +0.57, 5: +0.67. VADER is weakest on 1-2 star reviews that use mild or sarcastic language.
- Topic coherence (NPMI, document co-occurrence on the same corpus, top 10 words): k=3 0.014, k=4 0.054, k=5 0.031, k=6 -0.013, k=8 -0.081, k=10 -0.059. A random set of 10 frequent words scores about -0.40 (k=6 baseline), so topics are better than random but coherence is modest: short reviews on many product types give diffuse topics. Treat topics as exploration aids; k=4 to 5 scored best here.

### Sentiment before -> after (reproduce: `python scripts/evaluate_sentiment.py`, `data/metrics_sentiment.json`)
Same 2,000-review sample, vs star ratings (positive 4-5 vs negative 1-2, 3-star excluded):
| Engine | Binary accuracy | Spearman rho | CPU time, 2,000 reviews |
|---|---|---|---|
| VADER (before) | 75.3% | 0.56 | 2.6 s |
| DistilBERT-SST2 ONNX int8 (after) | 83.4% | 0.71 | 55 s |

The transformer is trained on movie-review sentences, so it is binary and rarely neutral (neutral = |score| < 0.4).
Risk detector on the same sample, using the transformer score: at-risk share by star 1: 62.5%, 2: 16.5%, 3: 1.0%,
4: 0.0%, 5: 0.5%. This shows the flag tracks stars; it is not a precision/recall measurement against human labels.
Aspect sentiment and theme alerts are covered by unit tests (synthetic data), not benchmarked.

## Limitations
- Risk rules produce false positives (for example "fake", "scam" inside product descriptions); use as triage, not a verdict.
- Aspect detection is a keyword lexicon; it misses synonyms and implicit mentions.
- Language detection only warns; there is no translation and both engines are English-only.
- Embedding/BERTopic-style topics were evaluated and not built (see docs/DECISIONS.md).
- Sample data has no dates, so the trend view needs your own dated CSV.
- English only; VADER is a general lexicon and misses domain slang and sarcasm. The rating check assumes a 1-5 scale.
- NMF topics are fixed in number, may mix themes, and the "product, received, time" style topic collects generic complaint language.
- Analysis uses up to 20,000 rows (random subsample beyond that).
- AI summaries send topic words and 3 review excerpts to the provider you choose.

## Tests
`pip install -r requirements-dev.txt && python -m pytest -q -m "not network"` (21 tests plus 1 network test that downloads the transformer model) and `ruff check .`. CI runs the offline set.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest              # add -m 'not network' to skip the model-download test
ruff check .
```

## Deploy
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/text_mining&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py) (one tap). Manual: share.streamlit.io: select this repo, branch `ccr-89469e25-qxfhkm`, main file `streamlit_app.py`, Python 3.13. The transformer engine downloads its model from huggingface.co on first use (needs outbound access; VADER works without it). Optionally add `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` under Secrets.

## Data & licences
`data/sample_reviews.csv` is a sample of [SetFit/amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) (Apache-2.0).
