<div align="center">

<img src="assets/mascot.svg" width="120" alt="Mole miner mascot">

# Review Insights

**Turn a pile of customer reviews, survey answers or support tickets into themes and sentiment, with no API key.**

</div>

## Problem and audience
Product, support and research teams have thousands of free-text comments and no time to read them. Upload a CSV, pick the text column, and get top terms, sentiment, topics with representative quotes, keyword search, a time trend and a per-row CSV export.

## Features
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

## Limitations
- Sample data has no dates, so the trend view needs your own dated CSV.
- English only; VADER is a general lexicon and misses domain slang and sarcasm. The rating check assumes a 1-5 scale.
- NMF topics are fixed in number, may mix themes, and the "product, received, time" style topic collects generic complaint language.
- Analysis uses up to 20,000 rows (random subsample beyond that).
- AI summaries send topic words and 3 review excerpts to the provider you choose.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest
```

## Deploy
share.streamlit.io: select this repo, branch, main file `streamlit_app.py`. Optionally add `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` under Secrets.

## Data licence
`data/sample_reviews.csv` is a sample of [SetFit/amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) (Apache-2.0).
