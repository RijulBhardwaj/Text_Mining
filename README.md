<div align="center">

<img src="assets/logo.svg" alt="logo" width="120" height="120">

# Text Mining Toolkit

**A hands-on notebook that walks raw text through cleaning, tokenization, stop-word removal, stemming and lemmatization, Bag-of-Words and TF-IDF, entity extraction and sentiment, using NLTK, spaCy and scikit-learn.**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RijulBhardwaj/Text_Mining/blob/main/text_mining.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-154f3c)
![spaCy](https://img.shields.io/badge/spaCy-en__core__web__sm-09A3D5?logo=spacy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)

<p><a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a></p>

<img src="assets/banner.svg" alt="Text Mining Toolkit: clean, tokenize, stem and lemmatize, then Bag-of-Words and TF-IDF, with entities and sentiment, in one notebook." width="900">

</div>

## Features

Covered in `text_mining.ipynb`:

- **Cleaning**: lowercase, URL removal, punctuation and digit removal, whitespace normalisation with `re` and `str.translate`.
- **Tokenization**: sentence and word tokens, NLTK versus spaCy side by side.
- **Stop words**: NLTK list versus spaCy `is_stop`, word-frequency counts with `Counter`.
- **Stemming and lemmatization**: `PorterStemmer`, `WordNetLemmatizer`, spaCy lemmas.
- **Vectorization**: `CountVectorizer` (Bag-of-Words) and `TfidfVectorizer`, shown as DataFrames.
- **Linguistic features**: POS tags, noun chunks, named entities (spaCy).
- **Sentiment**: NLTK VADER on example sentences.
- **Word cloud** of the cleaned text.

## Architecture

```mermaid
flowchart LR
  A[Raw text] --> B[Clean: lower, URLs, punctuation, digits]
  B --> C[Sentence + word tokens]
  C --> D[Stop words]
  D --> E[Stem / lemmatize]
  E --> F[BoW / TF-IDF]
  C --> G[POS, noun chunks, NER]
  B --> H[VADER sentiment]
  E --> I[Word cloud]
```

## Quickstart

Easiest: click the **Open in Colab** badge and run all cells (the first cell installs the libraries).

Locally:

```bash
pip install -r requirements.txt jupyter
python -m spacy download en_core_web_sm
jupyter notebook text_mining.ipynb
```

The notebook downloads the NLTK data it needs (`punkt`, `stopwords`, `wordnet`, `vader_lexicon` and friends) on first run. It works on short built-in sample strings; no dataset is required.

## Project structure

```
text_mining.ipynb   the notebook (all code)
requirements.txt
```

## Results

This is a tutorial-style notebook on built-in sample text, so it reports no benchmark metrics. Earlier versions of this README listed Word2Vec/GloVe, LDA topic modeling, K-means clustering and a classifier; those are not in the notebook and are on the roadmap instead.

## Roadmap

- Run on a real corpus (news or reviews) and keep the data under `data/`.
- Topic modeling (LDA) and document clustering (K-means).
- Text classification (sentiment or spam) with evaluation.
- Word embeddings (Word2Vec, GloVe).
