<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon mole in a miner helmet with a lamp, holding a pickaxe next to an Aa gem."></td>
<td>
<h1>Text Mining Toolkit</h1>
<b>One notebook that walks raw text through cleaning, tokenisation,</b><br>
<b>stemming, TF-IDF, entities and sentiment.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<img src="https://img.shields.io/badge/PYTHON-3.X-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.X">
<a href="https://colab.research.google.com/github/RijulBhardwaj/Text_Mining/blob/main/text_mining.ipynb"><img src="https://img.shields.io/badge/OPEN_IN-COLAB-F9AB00?style=for-the-badge&labelColor=0D1117" alt="OPEN IN: COLAB"></a>
<img src="https://img.shields.io/badge/NLP-NLTK_%2B_SPACY-09A3D5?style=for-the-badge&labelColor=0D1117" alt="NLP: NLTK + SPACY">
<img src="https://img.shields.io/badge/STACK-TF--IDF_%2B_VADER-F7931E?style=for-the-badge&labelColor=0D1117" alt="STACK: TF-IDF + VADER">
</p>
<p align="center">
<img src="https://img.shields.io/badge/NLTK-154F3C?style=flat" alt="NLTK">
<img src="https://img.shields.io/badge/spaCy-09A3D5?style=flat&logo=spacy&logoColor=white" alt="spaCy">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/Colab-F9AB00?style=flat&logo=googlecolab&logoColor=black" alt="Colab">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=jupyter+notebook+text_mining.ipynb" alt="Animated terminal line typing: jupyter notebook text_mining.ipynb">

<img src="assets/story.svg" width="100%" alt="Comic strip: a mole miner faces noisy raw text, cleans and tokenises it into TF-IDF, and ends up with one notebook using NLTK, spaCy and scikit-learn.">

<p><a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a></p>

<img src="assets/banner.svg" alt="Text Mining Toolkit: clean, tokenize, stem and lemmatize, then Bag-of-Words and TF-IDF, with entities and sentiment, in one notebook." width="900">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README rewritten to match the actual notebook; requirements added (PR #1).
- **2025-06-05**: Repository created; notebook uploaded.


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
