"""Top terms, n-grams, word cloud."""

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

EXTRA_STOP = {
    "just",
    "really",
    "like",
    "don",
    "didn",
    "doesn",
    "ve",
    "ll",
    "isn",
    "wasn",
    "bought",
    "buy",
    "one",
    "get",
    "got",
    "use",
    "used",
}
STOP = sorted(set(ENGLISH_STOP_WORDS) | EXTRA_STOP)


def top_ngrams(clean_texts, n: int = 1, k: int = 20, min_df: int = 2) -> pd.DataFrame:
    """Most frequent n-grams by document frequency (how many reviews mention it)."""
    cv = CountVectorizer(stop_words=STOP if n == 1 else None, ngram_range=(n, n), min_df=min_df, binary=True)
    if n > 1:  # drop n-grams made only of stopwords / starting or ending with one
        cv.set_params(token_pattern=r"(?u)\b[a-z][a-z]+\b")
    try:
        X = cv.fit_transform(clean_texts)
    except ValueError:
        return pd.DataFrame(columns=["term", "reviews"])
    freq = pd.Series(X.sum(axis=0).A1, index=cv.get_feature_names_out())
    if n > 1:
        stop = set(STOP)
        keep = [t for t in freq.index if t.split()[0] not in stop and t.split()[-1] not in stop]
        freq = freq[keep]
    return freq.nlargest(k).rename_axis("term").reset_index(name="reviews")


def wordcloud_image(clean_texts, max_words: int = 80):
    from wordcloud import WordCloud

    text = " ".join(clean_texts)
    return (
        WordCloud(
            width=900,
            height=400,
            background_color="white",
            stopwords=set(STOP),
            max_words=max_words,
            collocations=False,
            colormap="viridis",
        )
        .generate(text)
        .to_image()
    )
