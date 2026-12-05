import pandas as pd
import pytest

from reviewinsights import data, llm, pipeline, search, sentiment, terms, textprep, topics


def synth(n=120):
    a = ["the battery life is great and the charger works fast", "battery died quickly, terrible battery"]
    b = ["shipping was slow and the box arrived damaged", "delivery late, package damaged, awful shipping"]
    c = ["the screen is bright and the display is sharp", "love the display, gorgeous screen"]
    rows = []
    for i in range(n):
        g = [a, b, c][i % 3]
        rows.append(
            {"txt": g[i % 2] + f" item{i % 7}", "stars": [5, 1, 4][i % 3], "when": f"2024-{1 + i % 6:02d}-15"}
        )
    return pd.DataFrame(rows)


def test_clean_text():
    assert textprep.clean_text("Visit http://x.com NOW!!! It's 100% <b>great</b>") == "visit now it great"
    assert textprep.clean_text(None) == ""


def test_prepare_drops_empty_and_dupes():
    df = pd.DataFrame({"t": ["a good one", "a good one", "", None, "1234"], "r": [5, 5, 1, 1, 1]})
    out = textprep.prepare(df, "t", "r")
    assert list(out.text) == ["a good one"]
    with pytest.raises(ValueError):
        textprep.prepare(df, "nope")


def test_sentiment_direction():
    s = sentiment.score(["I love this, it is wonderful!", "Terrible, I hate it.", "It is a table."])
    assert list(s.sentiment_label) == ["positive", "negative", "neutral"]


def test_evaluate_vs_stars():
    ev = sentiment.evaluate_vs_stars([0.8, -0.7, 0.9, -0.5], [5, 1, 2, 3])
    assert ev["n_polar"] == 3 and abs(ev["binary_accuracy"] - 2 / 3) < 1e-9


def test_ngrams():
    t = terms.top_ngrams(["battery life good", "battery life bad", "screen good"], n=2, k=5, min_df=2)
    assert t.term.iloc[0] == "battery life"


def test_topics_recover_themes():
    df = synth()
    A = pipeline.analyse(df, "txt", "stars", "when", k=3)
    words = [set(w) for w in A.model.top_words]
    assert (
        any("battery" in w for w in words)
        and any("shipping" in w or "damaged" in w for w in words)
        and any("screen" in w or "display" in w for w in words)
    )
    assert -1 <= A.model.coherence <= 1
    assert A.topic_table.reviews.sum() == len(A.df)
    assert len(A.topic_table.examples.iloc[0]) == 3
    with pytest.raises(ValueError):
        topics.fit_topics(["a b", "c d"], k=3)


def test_search_and_trend_and_export():
    A = pipeline.analyse(synth(), "txt", "stars", "when", k=3)
    hits = search.keyword_search(A.df, "battery charger")
    assert len(hits) > 0 and hits.text.str.contains("charger").all()
    assert search.keyword_search(A.df, "   ").empty
    assert len(search.keyword_search(A.df, "(.*")) == 0  # no regex injection
    tr = search.trend(A.df, "M")
    assert len(tr) == 6 and "mean_rating" in tr
    csv = pipeline.export_csv(A).decode()
    assert "sentiment" in csv.splitlines()[0] and "topic" in csv.splitlines()[0]
    assert search.trend(A.df.drop(columns="date")).empty


def test_sample_loads_and_guess():
    s = data.load_sample()
    assert len(s) == 2000
    g = data.guess_columns(s)
    assert g["text"] == "review" and g["rating"] == "stars"


def test_read_upload_bad():
    with pytest.raises(ValueError):
        data.read_upload(b"")


class FakeAnthropic:
    class messages:
        @staticmethod
        def create(**kw):
            class B:
                type = "text"
                text = "Battery theme."

            class R:
                content = [B()]

            return R()


def test_llm_mocked_and_no_key():
    p = llm.build_prompt(["battery"], ["good battery"], 0.5)
    assert llm.summarize(p, "Anthropic", "", "m", client=FakeAnthropic()) == "Battery theme."
    with pytest.raises(llm.LLMUnavailable):
        llm.summarize(p, "Anthropic", "", "m")
