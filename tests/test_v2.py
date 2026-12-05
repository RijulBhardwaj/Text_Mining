import numpy as np
import pandas as pd
import pytest

from reviewinsights import alerts, aspects, language, pipeline, risk, sentiment_onnx


def test_language_detection():
    assert language.detect_lang("This product is really great and arrived quickly") == "en"
    assert language.detect_lang("Das Produkt ist wirklich sehr gut und kam schnell an") == "de"
    assert language.detect_lang("1234 !!") == "unknown"
    assert language.non_english_share(["en", "de", "unknown", "en"]) == pytest.approx(1 / 3)


def test_aspects_sentence_level():
    t = [
        "Great quality, sturdy build. But delivery was late and the box was damaged.",
        "Nothing relevant here",
    ]
    a = aspects.score_aspects(t)
    assert a.loc[0, "aspect_quality"] > 0 > a.loc[0, "aspect_delivery"]
    assert np.isnan(a.loc[1, "aspect_price"])
    summ = aspects.aspect_summary(a)
    assert set(summ.aspect) == set(aspects.ASPECTS)
    assert summ.set_index("aspect").loc["quality", "mentions"] == 1


def test_risk_flags():
    texts = [
        "Terrible, I want a refund and will never buy again. Cancelling today.",
        "Charger started to smoke and burn my hand. Dangerous.",
        "Love it, works great, would return to this seller happily.",
    ]
    r = risk.score_risk(texts, [-0.8, -0.6, 0.9], [1, 1, 5])
    assert r.at_risk.tolist() == [True, True, False]
    assert r.urgent.tolist() == [False, True, False]
    assert "never again" in r.risk_flags[0]


def test_theme_alerts_spike():
    rng = np.random.default_rng(0)
    rows = []
    for w in range(6):
        for i in range(40):
            rows.append(
                {
                    "date": pd.Timestamp("2025-01-06") + pd.Timedelta(weeks=w, days=int(i % 5)),
                    "topic_label": "battery" if (w == 5 and i < 20) else "price",
                    "sentiment": rng.normal(0.3, 0.05),
                }
            )
    out = alerts.theme_alerts(pd.DataFrame(rows), "W")
    assert ("battery", "volume spike") in set(zip(out.topic_label, out.kind, strict=True))


def test_theme_alerts_needs_history():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "topic_label": ["a", "a"],
            "sentiment": [0.1, 0.1],
        }
    )
    assert alerts.theme_alerts(df).empty
    assert alerts.theme_alerts(pd.DataFrame({"topic_label": ["a"], "sentiment": [0.1]})).empty


def test_pipeline_has_new_columns():
    raw = pd.read_csv("data/sample_reviews.csv").head(300)
    a = pipeline.analyse(raw, "review", "stars", k=4)
    for c in ["language", "aspect_price", "risk_score", "urgent", "at_risk"]:
        assert c in a.df.columns


def test_onnx_unavailable_message(monkeypatch):
    sentiment_onnx._load.cache_clear()
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))
    )
    with pytest.raises(sentiment_onnx.ModelUnavailable):
        sentiment_onnx.predict(["x"])
    sentiment_onnx._load.cache_clear()


@pytest.mark.network
def test_onnx_real_model():
    s = sentiment_onnx.score(["I love this, it is excellent", "Awful, broke immediately, total waste"])
    assert s.sentiment[0] > 0.5 > -0.5 > s.sentiment[1]
