"""Review Insights: Streamlit UI (logic lives in reviewinsights/)."""

import pandas as pd
import streamlit as st

from reviewinsights import (
    alerts,
    aspects,
    data,
    language,
    llm,
    pipeline,
    search,
    sentiment,
    sentiment_onnx,
    terms,
)

st.set_page_config(page_title="Review Insights", page_icon=":material/rate_review:", layout="wide")
st.title("Review Insights")
st.caption(
    "Turn a pile of reviews, survey answers or support tickets into themes and sentiment. No API key needed."
)

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Bundled sample", "Upload CSV", "Download from Hugging Face"])
    k = st.slider("Number of topics", 3, 12, 6)
    engine_label = st.radio(
        "Sentiment engine",
        ["VADER (instant)", "Transformer (DistilBERT, more accurate)"],
        help="Transformer = quantised DistilBERT-SST2 on CPU via ONNX; ~65 MB download once, about 30 ms per review. "
        "On the bundled sample: 83% vs 75% agreement with star ratings.",
    )
    engine = "transformer" if engine_label.startswith("Transformer") else "vader"
    st.header("Optional: AI topic summaries")
    provider = st.selectbox("Provider", ["Anthropic", "OpenAI"])
    model = st.selectbox("Model", llm.ANTHROPIC_MODELS if provider == "Anthropic" else llm.OPENAI_MODELS)
    secret_name = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"
    try:
        default_key = st.secrets.get(secret_name, "")
    except Exception:
        default_key = ""
    api_key = st.text_input(
        "API key", type="password", value=default_key, help="Used only for this session; never stored."
    )


@st.cache_data(show_spinner=False)
def _hf(n):
    return data.download_hf("test", n)


raw = None
try:
    if source == "Bundled sample":
        raw = data.load_sample()
    elif source == "Upload CSV":
        up = st.file_uploader("CSV file", type=["csv", "tsv", "txt"])
        if up:
            raw = data.read_upload(up)
    else:
        n = st.number_input("Reviews to download", 500, 5000, 3000, step=500)
        if st.button("Download"):
            with st.spinner("Downloading from huggingface.co ..."):
                st.session_state["hf"] = _hf(int(n))
        raw = st.session_state.get("hf")
except (ValueError, RuntimeError) as e:
    st.error(str(e))

if raw is None:
    st.info("Choose or upload a dataset to begin.")
    st.stop()

guess = data.guess_columns(raw)
cols = list(raw.columns)
c1, c2, c3 = st.columns(3)
text_col = c1.selectbox("Text column", cols, index=cols.index(guess["text"]))
rating_col = c2.selectbox(
    "Rating column (optional)", [None] + cols, index=([None] + cols).index(guess["rating"])
)
date_col = c3.selectbox("Date column (optional)", [None] + cols, index=([None] + cols).index(guess["date"]))


@st.cache_data(show_spinner=False, max_entries=4)
def _analyse(raw, text_col, rating_col, date_col, k, engine):
    return pipeline.analyse(raw, text_col, rating_col, date_col, k=k, engine=engine)


try:
    with st.spinner(
        "Analysing (the transformer engine takes ~30 s per 1,000 reviews) ..."
        if engine == "transformer"
        else "Analysing ..."
    ):
        A = _analyse(raw, text_col, rating_col, date_col, k, engine)
except sentiment_onnx.ModelUnavailable as e:
    st.error(f"{e} Switch the sidebar engine to VADER.")
    st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()
df = A.df
if date_col and df["date"].notna().sum() == 0:
    st.warning(f"No dates could be parsed from '{date_col}'; the trend tab is disabled.")

ne = language.non_english_share(df["language"])
if ne > 0.1:
    top_l = ", ".join(df.language[df.language != "en"].value_counts().head(3).index)
    st.warning(
        f"{ne:.0%} of reviews look non-English (top: {top_l}). Both sentiment engines and the topic stop-words "
        "are English-only, so results for those rows are unreliable. Filter them in the Export tab."
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Reviews analysed", f"{len(df):,}")
m2.metric(
    f"Mean sentiment ({'DistilBERT' if engine == 'transformer' else 'VADER'}, -1..1)",
    f"{df.sentiment.mean():+.2f}",
)
m3.metric("Negative share", f"{(df.sentiment_label == 'negative').mean():.0%}")
m4.metric(
    "Topic coherence (NPMI)",
    f"{A.model.coherence:+.3f}",
    help="Intrinsic, on this dataset. Higher is better; see README.",
)

tabs = st.tabs(["Terms", "Sentiment", "Aspects", "At-risk", "Topics", "Search", "Trend", "Export"])

with tabs[0]:
    a, b = st.columns(2)
    n = a.radio(
        "N-gram size",
        [1, 2, 3],
        horizontal=True,
        format_func=lambda x: {1: "words", 2: "bigrams", 3: "trigrams"}[x],
    )
    top = terms.top_ngrams(df["clean"], n=n, k=20, min_df=2 if len(df) > 30 else 1)
    a.dataframe(top, hide_index=True, width="stretch")
    if not top.empty:
        b.bar_chart(top.set_index("term")["reviews"])
    st.subheader("Word cloud")
    st.image(terms.wordcloud_image(df["clean"]))

with tabs[1]:
    st.bar_chart(df.sentiment_label.value_counts().reindex(["positive", "neutral", "negative"]).fillna(0))
    if rating_col:
        st.subheader("Sentiment vs your rating column")
        ev = sentiment.evaluate_vs_stars(df.sentiment, df.rating)
        st.write(
            f"On your {ev['n']:,} rated reviews: Spearman correlation {ev['spearman_rho']:.2f}; "
            f"agreement with positive (>=4) vs negative (<=2) ratings (3s excluded; assumes a 1-5 scale): "
            f"{ev['binary_accuracy']:.1%}."
        )
        st.bar_chart(pd.Series(ev["mean_compound_by_star"], name="mean sentiment"))

with tabs[2]:
    st.caption(
        "Sentences are matched to price / quality / delivery / support keywords and scored with VADER "
        "(sentence level, so a review can be positive on quality and negative on delivery)."
    )
    summ = aspects.aspect_summary(df)
    st.dataframe(
        summ,
        hide_index=True,
        width="stretch",
        column_config={
            "share_of_reviews": st.column_config.NumberColumn(format="percent"),
            "positive_share": st.column_config.NumberColumn(format="percent"),
            "negative_share": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.bar_chart(summ.set_index("aspect")["mean_sentiment"])

with tabs[3]:
    st.caption(
        "Rule-based: negativity + low rating + churn phrases (cancel, switching, refund, never again) "
        "or safety / legal terms. Transparent flags, no black box; treat it as a triage queue."
    )
    q1, q2 = st.columns(2)
    q1.metric("At-risk reviews", f"{int(df.at_risk.sum()):,}", f"{df.at_risk.mean():.1%} of all")
    q2.metric("Urgent (safety / legal)", f"{int(df.urgent.sum()):,}")
    queue = df[df.at_risk].sort_values(["urgent", "risk_score"], ascending=False)
    cols_q = [c for c in ["text", "rating", "sentiment", "risk_score", "risk_flags", "urgent"] if c in queue]
    st.dataframe(queue[cols_q].head(200), hide_index=True, width="stretch")

with tabs[4]:
    T = A.topic_table
    st.dataframe(T.drop(columns=["examples"]), hide_index=True, width="stretch")
    for _, r in T.iterrows():
        with st.expander(f"Topic {r.topic}: {r.label} ({r.reviews} reviews)"):
            st.write("**Top words:** " + r.top_words)
            for e in r.examples:
                st.markdown(f"> {e[:500]}")
            if st.button("Summarise with AI", key=f"sum{r.topic}"):
                try:
                    ms = r.get("mean_sentiment")
                    st.info(
                        llm.summarize(
                            llm.build_prompt(r.top_words.split(", "), r.examples, ms),
                            provider,
                            api_key,
                            model,
                        )
                    )
                except llm.LLMUnavailable as e:
                    st.warning(str(e))

with tabs[5]:
    q = st.text_input("Keywords (all must appear)")
    if q:
        hits = search.keyword_search(df, q)
        st.write(
            f"{len(hits)} matching reviews; mean sentiment {hits.sentiment.mean():+.2f}"
            if len(hits)
            else "No matches."
        )
        st.dataframe(hits[["text", "sentiment", "topic_label"]].head(200), hide_index=True, width="stretch")

with tabs[6]:
    if "date" not in df or df["date"].notna().sum() == 0:
        st.info("Pick a date column above to see sentiment over time. The bundled sample has no dates.")
    else:
        freq = st.radio("Period", ["D", "W", "M", "Q"], index=2, horizontal=True)
        tr = search.trend(df, freq)
        st.line_chart(tr.set_index("period")[["mean_sentiment"]])
        st.bar_chart(tr.set_index("period")["reviews"])
        st.subheader("Theme alerts (latest period vs earlier baseline)")
        al = alerts.theme_alerts(df, freq if freq in ("D", "W", "M", "Q") else "W")
        if al.empty:
            st.write(
                "No theme spikes or sentiment drops in the latest period (needs 4+ periods of history)."
            )
        else:
            st.dataframe(al, hide_index=True, width="stretch")

with tabs[7]:
    st.download_button(
        "Download CSV (sentiment + topic per row)", pipeline.export_csv(A), "review_insights.csv", "text/csv"
    )
    st.dataframe(df.drop(columns=["clean"]).head(50), hide_index=True, width="stretch")
