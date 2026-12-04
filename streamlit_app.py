"""Review Insights: Streamlit UI (logic lives in reviewinsights/)."""
import pandas as pd
import streamlit as st

from reviewinsights import data, llm, pipeline, search, sentiment, terms, topics

st.set_page_config(page_title="Review Insights", page_icon="📝", layout="wide")
st.title("Review Insights")
st.caption("Turn a pile of reviews, survey answers or support tickets into themes and sentiment. No API key needed.")

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Bundled sample", "Upload CSV", "Download from Hugging Face"])
    k = st.slider("Number of topics", 3, 12, 6)
    st.header("Optional: AI topic summaries")
    provider = st.selectbox("Provider", ["Anthropic", "OpenAI"])
    model = st.selectbox("Model", llm.ANTHROPIC_MODELS if provider == "Anthropic" else llm.OPENAI_MODELS)
    secret_name = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"
    try:
        default_key = st.secrets.get(secret_name, "")
    except Exception:
        default_key = ""
    api_key = st.text_input("API key", type="password", value=default_key, help="Used only for this session; never stored.")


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
rating_col = c2.selectbox("Rating column (optional)", [None] + cols, index=([None] + cols).index(guess["rating"]))
date_col = c3.selectbox("Date column (optional)", [None] + cols, index=([None] + cols).index(guess["date"]))

try:
    with st.spinner("Analysing ..."):
        A = pipeline.analyse(raw, text_col, rating_col, date_col, k=k)
except ValueError as e:
    st.error(str(e))
    st.stop()
df = A.df
if date_col and df["date"].notna().sum() == 0:
    st.warning(f"No dates could be parsed from '{date_col}'; the trend tab is disabled.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Reviews analysed", f"{len(df):,}")
m2.metric("Mean sentiment (VADER, -1..1)", f"{df.sentiment.mean():+.2f}")
m3.metric("Negative share", f"{(df.sentiment_label == 'negative').mean():.0%}")
m4.metric("Topic coherence (NPMI)", f"{A.model.coherence:+.3f}", help="Intrinsic, on this dataset. Higher is better; see README.")

tabs = st.tabs(["Terms", "Sentiment", "Topics", "Search", "Trend", "Export"])

with tabs[0]:
    a, b = st.columns(2)
    n = a.radio("N-gram size", [1, 2, 3], horizontal=True, format_func=lambda x: {1: "words", 2: "bigrams", 3: "trigrams"}[x])
    top = terms.top_ngrams(df["clean"], n=n, k=20, min_df=2 if len(df) > 30 else 1)
    a.dataframe(top, hide_index=True, use_container_width=True)
    if not top.empty:
        b.bar_chart(top.set_index("term")["reviews"])
    st.subheader("Word cloud")
    st.image(terms.wordcloud_image(df["clean"]))

with tabs[1]:
    st.bar_chart(df.sentiment_label.value_counts().reindex(["positive", "neutral", "negative"]).fillna(0))
    if rating_col:
        st.subheader("Sentiment vs your rating column")
        ev = sentiment.evaluate_vs_stars(df.sentiment, df.rating)
        st.write(f"On your {ev['n']:,} rated reviews: Spearman correlation {ev['spearman_rho']:.2f}; "
                 f"agreement with positive (>=4) vs negative (<=2) ratings (3s excluded; assumes a 1-5 scale): "
                 f"{ev['binary_accuracy']:.1%}.")
        st.bar_chart(pd.Series(ev["mean_compound_by_star"], name="mean sentiment"))

with tabs[2]:
    T = A.topic_table
    st.dataframe(T.drop(columns=["examples"]), hide_index=True, use_container_width=True)
    for _, r in T.iterrows():
        with st.expander(f"Topic {r.topic}: {r.label} ({r.reviews} reviews)"):
            st.write("**Top words:** " + r.top_words)
            for e in r.examples:
                st.markdown(f"> {e[:500]}")
            if st.button("Summarise with AI", key=f"sum{r.topic}"):
                try:
                    ms = r.get("mean_sentiment")
                    st.info(llm.summarize(llm.build_prompt(r.top_words.split(", "), r.examples, ms), provider, api_key, model))
                except llm.LLMUnavailable as e:
                    st.warning(str(e))

with tabs[3]:
    q = st.text_input("Keywords (all must appear)")
    if q:
        hits = search.keyword_search(df, q)
        st.write(f"{len(hits)} matching reviews; mean sentiment {hits.sentiment.mean():+.2f}" if len(hits) else "No matches.")
        st.dataframe(hits[["text", "sentiment", "topic_label"]].head(200), hide_index=True, use_container_width=True)

with tabs[4]:
    if "date" not in df or df["date"].notna().sum() == 0:
        st.info("Pick a date column above to see sentiment over time. The bundled sample has no dates.")
    else:
        freq = st.radio("Period", ["D", "W", "M", "Q"], index=2, horizontal=True)
        tr = search.trend(df, freq)
        st.line_chart(tr.set_index("period")[["mean_sentiment"]])
        st.bar_chart(tr.set_index("period")["reviews"])

with tabs[5]:
    st.download_button("Download CSV (sentiment + topic per row)", pipeline.export_csv(A), "review_insights.csv", "text/csv")
    st.dataframe(df.drop(columns=["clean"]).head(50), hide_index=True, use_container_width=True)
