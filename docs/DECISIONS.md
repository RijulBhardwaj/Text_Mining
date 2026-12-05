# Decisions (v2 upgrade): elephant / goldfish review

Research was kept light (no web searches were run; benchmarks below are from general knowledge of MonkeyLearn,
Thematic and Chattermill and are not verified quotes): buyers of those tools want aspect-level themes, trend
alerts and a triage queue for angry customers; common complaints are price, black-box scoring and opaque themes.
Persona: a support / CX lead at a small e-commerce or SaaS team who must find, each Monday, what customers
complain about and which unhappy customers might leave.

Elephant = what we know (data, 1 GB RAM / CPU deploy, past bugs). Goldfish = would a first-time user get it in 10 s.

| Feature / idea | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Cleaning, top n-grams, word cloud | Works, cheap | Familiar | KEEP |
| VADER sentiment | 75% star agreement, instant, no download | Fine as quick mode | KEEP (as fast option) |
| DistilBERT-SST2 ONNX int8 sentiment | 65 MB, ~30 ms/review CPU, no torch; fits 1 GB | "More accurate" is clear | ADD (measured 83% vs 75%) |
| NMF topics + NPMI coherence | Modest coherence, deterministic, fast | Understandable with quotes | KEEP |
| Embeddings + clustering topic option (BERTopic-lite) | fastembed model + UMAP/HDBSCAN adds RAM/cold start; unmeasured | Hard to explain k | CUT this round (not built) |
| Aspect-based sentiment (price, quality, delivery, support) | Keyword lexicon + sentence VADER, cheap, explainable | Buyers ask for exactly this | ADD |
| Urgent / churn-risk detector | Rules + sentiment + rating, transparent, false positives on "fake/scam" words | Actionable queue | ADD |
| Theme-trend alerts | Needs dated data; sample has none; z-score vs baseline | "What changed this week" | ADD |
| Multi-language detection | langdetect pure Python; models are English-only | Warning beats silent garbage | ADD (detect + warn, no translation) |
| Keyword search, trend, CSV export, LLM topic summaries | Work, tested | Useful | KEEP |
