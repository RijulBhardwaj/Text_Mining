"""Optional key-based topic summaries (Anthropic default, OpenAI alternative). Everything else works without a key."""

ANTHROPIC_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]
OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o"]


class LLMUnavailable(Exception):
    pass


def build_prompt(top_words, examples, mean_sentiment=None) -> str:
    ex = "\n".join(f"- {e[:400]}" for e in examples)
    sent = (
        f"Average VADER sentiment of this group: {mean_sentiment:+.2f}.\n"
        if mean_sentiment is not None
        else ""
    )
    return (
        "These customer reviews were grouped by a topic model.\n"
        f"Top words: {', '.join(top_words)}\n{sent}Representative reviews:\n{ex}\n\n"
        "In 2 sentences, name the theme and say what customers are happy or unhappy about. "
        "Use only what is in the reviews above."
    )


def summarize(prompt: str, provider: str, api_key: str, model: str, client=None) -> str:
    if not api_key and client is None:
        raise LLMUnavailable("No API key: paste one in the sidebar to get AI topic summaries.")
    try:
        if provider == "Anthropic":
            if client is None:
                import anthropic

                client = anthropic.Anthropic(api_key=api_key, timeout=60)
            r = client.messages.create(
                model=model, max_tokens=300, messages=[{"role": "user", "content": prompt}]
            )
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key, timeout=60)
        r = client.chat.completions.create(
            model=model, max_tokens=300, messages=[{"role": "user", "content": prompt}]
        )
        return (r.choices[0].message.content or "").strip()
    except LLMUnavailable:
        raise
    except Exception as e:  # network/auth/model errors -> readable message, never a traceback in the UI
        raise LLMUnavailable(f"{type(e).__name__}: {str(e)[:200]}") from e
