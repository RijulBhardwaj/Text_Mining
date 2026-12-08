"""Transformer sentiment on CPU: quantised DistilBERT-SST2 (ONNX, ~65 MB) via onnxruntime + tokenizers.

No torch. The model is downloaded from huggingface.co on first use and cached by huggingface_hub.
Score = P(positive) - P(negative), range -1..1.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

REPO = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
ONNX_FILE = "onnx/model_quantized.onnx"
REVISION = "0b6928efcb76139cae2c6881d49cda67fe119f42"  # pinned commit of the model repo
NEUTRAL_BAND = 0.4  # |score| below this is labelled neutral (binary model, so it is a confidence band)


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load():
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(REPO, ONNX_FILE, revision=REVISION)
        tok_path = hf_hub_download(REPO, "tokenizer.json", revision=REVISION)
    except Exception as e:  # network / missing optional deps
        raise ModelUnavailable(
            f"Could not load the transformer model ({type(e).__name__}: {e}). "
            "Falling back to VADER is possible."
        ) from e
    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    return sess, tok


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(texts, batch_size: int = 32, progress=None) -> np.ndarray:
    """Return score in [-1, 1] for each text (sorted by length internally for fast padding)."""
    texts = [str(t) if t else "" for t in texts]
    sess, tok = _load()
    names = {i.name for i in sess.get_inputs()}
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts))
    for s in range(0, len(texts), batch_size):
        idx = order[s : s + batch_size]
        enc = tok.encode_batch([texts[i] for i in idx])
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        feed = {k: v for k, v in feed.items() if k in names}
        p = _softmax(sess.run(None, feed)[0])
        out[idx] = p[:, 1] - p[:, 0]
        if progress:
            progress(min(s + batch_size, len(texts)) / len(texts))
    return out


def score(texts, progress=None) -> pd.DataFrame:
    sc = predict(texts, progress=progress)
    lab = np.where(sc >= NEUTRAL_BAND, "positive", np.where(sc <= -NEUTRAL_BAND, "negative", "neutral"))
    return pd.DataFrame({"sentiment": sc, "sentiment_label": lab})
