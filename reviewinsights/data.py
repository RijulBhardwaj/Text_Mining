"""Data loading: bundled sample, uploaded CSV, optional runtime download from Hugging Face."""

import io
from pathlib import Path

import pandas as pd

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_reviews.csv"
HF_URL = "https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en/resolve/main/{split}.jsonl"


def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


def read_upload(file_or_bytes) -> pd.DataFrame:
    raw = file_or_bytes if isinstance(file_or_bytes, (bytes, bytearray)) else file_or_bytes.read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise ValueError("The file is empty.") from None
        except Exception as e:
            raise ValueError(f"Could not parse the file as CSV: {e}") from e
    raise ValueError("Could not decode the file.")


def download_hf(split: str = "test", n: int = 5000) -> pd.DataFrame:
    """Download a split of the Apache-2.0 Amazon reviews set (SetFit/amazon_reviews_multi_en) at runtime."""
    import requests

    try:
        r = requests.get(HF_URL.format(split=split), timeout=60)
        r.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Could not download from huggingface.co: {e}") from e
    df = pd.read_json(io.StringIO(r.text), lines=True).head(n)
    return pd.DataFrame({"review_id": df["id"], "review": df["text"], "stars": df["label"] + 1})


def guess_columns(df: pd.DataFrame) -> dict:
    """Heuristics for default dropdown choices."""
    obj = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    text = max(obj, key=lambda c: df[c].astype(str).str.len().mean()) if obj else df.columns[0]
    low = {c: str(c).lower() for c in df.columns}
    rating = next(
        (
            c
            for c in df.columns
            if any(k in low[c] for k in ("rating", "star", "score")) and pd.api.types.is_numeric_dtype(df[c])
        ),
        None,
    )
    date = next(
        (c for c in df.columns if any(k in low[c] for k in ("date", "time", "created")) and c != text), None
    )
    return {"text": text, "rating": rating, "date": date}
