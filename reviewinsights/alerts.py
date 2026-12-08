"""Theme-trend alerts: flag topics whose share (or sentiment) in the latest period departs from the earlier baseline."""

import numpy as np
import pandas as pd


def theme_alerts(
    df: pd.DataFrame,
    freq: str = "W",
    min_count: int = 5,
    z_thr: float = 2.0,
    min_ratio: float = 1.5,
    min_baseline_periods: int = 3,
) -> pd.DataFrame:
    """Compare the LAST period with the mean/std of all earlier periods, per topic.
    Alert 'volume spike' when share is >= min_ratio x baseline, z >= z_thr and count >= min_count.
    Alert 'sentiment drop' when mean sentiment falls by >= 0.2 and z <= -z_thr."""
    cols = ["topic_label", "period", "kind", "latest", "baseline", "z", "count"]
    if "date" not in df or df["date"].notna().sum() == 0:
        return pd.DataFrame(columns=cols)
    d = df.dropna(subset=["date"]).copy()
    d["period"] = d["date"].dt.to_period(freq).dt.start_time
    periods = sorted(d["period"].unique())
    if len(periods) < min_baseline_periods + 1:
        return pd.DataFrame(columns=cols)
    last = periods[-1]
    tot = d.groupby("period").size()
    out = []
    for label, g in d.groupby("topic_label"):
        cnt = g.groupby("period").size().reindex(periods, fill_value=0)
        share = cnt / tot.reindex(periods)
        base, cur = share.iloc[:-1], share.iloc[-1]
        sd = max(base.std(ddof=1), 0.02)
        z = (cur - base.mean()) / sd
        if cnt.iloc[-1] >= min_count and z >= z_thr and cur >= min_ratio * max(base.mean(), 1e-9):
            out.append(
                {
                    "topic_label": label,
                    "period": last,
                    "kind": "volume spike",
                    "latest": float(cur),
                    "baseline": float(base.mean()),
                    "z": float(z),
                    "count": int(cnt.iloc[-1]),
                }
            )
        ms = g.groupby("period").sentiment.mean().reindex(periods)
        b = ms.iloc[:-1].dropna()
        if len(b) >= min_baseline_periods and not np.isnan(ms.iloc[-1]) and cnt.iloc[-1] >= min_count:
            sd = max(b.std(ddof=1), 0.05)
            z = (ms.iloc[-1] - b.mean()) / sd
            if z <= -z_thr and b.mean() - ms.iloc[-1] >= 0.2:
                out.append(
                    {
                        "topic_label": label,
                        "period": last,
                        "kind": "sentiment drop",
                        "latest": float(ms.iloc[-1]),
                        "baseline": float(b.mean()),
                        "z": float(z),
                        "count": int(cnt.iloc[-1]),
                    }
                )
    return pd.DataFrame(out, columns=cols).sort_values("z", key=abs, ascending=False).reset_index(drop=True)
