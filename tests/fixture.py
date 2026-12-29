"""INVENTED data in the trending-file format, for tests only. Never report results from it."""
from __future__ import annotations

import numpy as np
import pandas as pd


def trending_rows(creators: int = 60, posts_each: int = 14, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2017-11-01T10:00:00Z")
    categories = [22, 23, 24, 26, 27, 28, 25]
    for c in range(creators):
        base = rng.uniform(4.2, 6.0)
        category = categories[c % len(categories)]
        day = rng.integers(0, 10)
        for p in range(posts_each):
            day += int(rng.integers(6, 18))
            published = start + pd.Timedelta(days=int(day), hours=int(rng.integers(0, 10)))
            views = int(10 ** (base + rng.normal(0, 0.25)))
            trending = published + pd.Timedelta(days=1)
            rows.append({
                "video_id": f"v{c}_{p}", "trending_date": trending.strftime("%y.%d.%m"),
                "title": f"Invented clip {p}", "channel_title": f"Invented channel {c}",
                "category_id": category, "publish_time": published.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "tags": "a|b|c", "views": views, "likes": int(views * rng.uniform(0.01, 0.05)),
                "comment_count": int(views * 0.001), "comments_disabled": False,
            })
    return pd.DataFrame(rows)
