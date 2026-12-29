"""Features that only use what was known before a post went live."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_HISTORY = 3
HISTORY_WINDOW = 10
RECENT_FOR_BASELINE = 5
DAY = np.timedelta64(1, "D")

FEATURES = [
    "n_history", "hist_center", "hist_spread", "last_vs_center", "days_since_last",
    "same_category_share", "category_code", "hour_ist", "weekday", "title_len",
    "title_has_digit", "title_caps_share", "tag_count", "cat_volume_ratio",
    "cat_views_shift", "center_vs_category",
]
CATEGORICAL = ["category_code"]


def _naive(series: pd.Series) -> np.ndarray:
    return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[s]")


def category_codes(posts: pd.DataFrame) -> dict:
    return {name: i for i, name in enumerate(sorted(posts["category"].unique()))}


class CategoryContext:
    """What a category looked like in the four weeks before a given moment."""

    def __init__(self, posts: pd.DataFrame):
        self.table = {}
        for name, group in posts.groupby("category"):
            group = group.sort_values("known_at", kind="stable")
            self.table[name] = (_naive(group["known_at"]), np.log10(group["views"].to_numpy(float)))

    def at(self, category: str, when: np.datetime64) -> tuple[float, float, float]:
        known, logv = self.table.get(category, (np.array([], "datetime64[s]"), np.array([])))
        start, middle, end = (np.searchsorted(known, when - d * DAY) for d in (28, 14, 0))
        older, newer = logv[start:middle], logv[middle:end]
        ratio = (len(newer) + 1) / (len(older) + 1)
        shift = float(np.median(newer) - np.median(older)) if len(older) and len(newer) else 0.0
        recent = logv[start:end]
        level = float(np.median(recent)) if len(recent) else np.nan  # unknown, not guessed
        return ratio, shift, level


def post_traits(title: str) -> dict:
    letters = [c for c in title if c.isascii() and c.isalpha()]
    return {
        "title_len": len(title),
        "title_has_digit": int(any(c.isdigit() for c in title)),
        "title_caps_share": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
    }


def history_row(hist: pd.DataFrame, when: np.datetime64, category: str, traits: dict,
                hour_ist: int, weekday: int, tag_count: int, codes: dict,
                context: CategoryContext) -> dict:
    """Features for one post. `hist` must already be limited to what was known at `when`."""
    recent = hist.tail(HISTORY_WINDOW)
    logv = np.log10(recent["views"].to_numpy(float))
    center = float(np.median(logv))
    last_published = _naive(recent["published_at"])[-1]
    ratio, shift, level = context.at(category, when)
    return {
        "n_history": len(hist),
        "hist_center": center,
        "hist_spread": float(np.std(logv)),
        "last_vs_center": float(logv[-1] - center),
        "days_since_last": float((when - last_published) / DAY),
        "same_category_share": float((recent["category"] == category).mean()),
        "category_code": codes.get(category, -1),
        "hour_ist": hour_ist,
        "weekday": weekday,
        "tag_count": tag_count,
        "cat_volume_ratio": ratio,
        "cat_views_shift": shift,
        "center_vs_category": center - level,
        **traits,
    }


def build(posts: pd.DataFrame) -> pd.DataFrame:
    """One row per post that has at least MIN_HISTORY earlier posts visible before it.

    Target `y` is log10(views) minus the creator's recent median log10(views):
    y = 0 means "as usual", y = 0.3 means about twice the usual.
    """
    codes = category_codes(posts)
    context = CategoryContext(posts)
    rows = []
    for creator, group in posts.groupby("creator", sort=True):
        group = group.sort_values(["published_at", "post_id"], kind="stable").reset_index(drop=True)
        published, known = _naive(group["published_at"]), _naive(group["known_at"])
        local = group["published_at"].dt.tz_convert("Asia/Kolkata")
        for i in range(len(group)):
            when = published[i]
            visible = (known <= when) & (published < when)
            if visible.sum() < MIN_HISTORY:
                continue
            hist = group[visible]
            post = group.iloc[i]
            row = history_row(hist, when, post["category"], post_traits(post["title"]),
                              local.iloc[i].hour, local.iloc[i].weekday(),
                              int(post["tag_count"]), codes, context)
            recent_views = hist["views"].tail(RECENT_FOR_BASELINE).to_numpy(float)
            row.update({
                "creator": creator,
                "category": post["category"],
                "published_at": post["published_at"],
                "known_at": post["known_at"],
                "views": float(post["views"]),
                "y": float(np.log10(post["views"]) - row["hist_center"]),
                "baseline_recent_mean": float(np.log10(recent_views.mean())),
            })
            rows.append(row)
    if not rows:
        raise ValueError("No creator has enough history to learn from.")
    return pd.DataFrame(rows).sort_values(["published_at", "creator"], kind="stable").reset_index(drop=True)
