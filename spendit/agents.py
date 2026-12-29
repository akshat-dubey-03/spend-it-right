"""The three specialists: Trend Scout, Influencer Intel and Campaign Auditor."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import (DAY, HISTORY_WINDOW, MIN_HISTORY, CategoryContext, _naive,
                       history_row)

TREND_WEEKS = 8

# English words only, so titles in other scripts are not screened.
SENSITIVE = (r"(?i)\b(?:murder|killed|dead|death|suicide|rape|accident|attack|riot|scam|leaked|"
             r"arrest(?:ed)?|police|election|politic\w*|bjp|congress|porn|sexy?)\b")


# ---------------------------------------------------------------- Trend Scout
def trend_scout(posts: pd.DataFrame, as_of: np.datetime64) -> dict:
    """Weekly change in each category's share of all posts, using only earlier data.

    A share is used rather than a count, so that a week with little data collected
    does not make every category look as if it is shrinking.
    """
    known = _naive(posts["known_at"])
    weeks = [(known >= as_of - 7 * (w + 1) * DAY) & (known < as_of - 7 * w * DAY) for w in range(TREND_WEEKS)][::-1]
    totals = np.array([int(w.sum()) for w in weeks])
    usable = totals > 0
    out = {}
    for category in sorted(posts["category"].unique()):
        mask = posts["category"].to_numpy() == category
        counts = np.array([int((mask & w).sum()) for w in weeks])
        enough = usable.sum() >= 4 and counts.sum() >= 3 * TREND_WEEKS
        growth = 0.0
        if enough:
            share = np.log((counts[usable] + 1) / (totals[usable] + 1))
            growth = float(np.expm1(np.polyfit(np.arange(TREND_WEEKS)[usable], share, 1)[0]))
        label = "unclear" if not enough else "growing" if growth > 0.05 else "cooling" if growth < -0.05 else "steady"
        out[category] = {"weekly_growth": growth, "label": label, "weekly_posts": counts.tolist()}
    return out


# ----------------------------------------------------------- Influencer Intel
def influencer_intel(hist: pd.DataFrame, as_of: np.datetime64, model, codes: dict,
                     context: CategoryContext) -> dict:
    """Predicted views for the creator's next post, for each category they post in."""
    recent = hist.tail(HISTORY_WINDOW)
    local = recent["published_at"].dt.tz_convert("Asia/Kolkata")
    titles = recent["title"]
    traits = {
        "title_len": float(titles.str.len().median()),
        "title_has_digit": int(titles.str.contains(r"\d").mean() >= 0.5),
        "title_caps_share": float(np.median([
            sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t)) for t in titles])),
    }
    categories = list(recent["category"].value_counts().index)
    rows = [history_row(hist, as_of, c, traits, int(local.dt.hour.median()),
                        int(local.dt.weekday.mode().iloc[0]), int(recent["tag_count"].median()),
                        codes, context) for c in categories]
    frame = pd.DataFrame(rows)
    low, mid, high = model.predict(frame)
    center = frame["hist_center"].to_numpy()
    return {c: {"low": int(10 ** (center[i] + low[i])), "mid": int(10 ** (center[i] + mid[i])),
                "high": int(10 ** (center[i] + high[i])), "vs_usual": float(10 ** mid[i])}
            for i, c in enumerate(categories)}


# ----------------------------------------------------------- Campaign Auditor
def like_rate_norms(posts: pd.DataFrame) -> dict:
    """Median and spread of log10(likes per view) for each category."""
    valid = posts[(posts["likes"] > 0)]
    rate = np.log10(valid["likes"] / valid["views"])
    norms = {}
    for category, values in rate.groupby(valid["category"]):
        med = float(values.median())
        mad = float((values - med).abs().median()) * 1.4826
        norms[category] = (med, max(mad, 0.1))
    return norms


def campaign_auditor(hist: pd.DataFrame, norms: dict) -> list[str]:
    """Things a manager should check. A flag is not an accusation."""
    recent = hist.tail(HISTORY_WINDOW)
    flags = []
    views = recent["views"].to_numpy(float)
    if len(views) >= MIN_HISTORY and views.max() > 8 * np.median(views):
        flags.append("one recent post is more than 8 times their typical views")
    liked = recent[recent["likes"] > 0]
    if len(liked) >= MIN_HISTORY:
        scores = [(np.log10(r.likes / r.views) - norms[r.category][0]) / norms[r.category][1]
                  for r in liked.itertuples() if r.category in norms]
        if scores and np.median(scores) < -2.0:
            flags.append("likes per view are unusually low for their category")
        if scores and np.median(scores) > 2.0:
            flags.append("likes per view are unusually high for their category")
    if recent["title"].str.contains(SENSITIVE, regex=True).mean() >= 0.2:
        flags.append("several recent titles touch subjects a brand may want to avoid")
    if recent["comments_disabled"].mean() > 0.5:
        flags.append("comments are turned off on most recent posts")
    return flags
