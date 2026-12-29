"""Turn posts plus a trained model into the creator catalog the planner reads."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .agents import campaign_auditor, influencer_intel, like_rate_norms, trend_scout
from .features import (HISTORY_WINDOW, MIN_HISTORY, CategoryContext, _naive,
                       category_codes)

# Assumed price of one sponsored post, in rupees per 1,000 typical views. SIMULATED.
RUPEES_PER_1000_VIEWS = 200.0
PRICE_EXPONENT = 1.0  # below 1.0 makes large creators cheaper per view
PRICE_SPREAD = 0.3    # +/- share standing in for negotiation
ACTIVE_WITHIN_DAYS = 60


def simulated_price(creator: str, typical_views: float, rate: float = RUPEES_PER_1000_VIEWS,
                    exponent: float = PRICE_EXPONENT, price_spread: float = PRICE_SPREAD,
                    reference: float = 200_000) -> int:
    """A made-up but repeatable price."""
    digest = hashlib.sha256(("price:" + creator).encode()).digest()
    spread = 1 - price_spread + 2 * price_spread * digest[0] / 255
    base = rate / 1000 * reference * (typical_views / reference) ** exponent
    return int(max(2000, round(base * spread / 500) * 500))


def build_catalog(posts: pd.DataFrame, model, as_of: pd.Timestamp,
                  rate: float = RUPEES_PER_1000_VIEWS, exponent: float = PRICE_EXPONENT,
                  price_spread: float = PRICE_SPREAD) -> dict:
    """Everything here is computed from posts visible before `as_of`.

    The only exception is `later`, kept apart so a manager can compare an approved
    plan with what really happened. The planner never reads it.
    """
    moment = np.datetime64(as_of.tz_convert("UTC").tz_localize(None), "s")
    visible = posts[(_naive(posts["known_at"]) <= moment) & (_naive(posts["published_at"]) < moment)]
    after = posts[_naive(posts["published_at"]) >= moment]
    codes = category_codes(visible)
    context = CategoryContext(visible)
    norms = like_rate_norms(visible)

    creators = []
    for creator, group in visible.groupby("creator", sort=True):
        hist = group.sort_values(["published_at", "post_id"], kind="stable")
        idle = (as_of - hist["published_at"].iloc[-1]).days
        if len(hist) < MIN_HISTORY or idle > ACTIVE_WITHIN_DAYS:
            continue
        recent = hist.tail(HISTORY_WINDOW)
        typical = float(recent["views"].median())
        creators.append({
            "id": creator,
            "posts_seen": int(len(hist)),
            "typical_views": int(typical),
            "category_share": {k: round(float(v), 3) for k, v in recent["category"].value_counts(normalize=True).items()},
            "price": simulated_price(creator, typical, rate, exponent, price_spread),
            "predictions": influencer_intel(hist, moment, model, codes, context),
            "flags": campaign_auditor(hist, norms),
        })

    later = {c: int(v) for c, v in after.groupby("creator")["views"].mean().items()}
    return {
        "as_of": as_of.date().isoformat(),
        "price_assumption": {"rupees_per_1000_views": rate, "exponent": exponent,
                             "spread": price_spread, "simulated": True},
        "trends": trend_scout(visible, moment),
        "creators": creators,
        "later": {c["id"]: later[c["id"]] for c in creators if c["id"] in later},
    }
