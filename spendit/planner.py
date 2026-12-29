"""Split the budget across creators, and explain what was given up."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

MAX_CREATORS = 12
CAP_SHARE = 0.25          # no creator takes more than a quarter of the budget
TEST_SHARE = 0.08         # a flagged creator gets at most this much, for one post
SECOND_POST_WEIGHT = 0.7  # assumed: a second post reaches partly the same people
ALWAYS_AVOID = ("News & Politics", "Nonprofits & Activism")
ESTIMATE = {"balanced": "mid", "safe": "low", "reach": "high"}


def candidates(catalog: dict, brief: dict) -> tuple[list, dict]:
    """Creators who can be considered, and the reason each other one cannot."""
    wanted = set(brief.get("categories") or [])
    avoid = set(ALWAYS_AVOID) | set(brief.get("avoid") or [])
    out, rejected = [], {}
    for c in catalog["creators"]:
        usable = {k: v for k, v in c["predictions"].items()
                  if k not in avoid and (not wanted or k in wanted)}
        blocked = sum(s for k, s in c["category_share"].items() if k in avoid)
        if c["id"] in (brief.get("exclude") or []):
            rejected[c["id"]] = "you asked for them to be left out"
        elif blocked >= 0.25:
            rejected[c["id"]] = "a quarter or more of their recent posts are in a category this campaign avoids"
        elif not usable:
            rejected[c["id"]] = "their recent posts do not match the campaign's categories"
        else:
            category = max(usable, key=lambda k: c["category_share"].get(k, 0))
            fit = sum(c["category_share"].get(k, 0) for k in wanted) if wanted else 1.0
            trend = catalog["trends"].get(category, {"weekly_growth": 0.0, "label": "unclear"})
            pred = usable[category]
            weight = (0.5 + 0.5 * fit) * (1 + float(np.clip(trend["weekly_growth"], -0.1, 0.1)))
            out.append({**c, "category": category, "fit": fit, "trend": trend["label"], "pred": pred,
                        "value": pred[ESTIMATE[brief.get("mode", "balanced")]] * weight})
    return out, rejected


def _solve(cands: list, budget: int, include: list) -> dict | None:
    """Integer programme: x = first post, y = second post. Returns {id: posts}."""
    n = len(cands)
    if n == 0:
        return {}
    price = np.array([c["price"] for c in cands], float)
    value = np.array([c["value"] for c in cands], float)
    flagged = np.array([bool(c["flags"]) for c in cands])
    ids = [c["id"] for c in cands]

    upper = np.ones(2 * n)
    upper[:n][price > CAP_SHARE * budget] = 0
    upper[n:][2 * price > CAP_SHARE * budget] = 0
    upper[:n][flagged & (price > TEST_SHARE * budget)] = 0
    upper[n:][flagged] = 0
    lower = np.zeros(2 * n)
    for cid in include:
        if cid in ids:
            i = ids.index(cid)
            if upper[i] == 0:
                return None
            lower[i] = 1

    constraints = [
        LinearConstraint(np.concatenate([price, price]), -np.inf, budget),
        LinearConstraint(np.hstack([-np.eye(n), np.eye(n)]), -np.inf, 0),
        LinearConstraint(np.concatenate([np.ones(n), np.zeros(n)]), -np.inf, MAX_CREATORS),
        LinearConstraint(np.concatenate([price * flagged, np.zeros(n)]), -np.inf, 2 * TEST_SHARE * budget),
    ]
    scale = max(value.max(), 1.0)
    objective = -np.concatenate([value, SECOND_POST_WEIGHT * value]) / scale
    objective = objective + 1e-9 * np.concatenate([price, price])  # on a tie, spend less
    result = milp(objective, constraints=constraints, integrality=np.ones(2 * n),
                  bounds=Bounds(lower, upper), options={"time_limit": 10, "mip_rel_gap": 1e-4})
    if result.x is None:
        return None
    chosen = np.round(result.x).astype(int)
    return {ids[i]: int(chosen[i] + chosen[n + i]) for i in range(n) if chosen[i]}


def _totals(lines: list) -> dict:
    return {k: int(sum(l[k] for l in lines)) for k in ("low", "mid", "high")}


def _reason(c: dict, rate: float) -> str:
    text = f"Expected at {c['pred']['vs_usual']:.2f} times their usual views"
    if c["trend"] in ("growing", "cooling"):
        text += f"; {c['category']} is {c['trend']}"
    if 1000 * c["price"] / max(1, c["typical_views"]) < 0.9 * rate:
        text += "; priced below the assumed rate (simulated)"
    return text


def _doubt(c: dict, usual_width: float) -> str:
    notes = []
    if c["flags"]:
        notes.append("Check first: " + "; ".join(c["flags"]))
    notes.append(f"Wrong if a first post gets under {count(c['pred']['low'])} views")
    if c["posts_seen"] < 5:
        notes.append(f"only {c['posts_seen']} earlier posts to learn from")
    if c["pred"]["high"] / max(1, c["pred"]["low"]) > 1.3 * usual_width:
        notes.append("less predictable than most creators here")
    if c["trend"] == "cooling":
        notes.append("the topic is losing momentum")
    return ". ".join(n[0].upper() + n[1:] for n in notes)


def make_plan(catalog: dict, brief: dict) -> dict:
    cands, rejected = candidates(catalog, brief)
    budget = int(brief["budget"])
    include = [i for i in (brief.get("include") or [])]
    chosen = _solve(cands, budget, include)
    problem = None
    if chosen is None:
        problem = "The creators you asked to include do not fit inside the budget and spending caps."
        chosen = _solve(cands, budget, []) or {}
    by_id = {c["id"]: c for c in cands}
    rate = catalog["price_assumption"]["rupees_per_1000_views"]
    widths = [c["pred"]["high"] / max(1, c["pred"]["low"]) for c in cands]
    usual_width = float(np.median(widths)) if widths else 1.0

    lines = []
    for cid, posts in chosen.items():
        c = by_id[cid]
        factor = 1 + SECOND_POST_WEIGHT * (posts - 1)
        lines.append({
            "id": cid, "posts": posts, "category": c["category"], "price_per_post": c["price"],
            "spend": c["price"] * posts, "low": int(c["pred"]["low"] * factor),
            "mid": int(c["pred"]["mid"] * factor), "high": int(c["pred"]["high"] * factor),
            "reason": _reason(c, rate), "doubt": _doubt(c, usual_width), "flagged": bool(c["flags"]),
        })
    lines.sort(key=lambda l: -l["spend"])

    others = sorted((c for c in cands if c["id"] not in chosen),
                    key=lambda c: -c["pred"]["mid"])[:4]
    given_up = []
    for c in others:
        if c["flags"]:
            why = "held back until checked: " + "; ".join(c["flags"])
        elif c["price"] > CAP_SHARE * budget:
            why = "one post would cost more than a quarter of the budget"
        else:
            why = "fewer expected views for the money than the creators chosen"
        given_up.append({"id": c["id"], "price_per_post": c["price"], "mid": c["pred"]["mid"], "why": why})

    spend = sum(l["spend"] for l in lines)
    return {
        "budget": budget, "spend": spend, "left": budget - spend, "lines": lines,
        "expected": _totals(lines), "given_up": given_up, "problem": problem,
        "considered": len(cands), "not_eligible": len(rejected), "mode": brief.get("mode", "balanced"),
    }


def why_not(catalog: dict, brief: dict, cid: str, plan: dict) -> str:
    known = {c["id"]: c for c in catalog["creators"]}
    if cid not in known:
        return f"I have no recent history for {cid}, so I cannot predict how they would do."
    if any(l["id"] == cid for l in plan["lines"]):
        return f"{cid} is already in the plan."
    cands, rejected = candidates(catalog, brief)
    if cid in rejected:
        return f"{cid} was not considered: {rejected[cid]}."
    c = next(x for x in cands if x["id"] == cid)
    budget = int(brief["budget"])
    if c["price"] > CAP_SHARE * budget:
        return (f"One post from {cid} costs {rupees(c['price'])} (simulated), more than a quarter "
                f"of the budget, so it breaks the per-creator cap.")
    if c["flags"] and c["price"] > TEST_SHARE * budget:
        return (f"{cid} needs a check first ({'; '.join(c['flags'])}), and one post costs more than "
                f"the small test spend allowed for a flagged creator.")
    forced = make_plan(catalog, {**brief, "include": list(brief.get("include") or []) + [cid]})
    if forced["problem"]:
        return f"{cid} cannot be added within the budget and spending caps."
    before, after = {l["id"] for l in plan["lines"]}, {l["id"] for l in forced["lines"]}
    dropped = ", ".join(sorted(before - after)) or "no one"
    change = forced["expected"]["mid"] - plan["expected"]["mid"]
    direction = "fewer" if change < 0 else "more"
    flag_note = f" They also need a check: {'; '.join(c['flags'])}." if c["flags"] else ""
    return (f"Adding {cid} at {rupees(c['price'])} a post would drop {dropped} and give "
            f"{count(abs(change))} {direction} expected views.{flag_note} "
            f"Say \"include {cid}\" if you still want them.")


def compare(old: dict, new: dict) -> list[str]:
    a, b = {l["id"]: l for l in old["lines"]}, {l["id"]: l for l in new["lines"]}
    changes = []
    if b.keys() - a.keys():
        changes.append("Added: " + ", ".join(sorted(b.keys() - a.keys())))
    if a.keys() - b.keys():
        changes.append("Removed: " + ", ".join(sorted(a.keys() - b.keys())))
    changes += [f"{i}: {a[i]['posts']} to {b[i]['posts']} posts" for i in sorted(a.keys() & b.keys())
                if a[i]["posts"] != b[i]["posts"]]
    if old["spend"] != new["spend"]:
        changes.append(f"Spend {rupees(old['spend'])} to {rupees(new['spend'])}")
    if old["expected"]["mid"] != new["expected"]["mid"]:
        changes.append(f"Expected views {count(old['expected']['mid'])} to {count(new['expected']['mid'])}")
    return changes or ["Nothing changed"]


def rupees(value: int) -> str:
    """Indian digit grouping: 1000000 -> ₹10,00,000."""
    s = str(int(value))
    head, tail = s[:-3], s[-3:]
    while len(head) > 2:
        tail, head = head[-2:] + "," + tail, head[:-2]
    return "₹" + (head + "," + tail if head else tail)


def count(value: int) -> str:
    if value >= 1_00_00_000:
        return f"{value / 1_00_00_000:.2f} crore"
    if value >= 1_00_000:
        return f"{value / 1_00_000:.2f} lakh"
    return f"{int(value):,}"
