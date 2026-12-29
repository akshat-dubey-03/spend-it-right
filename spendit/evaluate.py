"""The four checks: later posts, two baselines, range coverage, and the plan itself."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import build_catalog
from .model import RangeModel
from .planner import CAP_SHARE, MAX_CREATORS, SECOND_POST_WEIGHT, make_plan

TRAIN_SHARE, CALIBRATION_SHARE = 0.60, 0.15
BUDGETS = (300_000, 600_000, 1_000_000, 2_000_000)
# (name, rupees per 1000 views, exponent, spread). With no spread, every creator costs the
# same per typical view, so any gain has to come from predicting who will beat their usual.
PRICINGS = (("same rate for all", 200.0, 1.0, 0.0),
            ("bigger creators cheaper", 200.0, 0.85, 0.0),
            ("rates vary by 30%", 200.0, 1.0, 0.3))
RANDOM_DRAWS = 500


def time_split(table: pd.DataFrame):
    """Split by publish date. A row may only be used to train if its result was
    already known before the next period starts."""
    t1 = table["published_at"].quantile(TRAIN_SHARE)
    t2 = table["published_at"].quantile(TRAIN_SHARE + CALIBRATION_SHARE)
    train = table[(table["published_at"] < t1) & (table["known_at"] < t1)]
    calibration = table[(table["published_at"] >= t1) & (table["published_at"] < t2) & (table["known_at"] < t2)]
    test = table[table["published_at"] >= t2]
    if min(len(train), len(calibration), len(test)) < 50:
        raise ValueError(f"Too little data to split: {len(train)}/{len(calibration)}/{len(test)} rows.")
    return train, calibration, test, t1, t2


def _errors(actual_y: np.ndarray, predicted_y: np.ndarray) -> dict:
    miss = predicted_y - actual_y
    return {"mae_log10": float(np.mean(np.abs(miss))),
            "median_abs_pct_error": float(np.median(np.abs(10 ** miss - 1)) * 100),
            "within_2x": float(np.mean(np.abs(miss) <= np.log10(2)) * 100)}


def _rank(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def _paired_interval(test: pd.DataFrame, a: np.ndarray, b: np.ndarray, seed: int = 7) -> list:
    """95% interval for (error of b - error of a), resampling whole creators."""
    frame = pd.DataFrame({"creator": test["creator"].to_numpy(),
                          "gain": np.abs(b - test["y"].to_numpy()) - np.abs(a - test["y"].to_numpy())})
    groups = frame.groupby("creator")["gain"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(2000):
        pick = groups[rng.integers(0, len(groups), len(groups))]
        draws.append(pick[:, 0].sum() / pick[:, 1].sum())
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def prediction_checks(test: pd.DataFrame, model) -> dict:
    low, mid, high = model.predict(test)
    y = test["y"].to_numpy(float)
    recent = test["baseline_recent_mean"].to_numpy(float) - test["hist_center"].to_numpy(float)
    inside = (y >= low) & (y <= high)

    def slice_(mask):
        return {"posts": int(mask.sum()), "coverage_pct": float(inside[mask].mean() * 100),
                "model_mae_log10": float(np.abs(mid[mask] - y[mask]).mean()),
                "recent_average_mae_log10": float(np.abs(recent[mask] - y[mask]).mean())}

    history = test["n_history"].to_numpy()
    by_category = {c: slice_(test["category"].to_numpy() == c)
                   for c, n in test["category"].value_counts().items() if n >= 40}
    return {
        "test_posts": int(len(test)), "test_creators": int(test["creator"].nunique()),
        "model": {**_errors(y, mid), "rank_correlation": _rank(mid, y)},
        "baseline_recent_average": {**_errors(y, recent), "rank_correlation": _rank(recent, y)},
        "extra_baseline_recent_median": _errors(y, np.zeros_like(y)),
        "gain_over_recent_average_95pct": _paired_interval(test, mid, recent),
        "gain_over_recent_median_95pct": _paired_interval(test, mid, np.zeros_like(y)),
        "range": {"target_pct": 80, "coverage_pct": float(inside.mean() * 100),
                  "below_pct": float((y < low).mean() * 100), "above_pct": float((y > high).mean() * 100),
                  "median_high_over_low": float(np.median(10 ** (high - low)))},
        "by_history": {name: slice_(mask) for name, mask in
                       {"3-4 earlier posts": history < 5, "5 or more": history >= 5}.items() if mask.sum() >= 20},
        "by_category": by_category,
    }


def _popular_plan(catalog: dict, budget: int, eligible: set) -> list:
    """Buy the biggest creators first, one post each, under the same caps and prices."""
    chosen, spent = [], 0
    for c in sorted(catalog["creators"], key=lambda c: -c["typical_views"]):
        if c["id"] not in eligible or c["price"] > CAP_SHARE * budget or spent + c["price"] > budget:
            continue
        chosen.append((c["id"], 1, c["price"]))
        spent += c["price"]
        if len(chosen) == MAX_CREATORS:
            break
    return chosen


def _realised(catalog: dict, lines: list) -> dict:
    """Average later views of each chosen creator, per rupee. Lines with no later
    post in the data are left out of both sides and counted."""
    seen = [(cid, posts, spend) for cid, posts, spend in lines if cid in catalog["later"]]
    got = sum(catalog["later"][cid] * (1 + SECOND_POST_WEIGHT * (posts - 1)) for cid, posts, _ in seen)
    spend = sum(s for _, _, s in seen)
    return {"creators": len(lines), "with_later_posts": len(seen), "spend_counted": int(spend),
            "views": int(got), "views_per_1000_rupees": float(1000 * got / spend) if spend else None}


def _random_plans(catalog: dict, budget: int, eligible: set, seed: int = 7) -> dict:
    """Creators drawn at random under the same caps: the bar any method should clear."""
    rng = np.random.default_rng(seed)
    pool = [c for c in catalog["creators"] if c["id"] in eligible and c["price"] <= CAP_SHARE * budget]
    results = []
    for _ in range(RANDOM_DRAWS):
        chosen, spent = [], 0
        for i in rng.permutation(len(pool)):
            c = pool[i]
            if spent + c["price"] <= budget:
                chosen.append((c["id"], 1, c["price"]))
                spent += c["price"]
            if len(chosen) == MAX_CREATORS:
                break
        value = _realised(catalog, chosen)["views_per_1000_rupees"]
        if value is not None:
            results.append(value)
    if not results:
        return {"views_per_1000_rupees": None, "beaten_by_pct": []}
    return {"views_per_1000_rupees": float(np.median(results)), "all": results}


def plan_check(posts: pd.DataFrame, model, as_of: pd.Timestamp) -> list:
    results = []
    for name, rate, exponent, spread in PRICINGS:
        catalog = build_catalog(posts, model, as_of, rate, exponent, spread)
        eligible = {c["id"] for c in catalog["creators"]
                    if not {"News & Politics", "Nonprofits & Activism"} & set(c["predictions"])}
        for budget in BUDGETS:
            brief = {"budget": budget, "goal": "general", "categories": [], "mode": "balanced"}
            lines = make_plan(catalog, brief)["lines"]
            ours = _realised(catalog, [(l["id"], l["posts"], l["spend"]) for l in lines])
            random = _random_plans(catalog, budget, eligible)
            draws = random.pop("all", [])
            random.pop("beaten_by_pct", None)
            mine = ours["views_per_1000_rupees"]
            random["our_plan_beats_pct"] = (None if mine is None or not draws
                                            else float(np.mean(np.array(draws) < mine) * 100))
            results.append({"budget": budget, "pricing": name, "our_plan": ours,
                            "most_followed_proxy": _realised(catalog, _popular_plan(catalog, budget, eligible)),
                            "random": random})
    return results


def run(posts: pd.DataFrame, table: pd.DataFrame, seed: int = 7):
    train, calibration, test, t1, t2 = time_split(table)
    model = RangeModel(seed).fit(train, calibration)
    report = {
        "split": {"train_rows": len(train), "calibration_rows": len(calibration), "test_rows": len(test),
                  "train_before": t1.date().isoformat(), "test_from": t2.date().isoformat()},
        "prediction": prediction_checks(test, model),
        "plan": plan_check(posts, model, t2),
    }
    return report, model, t2


def to_markdown(report: dict, source: str) -> str:
    s, p = report["split"], report["prediction"]
    rows = [("Trained model", p["model"]), ("Creator's recent average", p["baseline_recent_average"]),
            ("Creator's recent median (extra)", p["extra_baseline_recent_median"])]
    lines = [
        "# Test results", "", f"Data: {source}", "",
        f"Trained on {s['train_rows']:,} posts published before {s['train_before']}, calibrated on "
        f"{s['calibration_rows']:,}, tested on {s['test_rows']:,} published from {s['test_from']} "
        f"({p['test_creators']:,} creators).", "",
        "## Error on later posts (lower is better)", "",
        "| Predictor | MAE (log10 views) | Median % error | Within 2x |", "|---|---|---|---|",
        *[f"| {n} | {m['mae_log10']:.3f} | {m['median_abs_pct_error']:.1f}% | {m['within_2x']:.1f}% |" for n, m in rows],
        "", "Model's error reduction, 95% interval (above zero means the model is better):",
        f"against the recent average {p['gain_over_recent_average_95pct'][0]:+.3f} to {p['gain_over_recent_average_95pct'][1]:+.3f}; "
        f"against the recent median {p['gain_over_recent_median_95pct'][0]:+.3f} to {p['gain_over_recent_median_95pct'][1]:+.3f}.",
        "", "Language-model baseline: run `python scripts/llm_baseline.py` with a key. Not included here.",
        "", "## Does the 80% range hold 80%?", "",
        f"{p['range']['coverage_pct']:.1f}% of later results fell inside it ({p['range']['below_pct']:.1f}% below, "
        f"{p['range']['above_pct']:.1f}% above). The typical high estimate is {p['range']['median_high_over_low']:.1f} times the low one.",
        "", "## Where it does worse", "", "| Slice | Posts | Coverage | Model MAE | Recent-average MAE |", "|---|---|---|---|---|",
        *[f"| {k} | {v['posts']} | {v['coverage_pct']:.0f}% | {v['model_mae_log10']:.3f} | {v['recent_average_mae_log10']:.3f} |"
          for k, v in {**p["by_history"], **p["by_category"]}.items()],
        "", "## Plan test (later views per ₹1,000, simulated prices)", "",
        "| Prices | Budget | Our plan | Biggest creators | Random (median) | Our plan beats this share of random plans | Our creators seen later | Theirs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    show = lambda x, unit="": "n/a" if x is None else f"{x:,.0f}{unit}"
    for r in report["plan"]:
        a, b, c = r["our_plan"], r["most_followed_proxy"], r["random"]
        lines.append(f"| {r['pricing']} | ₹{r['budget']:,} | {show(a['views_per_1000_rupees'])} | "
                     f"{show(b['views_per_1000_rupees'])} | {show(c['views_per_1000_rupees'])} | {show(c['our_plan_beats_pct'], '%')} | "
                     f"{a['with_later_posts']}/{a['creators']} | {b['with_later_posts']}/{b['creators']} |")
    lines += ["", "\"Biggest creators\" means highest recent typical views, used because the data has no follower counts.",
              "A plan's result is the average of the chosen creators' later posts. Creators with no later post in the data are left out.", ""]
    return "\n".join(lines)
