"""Second baseline: ask a language model to guess views from the same information.

Needs LLM_BASE_URL, LLM_API_KEY and LLM_MODEL. Uses a fixed random sample of the
test posts and compares the model, the recent average and the language model on
exactly those posts.

    python scripts/llm_baseline.py --data data/INvideos.csv --sample 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spendit import data, evaluate, features, llm  # noqa: E402

WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def prompt(row, history_views) -> str:
    return json.dumps({
        "creator_recent_views_oldest_first": history_views,
        "days_since_last_post": round(row.days_since_last, 1),
        "category": row.category, "hour_ist": int(row.hour_ist), "weekday": WEEKDAYS[int(row.weekday)],
        "title_length": int(row.title_len), "tag_count": int(row.tag_count),
        "category_median_views_recently": (None if np.isnan(row.center_vs_category)
                                           else int(10 ** (row.hist_center - row.center_vs_category))),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--sample", type=int, default=200)
    args = parser.parse_args()
    if not llm.available():
        raise SystemExit("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL first.")

    posts, _ = data.load(args.data)
    table = features.build(posts)
    train, calibration, test, _, _ = evaluate.time_split(table)
    model = evaluate.RangeModel().fit(train, calibration)
    sample = test.sample(min(args.sample, len(test)), random_state=7)
    by_creator = {c: g for c, g in posts.groupby("creator")}

    guesses, kept = [], []
    for row in sample.itertuples():
        hist = by_creator[row.creator]
        hist = hist[(hist["known_at"] <= row.published_at) & (hist["published_at"] < row.published_at)]
        try:
            reply = llm.chat("Guess the views this YouTube post will get. Reply with one integer only.",
                             prompt(row, [int(v) for v in hist["views"].tail(features.HISTORY_WINDOW)]))
            value = float(llm.NUMBER.search(reply).group().replace(",", ""))
            if value <= 0:
                continue
        except Exception as error:
            print("skipped one post:", type(error).__name__)
            continue
        guesses.append(np.log10(value) - row.hist_center)
        kept.append(row.Index)

    if not kept:
        raise SystemExit("The language model returned no usable guesses.")
    chosen = test.loc[kept]
    y = chosen["y"].to_numpy(float)
    result = {
        "posts": len(kept), "skipped": len(sample) - len(kept), "llm_model": __import__("os").environ["LLM_MODEL"],
        "trained_model": evaluate._errors(y, model.predict(chosen)[1]),
        "recent_average": evaluate._errors(y, (chosen["baseline_recent_mean"] - chosen["hist_center"]).to_numpy()),
        "language_model": evaluate._errors(y, np.array(guesses)),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "llm_baseline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
