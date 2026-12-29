# Spend It Right

A creator campaign co-pilot by **Team Incept** for EnCode 2027 (IIT Guwahati, with Live2.ai).
A manager types a goal and a budget, gets a spending plan, questions it, changes it and approves it.

- System design: [DESIGN.md](DESIGN.md)
- Test results: [reports/RESULTS.md](reports/RESULTS.md) and the report, [docs/REPORT.pdf](docs/REPORT.pdf)
- Demo script: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)

## Run the app

Needs Python 3.12 or newer (tested on 3.13). A trained catalog is included, so no data download is needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spendit.server         # then open http://127.0.0.1:8000
```

On a hosting service, use the same start command with `HOST=0.0.0.0` and the service's `PORT`.

Try: *"We are launching a sunscreen for college students and we have ₹10 lakh"*, then
*"Why not C1248?"*, *"Cut the budget to ₹6,00,000"*, *"avoid comedy"*, *"play it safer"*, *"approve"*.

## Reproduce the results

1. Get the data: *Trending YouTube Video Statistics*, India file, marked CC0 (public domain).
   - Original: <https://www.kaggle.com/datasets/datasnaek/youtube-new> (`INvideos.csv`)
   - Copy used for the numbers here: `INvideos.csv.zip` from
     <https://github.com/YuehHanChen/Trending-YouTube-Video-Analysis>, commit `cd3e852`,
     SHA-256 `48558507f705820e15c5387bcfa426ffee5688581592ce4f0824be12eeeebf43`
2. Put the file in `data/` and run:

```bash
python scripts/train.py --data data/INvideos.csv.zip \
  --source "Trending YouTube Video Statistics, India, 2017-18 (Kaggle datasnaek/youtube-new, marked CC0; copy from github.com/YuehHanChen/Trending-YouTube-Video-Analysis)"
python -m unittest discover tests
```

`train.py` rewrites `artifacts/catalog.json` and `reports/`. Tests use invented data and need no download.

## Optional language model

Without a key the app understands goals and follow-ups with word rules. To use a language model for understanding and
wording, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` for any OpenAI-compatible endpoint.
The model supplies no figures. To run the second baseline:

```bash
python scripts/llm_baseline.py --data data/INvideos.csv.zip --sample 200
```

This has **not been run yet**, and the adapter has only been tested against a stand-in server.

## What is real and what is assumed

| Real | Assumed or simulated |
|---|---|
| Video titles, categories, publish times, views, likes | Creator prices (₹200 per 1,000 typical views, varied by up to 30%) |
| Train and test results | Campaign goals and budgets |
| | A second post is worth 0.7 of the first |
| | Caps: 25% of budget per creator, 8% for a flagged one, 12 creators at most |

## Limits

- The data holds only videos that reached YouTube's trending list, so "usual" means a creator's usual
  *trending* video. Results may not carry over to ordinary posts.
- India, 2017-18, YouTube only. The app plans as of a past date.
- Views are those on the first day a video trended, not lifetime views.
- There are no follower counts. "Biggest creators" means highest typical views.
- Channels include TV networks and music labels, not only individual creators.
- The model's gain over simple baselines is small, and its 80% range is wide.
- The plan test rests on a handful of creators per plan, so it is suggestive only.
- Brand fit uses category and an English keyword screen; titles in other scripts are not screened.
- Creator names are replaced by IDs. That hides them on screen; it is not strong anonymisation.

A flag means "check this", not that anyone did anything wrong. Raw data is not stored in this repository.
