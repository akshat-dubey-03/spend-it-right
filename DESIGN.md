# System design

```
posts (CSV) -> data.py -> features.py -> model.py  (low / middle / high)
                 |             |             |
                 |       Trend Scout   Influencer Intel      Campaign Auditor
                 |             \________________|________________/
                 |                          catalog.json
manager's words -> copilot.py --------------> planner.py (integer programme) -> one plan -> web app
                      | optional language model: understanding and wording only
```

## Parts

| Part | File | What it does |
|---|---|---|
| Data | `data.py` | One row per video, creator names replaced by IDs, records when each view count was first known |
| Features | `features.py` | Uses only posts whose views were known before the new post went live |
| Influencer Intel | `model.py`, `agents.py` | Quantile gradient boosting for views relative to the creator's recent median, with a conformal correction for an 80% range |
| Trend Scout | `agents.py` | Weekly change in each category's share of posts over 8 weeks |
| Campaign Auditor | `agents.py` | View spikes, unusual likes per view, comments off, sensitive title words |
| Planner | `planner.py` | Chooses posts to maximise expected views under budget and caps |
| Conversation | `copilot.py` | Reads goals and follow-ups, explains, compares plans |
| Server and app | `server.py`, `web/` | No framework; the browser holds the conversation state |

## How the agents shape the plan

- **Influencer Intel** supplies the expected views. Change its predictions and the plan changes (tested).
- **Trend Scout** raises or lowers a creator's weight by up to 10%.
- **Campaign Auditor** limits a flagged creator to one post, at most 8% of the budget, and all flagged
  creators together to 16%.

**When they disagree**, the audit cap wins over a high prediction or a rising topic. The plan shows the
flag beside the creator, and a flagged creator left out appears under "Given up".

## Choices and why

- **Predict against the creator's own usual.** Raw views mostly reflect size; the useful question is
  whether the next post beats that creator's norm.
- **Integer programme, not a ranking.** It respects caps exactly and can answer "why not X?" by forcing X
  in and re-solving.
- **Precomputed catalog.** The app starts fast and needs no model at run time.
- **Numbers never come from the language model.** Budgets are parsed from the manager's text; a reworded
  reply containing a new number is discarded.

## Time safety

Rows are split by publish date: oldest for training, then calibration, newest for testing. A row can train
or calibrate only if its view count was known before the next period began. The plan test builds its catalog
from posts visible before the test period.
