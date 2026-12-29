# Test results

Data: Trending YouTube Video Statistics, India, 2017-18 (Kaggle datasnaek/youtube-new, marked CC0; copy from github.com/YuehHanChen/Trending-YouTube-Video-Analysis)

Trained on 7,460 posts published before 2018-03-16, calibrated on 1,834, tested on 3,182 published from 2018-04-20 (438 creators).

## Error on later posts (lower is better)

| Predictor | MAE (log10 views) | Median % error | Within 2x |
|---|---|---|---|
| Trained model | 0.212 | 34.0% | 76.4% |
| Creator's recent average | 0.223 | 36.2% | 74.7% |
| Creator's recent median (extra) | 0.217 | 33.6% | 74.9% |

Model's error reduction, 95% interval (above zero means the model is better):
against the recent average +0.006 to +0.016; against the recent median +0.002 to +0.008.

Language-model baseline: run `python scripts/llm_baseline.py` with a key. Not included here.

## Does the 80% range hold 80%?

82.1% of later results fell inside it (10.8% below, 7.1% above). The typical high estimate is 5.0 times the low one.

## Where it does worse

| Slice | Posts | Coverage | Model MAE | Recent-average MAE |
|---|---|---|---|---|
| 3-4 earlier posts | 219 | 84% | 0.268 | 0.280 |
| 5 or more | 2963 | 82% | 0.208 | 0.219 |
| Entertainment | 1617 | 83% | 0.196 | 0.203 |
| News & Politics | 384 | 84% | 0.229 | 0.258 |
| Music | 277 | 75% | 0.361 | 0.376 |
| Comedy | 247 | 82% | 0.195 | 0.202 |
| Education | 161 | 78% | 0.150 | 0.172 |
| People & Blogs | 156 | 82% | 0.191 | 0.197 |
| Howto & Style | 96 | 83% | 0.208 | 0.230 |
| Film & Animation | 72 | 75% | 0.302 | 0.298 |
| Science & Technology | 67 | 82% | 0.178 | 0.176 |
| Sports | 44 | 89% | 0.176 | 0.197 |

## Plan test (later views per ₹1,000, simulated prices)

| Prices | Budget | Our plan | Biggest creators | Random (median) | Our plan beats this share of random plans | Our creators seen later | Theirs |
|---|---|---|---|---|---|---|---|
| same rate for all | ₹300,000 | 10,370 | 12,082 | 6,478 | 90% | 6/12 | 2/5 |
| same rate for all | ₹600,000 | 8,451 | 4,049 | 6,383 | 80% | 9/12 | 4/5 |
| same rate for all | ₹1,000,000 | 10,678 | 6,336 | 6,341 | 91% | 8/12 | 3/5 |
| same rate for all | ₹2,000,000 | 10,015 | 5,738 | 6,204 | 89% | 8/12 | 4/6 |
| bigger creators cheaper | ₹300,000 | 8,395 | 7,786 | 6,170 | 81% | 7/12 | 2/4 |
| bigger creators cheaper | ₹600,000 | 11,474 | 7,908 | 6,607 | 89% | 9/12 | 4/5 |
| bigger creators cheaper | ₹1,000,000 | 11,167 | 3,963 | 6,634 | 89% | 9/12 | 3/5 |
| bigger creators cheaper | ₹2,000,000 | 16,169 | 16,341 | 7,037 | 93% | 9/12 | 4/6 |
| rates vary by 30% | ₹300,000 | 6,512 | 10,366 | 7,070 | 40% | 7/12 | 2/5 |
| rates vary by 30% | ₹600,000 | 6,543 | 7,923 | 6,509 | 51% | 9/12 | 5/6 |
| rates vary by 30% | ₹1,000,000 | 10,600 | 5,939 | 6,718 | 87% | 6/12 | 3/5 |
| rates vary by 30% | ₹2,000,000 | 16,614 | 13,029 | 6,311 | 93% | 8/12 | 5/6 |

"Biggest creators" means highest recent typical views, used because the data has no follower counts.
A plan's result is the average of the chosen creators' later posts. Creators with no later post in the data are left out.
