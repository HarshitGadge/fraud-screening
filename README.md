# Screening Fraudulent Job Postings: Rules vs. Machine Learning Under a Review Budget

[![CI](https://github.com/HarshitGadge/fraud-screening/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitGadge/fraud-screening/actions/workflows/ci.yml)

A trust & safety team can only manually review a small share of new job postings. This project answers:
**which postings should reviewers look at first, and how much fraud does each approach catch for the same review effort?**

It compares a transparent **SQL rule set** (DuckDB) against **text + metadata models** (logistic regression, LightGBM),
evaluated on **companies the model has never seen**, and turns the result into an operating recommendation.

![Precision vs recall on held-out posters](images/pr_curve_test.png)

## Headline results (held-out test set: 3,576 postings from unseen posters, 173 fraudulent)

Every number in this section comes from [`results/metrics.json`](results/metrics.json), written by `fraud-screening train` (see [Run it](#run-it)).

| Review budget | Postings reviewed | Share of queue that is fraud | Share of all fraud caught |
|---|---|---|---|
| Top 2% by risk score | 72 | 85% | 35% |
| **Top 5% by risk score** | **179** | **61%** | **63%** |
| Top 10% by risk score | 358 | 37% | 76% |
| SQL rules (any rule fires) | 727 | 19% | 79% |

The base rate is 4.8%, so a 5% review budget produces a queue that is roughly **13× richer in fraud** than random review.

| Model (unseen posters) | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (TF-IDF + metadata) | 0.917 | 0.637 |
| LightGBM (TF-IDF + metadata), selected by CV | 0.887 | 0.639 |

5-fold cross-validation on the training set (also grouped by poster) gave PR-AUC **0.65 ± 0.10**, in line with the test set.

**These numbers are lower than an earlier version of this project (test PR-AUC 0.842), on purpose.** The poster key used
to be the company profile, else the description, and one fake oil-industry campaign slipped across it: its ads with a
profile sat in training and the same ads without a profile sat in test (the reason codes below are how it was caught).
Postings that share a description are now grouped with each other too. Refitting LightGBM on five different grouped
splits ([`results/split_seeds.json`](results/split_seeds.json), `python experiments/split_seeds.py`) shows what changed:

| Poster key | Test PR-AUC over 5 splits | Range |
|---|---|---|
| Profile, else description (old) | 0.78 mean | 0.63 to 0.84 |
| Linked by profile or description (now) | 0.64 mean | 0.63 to 0.68 |

The old 0.842 came from the luckiest of those five splits; the linked key gives lower numbers that barely depend on
which posters land in the test set.

## Key findings

1. **Missing information is the strongest signal.** In the training set, postings with no company profile are fraudulent
   17.5% of the time vs 1.9% when a profile exists; postings without a company logo, 15.0% vs 2.1%.
2. **A random train/test split overstates performance.** 400 of the 866 fraud cases share the opening of their description (first 300 characters, ignoring case and punctuation) with another posting,
   and fraud comes from a small number of repeat posters. With the *same* logistic regression, a random split gives PR-AUC **0.957**;
   holding out unseen posters gives **0.637**. All headline numbers above use the grouped split.
3. **Rules catch most fraud but cost 4× the review effort.** The six SQL rules flag 20% of postings to catch 79% of fraud (19% precision).
   At that same volume the model is no better (77% recall), but when the budget is tight the model wins: 5% of postings catches 63% of fraud.
4. **The fraud the model misses looks legitimate.** Among the 64 fraud postings outside the top-5% queue, 72% have a company logo and 72% a company profile,
   vs 5.5% and 6.4% among fraud that was caught. Catching these needs signals the dataset doesn't have (poster account age, domain verification, payment details).

## Why was a posting flagged? Reason codes

Every posting in the top-5% queue gets its three strongest reasons, from TreeSHAP values on the LightGBM model, written
in plain words, plus the SQL rules that fired. From [`results/reason_codes.json`](results/reason_codes.json)
(`python experiments/reasons.py`):

- **The reasons are faithful to the model.** Replacing a posting's top-3 reason features with the training average drops
  its fraud score by 0.24 on average (median 0.17); replacing 3 random features it has drops it by 0.003. The top-3 drop is
  bigger for all 179 queued postings.
- **Most common reasons:** no company logo (160 of 179), no company profile (159), the text mentions "earn" (33).
- **They exposed a leak in the split.** With the earlier poster key, "Oil & Energy", "offshore" and the company name
  "aker" were among the top reasons, because one fake oil-industry campaign had its ads with a company profile in training
  and the same ads without one in test. Leaving its 21 test postings out dropped test PR-AUC from 0.842 to 0.805. With
  postings linked by description the whole campaign now sits in training: no test posting mentions it, and leaving the
  Oil & Energy industry out of the test set barely moves PR-AUC (0.639 to 0.635).
- 7 of the 179 queued postings fire none of the six rules; those are where the model adds coverage the rules don't have.

Example (top of the test queue): *"Tele RN"*: text mentions "using link"; no company logo; text mentions "link".

## Recommendation

- Route the **top ~5% of new postings by model score** to manual review; that catches roughly 60% of fraud at a queue precision near 60%.
- Keep the **SQL rules as an explainable second layer** (e.g. auto-hold postings with no logo *and* no company profile), since they're easy to audit and explain to stakeholders.
- Add **account-level signals** to close the gap on professional-looking scams, which is where most misses come from.

## Calibration and a cost-based review cutoff

A review budget is a business choice, so instead of fixing it at 5% this asks: if a review costs 1 unit and a missed scam
costs 10, 25, 50 or 100, which postings should be reviewed? Calibrators and cutoffs are fitted on the training set's
grouped out-of-fold scores; the test set is only used to check them. Numbers come from
[`results/calibration.json`](results/calibration.json), written by `python experiments/calibrate.py`.

| Test scores | Brier | ECE | Mean predicted (base rate 4.8%) | PR-AUC |
|---|---|---|---|---|
| LightGBM, raw | 0.0267 | 0.0190 | 2.9% | 0.639 |
| Platt scaling | 0.0258 | 0.0251 | 6.5% | 0.639 |
| Isotonic (picked on training Brier) | 0.0260 | 0.0217 | 6.5% | 0.600 |

Test cost per 1,000 postings, with each policy's cutoff learned on training CV (lower is better):

| Missed scam costs | Model cutoff | SQL rules | Rules + model | Top 5% | Training CV picks |
|---|---|---|---|---|---|
| 10 reviews | **208** | 307 | 300 | 229 | model cutoff |
| 25 reviews | 494 | 462 | **436** | 497 | model cutoff |
| 50 reviews | **638** | 721 | 865 | 945 | rules + model |
| 100 reviews | 753 | 1,238 | **676** | 1,840 | rules + model |

![Calibration and review-policy cost](images/calibration.png)

- **When a miss is cheap, the model's cutoff wins.** At 10 reviews per miss it costs 98 units per 1,000 postings less than
  the rules (poster-level 95% CI 33 to 176 cheaper). It's the only difference whose interval excludes zero.
- **The learned cutoffs transfer to new posters.** The model cutoff's cost on training CV is close to its test cost at
  every miss cost (238 vs 208, 430 vs 494, 612 vs 638, 742 vs 753), so a threshold set on past data holds up.
- **Expensive misses mean big queues.** At 50 and 100 reviews per miss the cheapest policies review 45% to 75% of
  postings, against 20% for the rules: with a PR-AUC around 0.64, the last scams can only be caught by reviewing a lot
  of legitimate postings. Every paired interval at 25, 50 and 100 crosses zero, so the test set can't separate the policies there.

## Method

| Step | What | Where |
|---|---|---|
| 1 | Split by **poster** (postings linked when they share a company profile or a description) with `StratifiedGroupKFold`; 20% of posters held out | notebook §1 |
| 2 | Profile fraud rates by segment and missing fields (training set only) | §2 |
| 3 | Six transparent screening rules in SQL; precision, recall and alert volume per rule | `src/fraud_screening/sql/rules.sql`, §3 |
| 4 | TF-IDF (word 1–2-grams) on title/profile/description/requirements/benefits + one-hot metadata + missing-field flags; logistic regression vs LightGBM, 5-fold grouped CV, selected on PR-AUC | §4 |
| 5 | Single evaluation on held-out posters; comparison with a random split to quantify leakage | §5 |
| 6 | Precision/recall at fixed review budgets; rules vs model at equal volume | §6 |
| 7–8 | Top model features; profile of missed fraud | §7–8 |

PR-AUC (average precision) is the primary metric because with 4.8% fraud, ROC-AUC mostly rewards ranking the large pool of legitimate postings.

## Project history

This started as a team course project (UMD DATA602). The original notebook is kept in
[`archive/team_course_notebook.ipynb`](archive/team_course_notebook.ipynb). It compared bag-of-words logistic regression (5-fold CV ROC-AUC 0.85, computed on hard 0/1 predictions rather than probabilities),
GloVe + a small neural network, and DistilBERT embeddings with logistic regression/XGBoost (XGBoost: ROC-AUC 0.97 on a random 80/20 split),
plus SMOTE resampling and a graph neural network over similar postings.

This version rebuilds the analysis to be reproducible and decision-oriented:
- the split is grouped by poster, because the random split used originally lets copies of the same scam appear in train and test;
- the graph neural network was dropped, because it was trained and scored on the same postings and the graph construction step wasn't in the notebook;
- a rule baseline and review-budget analysis were added, since that's how a screening team actually decides.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# download data/fake_job_postings.csv (see data/README.md)
fraud-screening train            # about 5 minutes on 4 CPU cores; writes results/metrics.json
pytest                           # unit tests on synthetic postings, no download needed
```

`fraud-screening train` checks the CSV's SHA-256 against the published dataset before running, so a different file can't silently change the results
(`--no-verify` runs it on other data). `--save-model` also writes the fitted featurizer and selected model to `results/model.joblib`.

The notebook calls the same package, so its tables match `results/metrics.json`:

```bash
pip install -e ".[notebook]"
jupyter nbconvert --to notebook --execute analysis.ipynb
```

`analysis.py` is the same notebook in plain-text (jupytext percent) format, for readable diffs.

CI runs ruff and the test suite on Python 3.10 to 3.13 for every pull request.

## Repository layout

```
src/fraud_screening/       the pipeline as a package
  data.py                  load the CSV, verify its checksum, derive country and poster groups
  split.py                 train/test split and CV folds grouped by poster
  rules.py, sql/rules.sql  screening rules run in DuckDB, with per-rule precision/recall
  reasons.py               TreeSHAP reason codes in plain words for flagged postings
  features.py              TF-IDF text + one-hot metadata + missing-field flags
  models.py                logistic regression and LightGBM
  evaluate.py              PR-AUC, ROC-AUC, precision/recall at a review budget
  bootstrap.py             poster-level bootstrap CIs for paired comparisons
  calibration.py           Platt/isotonic calibration, Brier, ECE, cost-based cutoffs
  pipeline.py, cli.py      the end-to-end run behind `fraud-screening train`
experiments/calibrate.py   calibration and review-policy cost study
experiments/split_seeds.py test PR-AUC over five grouped splits, old vs linked poster key
tests/                     unit and end-to-end tests on synthetic postings
experiments/reasons.py     reason codes, faithfulness check, campaign check
results/metrics.json       output of the last full run; source of the README numbers
analysis.ipynb             analysis notebook (executed, with outputs)
analysis.py                same notebook as a script (jupytext)
images/                    charts used in this README
data/README.md             where to get the dataset
archive/                   original team course notebook
```

Tools: Python, pandas, scikit-learn, LightGBM, DuckDB (SQL), pytest, GitHub Actions, matplotlib/seaborn, Jupyter.
