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
| Top 2% by risk score | 72 | 97% | 40% |
| **Top 5% by risk score** | **179** | **74%** | **77%** |
| Top 10% by risk score | 358 | 44% | 92% |
| SQL rules (any rule fires) | 720 | 23% | 94% |

The base rate is 4.8%, so a 5% review budget produces a queue that is roughly **15× richer in fraud** than random review.

| Model (unseen posters) | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (TF-IDF + metadata) | 0.979 | 0.837 |
| LightGBM (TF-IDF + metadata), selected by CV | 0.975 | 0.842 |

5-fold cross-validation on the training set (also grouped by poster) gave PR-AUC **0.66 ± 0.12**, so treat
0.66–0.84 as the realistic range: fraud is concentrated in a few large scam operations and results vary with which ones land in a fold.

## Key findings

1. **Missing information is the strongest signal.** In the training set, postings with no company profile are fraudulent
   17.6% of the time vs 2.0% when a profile exists; postings without a company logo, 15.3% vs 2.0%.
2. **A random train/test split overstates performance.** 400 of the 866 fraud cases share the opening of their description (first 300 characters, ignoring case and punctuation) with another posting,
   and fraud comes from a small number of repeat posters. With the *same* logistic regression, a random split gives PR-AUC **0.957**;
   holding out unseen posters gives **0.837**. All headline numbers above use the grouped split.
3. **Rules catch most fraud but cost 4× the review effort.** The six SQL rules flag 20% of postings to catch 94% of fraud (23% precision).
   At that same volume the model is no better (96% recall), but when the budget is tight the model wins: 5% of postings catches 77% of fraud.
4. **The fraud the model misses looks legitimate.** Among fraud outside the top-5% queue, 63% have a company logo and 58% a company profile,
   vs 22% and 21% among fraud that was caught. Catching these needs signals the dataset doesn't have (poster account age, domain verification, payment details).

## Why was a posting flagged? Reason codes

Every posting in the top-5% queue gets its three strongest reasons, from TreeSHAP values on the LightGBM model, written
in plain words, plus the SQL rules that fired. From [`results/reason_codes.json`](results/reason_codes.json)
(`python experiments/reasons.py`):

- **The reasons are faithful to the model.** Replacing a posting's top-3 reason features with the training average drops
  its fraud score by 0.21 on average (median 0.13); replacing 3 random features it has drops it by 0.004. The top-3 drop is
  bigger for 97% of the 179 queued postings.
- **Most common reasons:** no company logo (137 of 179), no company profile (85), industry "Oil & Energy" (44).
- **The model has learned a scam campaign, not just scam traits.** "Oil & Energy", "offshore" and the company name
  "aker" are among the top reasons because one fake oil-industry campaign slipped through the poster split: in training its
  ads carry a company profile, in test the same ads have no profile, so the poster key (profile, else description) puts
  them in different groups. Leaving its 21 test postings out drops test PR-AUC from 0.842 to 0.805 (0.775 without the
  whole Oil & Energy industry, where 48 of 52 test postings are fraud). Reason codes are how a reviewer catches a shortcut like this; a stricter poster key is the fix.
- 13 of the 179 queued postings fire none of the six rules; those are where the model adds coverage the rules don't have.

Example (top of the test queue): *"Weekend Staff Needed, Part Time Cash Jobs."*: no company logo; text mentions "earn";
text mentions "jobs".

## Recommendation

- Route the **top ~5% of new postings by model score** to manual review; that catches roughly three-quarters of fraud at a queue precision near 75%.
- Keep the **SQL rules as an explainable second layer** (e.g. auto-hold postings with no logo *and* no company profile), since they're easy to audit and explain to stakeholders.
- Add **account-level signals** to close the gap on professional-looking scams, which is where most misses come from.

## Calibration and a cost-based review cutoff

A review budget is a business choice, so instead of fixing it at 5% this asks: if a review costs 1 unit and a missed scam
costs 10, 25, 50 or 100, which postings should be reviewed? Calibrators and cutoffs are fitted on the training set's
grouped out-of-fold scores; the test set is only used to check them. Numbers come from
[`results/calibration.json`](results/calibration.json), written by `python experiments/calibrate.py`.

| Test scores | Brier | ECE | Mean predicted (base rate 4.8%) | PR-AUC |
|---|---|---|---|---|
| LightGBM, raw | 0.0208 | 0.0198 | 2.9% | 0.842 |
| Platt scaling | 0.0182 | 0.0192 | 5.1% | 0.842 |
| Isotonic (picked on training Brier) | 0.0185 | 0.0254 | 5.5% | 0.821 |

Test cost per 1,000 postings, with each policy's cutoff learned on training CV (lower is better):

| Missed scam costs | Model cutoff | SQL rules | Rules + model | Top 5% | Training CV picks |
|---|---|---|---|---|---|
| 10 reviews | **153** | 229 | 220 | 162 | model cutoff |
| 25 reviews | 409 | 271 | **240** | 330 | rules + model |
| 50 reviews | 569 | **341** | 603 | 609 | rules + model |
| 100 reviews | 717 | **481** | 708 | 1,169 | rules + model |

![Calibration and review-policy cost](images/calibration.png)

- **When a miss is cheap, the model's cutoff wins.** At 10 reviews per miss it costs 76 units per 1,000 postings less than
  the rules (poster-level 95% CI 12 to 148 cheaper).
- **When a miss is expensive, the rules held up better on this test set.** None of the differences at 25, 50 or 100 is
  significant (every paired CI crosses zero), but the cutoffs learned in training review 55–69% of test postings at 50
  and 100, against 20% for the rules.
- **Why the cutoff over-reviews:** the training folds are harder than the test set (CV PR-AUC 0.66 vs 0.84 on test), so
  a cutoff tuned to catch fraud in CV is too low for the test set, and the calibrated scores over-predict fraud in the
  1–5% band (left panel). Recalibrating on recent traffic, or reviewing by queue size rather than by probability, is the fix
  a team would need before trusting a probability threshold.

## Method

| Step | What | Where |
|---|---|---|
| 1 | Split by **poster** (company profile text, or description when the profile is missing) with `StratifiedGroupKFold`; 20% of posters held out | notebook §1 |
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
  data.py                  load the CSV, verify its checksum, derive country and poster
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
