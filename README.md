# Screening Fraudulent Job Postings: Rules vs. Machine Learning Under a Review Budget

[![CI](https://github.com/HarshitGadge/fraud-screening/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitGadge/fraud-screening/actions/workflows/ci.yml)
[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraud-screening-6k9zsgntf5vu2bjgmvt8uj.streamlit.app/)

**[Try the live demo](https://fraud-screening-6k9zsgntf5vu2bjgmvt8uj.streamlit.app/):** paste a job posting and see its fraud probability, whether it would go to a
human reviewer, and the features that pushed it up.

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

## Do sentence embeddings or a fine-tuned transformer beat TF-IDF?

No. Frozen sentence embeddings (MiniLM-L6, bge-small), TF-IDF plus embeddings, a fine-tuned MiniLM-L6 and a rank
ensemble were each scored once on the same held-out posters, with a 95% interval from resampling whole posters and a
paired interval for the difference from TF-IDF + LightGBM. The run is the `Text model experiment` workflow on GitHub
Actions, which also logs every model to MLflow; numbers come from [`results/model_comparison.json`](results/model_comparison.json).

| Model | Test PR-AUC (95% CI) | Difference from TF-IDF + LightGBM (95% CI) |
|---|---|---|
| TF-IDF + metadata, LightGBM (baseline) | 0.655 (0.488 to 0.841) | |
| TF-IDF + metadata, logistic regression | 0.637 (0.461 to 0.822) | -0.018 (-0.090 to +0.035) |
| MiniLM embeddings + metadata, LightGBM | 0.619 (0.441 to 0.816) | -0.036 (-0.109 to +0.023) |
| bge-small embeddings + metadata, LightGBM | 0.612 (0.444 to 0.801) | -0.043 (-0.099 to +0.002) |
| TF-IDF + bge-small, logistic regression | 0.578 (0.398 to 0.782) | **-0.077 (-0.173 to -0.007)** |
| Rank ensemble (LightGBM + fine-tuned) | 0.567 (0.392 to 0.773) | **-0.089 (-0.167 to -0.006)** |
| TF-IDF + MiniLM, logistic regression | 0.554 (0.350 to 0.802) | -0.102 (-0.265 to +0.038) |
| bge-small embeddings + metadata, logistic regression | 0.465 (0.301 to 0.693) | **-0.190 (-0.342 to -0.064)** |
| MiniLM embeddings + metadata, logistic regression | 0.456 (0.266 to 0.775) | -0.199 (-0.387 to +0.019) |
| Fine-tuned MiniLM-L6 | 0.445 (0.307 to 0.636) | **-0.210 (-0.316 to -0.090)** |

Bold differences have intervals that exclude zero.

![Test PR-AUC by text representation](images/model_comparison.png)

- **Nothing beats TF-IDF, and four are clearly worse.** The strongest signals are specific words and phrases ("using
  link", "earn", "data entry") plus missing fields, which TF-IDF keeps and a sentence embedding averages away.
- **Fine-tuning didn't help.** MiniLM-L6 (22M parameters, 3 epochs, 86 minutes on a 2-core CPU runner) did best on its
  validation posters after one epoch (validation PR-AUC 0.30, then 0.27 and 0.27) and scores 0.445 on test. It also takes
  about 30 ms per posting on CPU, against well under 0.1 ms for LightGBM on prepared features.
- The baseline scores 0.655 here and 0.639 in `results/metrics.json` with the same code and library versions; running it
  locally with 2 threads instead of 4 gives 0.639 both times, so the gap comes from the machine, and I haven't pinned it
  down further. Every row in this table comes from one run, so the comparisons hold.

## Score a posting: API and demo

`fraud-screening export` trains the selected LightGBM model on the training posters only, calibrates it on out-of-fold
scores (isotonic) and sets the review cutoff at the score that puts 5% of training postings in the queue. The same
scorer sits behind a FastAPI service and a Streamlit demo; each answer has the fraud probability, the review decision,
the top three reasons (TreeSHAP) and the SQL rules that fire. The demo is live at
[fraud-screening-6k9zsgntf5vu2bjgmvt8uj.streamlit.app](https://fraud-screening-6k9zsgntf5vu2bjgmvt8uj.streamlit.app/). Numbers below come from
[`results/serving.json`](results/serving.json), written by `python experiments/score_latency.py`.

- **Held-out posters:** PR-AUC 0.639, the same model as the headline table. The cutoff, set on training postings only,
  sends 6.1% of the held-out postings to review and catches 68% of their scams with 54% precision.
- **Speed on a 4-core CPU:** 106 ms median (144 ms at p90) for one posting with its reasons and rules, 8.3 ms per
  posting in a batch of 200. Building the scorer takes about five minutes.

```bash
pip install -e ".[serve,demo]"
fraud-screening export                     # rewrites models/scorer.joblib
uvicorn fraud_screening.api:app            # POST /score, POST /score/batch, GET /health
curl -s localhost:8000/score -H 'content-type: application/json' \
  -d '{"title": "Data Entry Clerk", "description": "Earn $500 weekly pay from home. No experience needed."}'
streamlit run streamlit_app.py             # loads models/scorer.joblib
```

To put the demo online with Streamlit Community Cloud: create an app from this repository, branch `main`, main file
path `streamlit_app.py`, Python 3.12 (the default). It installs `requirements.txt`, which pins the library
versions that wrote `models/scorer.joblib`, plus `libgomp1` from `packages.txt` for LightGBM.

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
  scorer.py, api.py        the exported scorer and its FastAPI service
streamlit_app.py           demo: paste a posting, see the decision and why
models/scorer.joblib       the exported scorer the demo and API load (5 MB; rebuild with fraud-screening export)
requirements.txt           pinned demo dependencies for Streamlit Community Cloud
experiments/calibrate.py   calibration and review-policy cost study
experiments/embed.py, finetune.py, compare.py  text-model comparison (run in Actions)
experiments/score_latency.py serving numbers and latency of the exported scorer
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

Tools: Python, pandas, scikit-learn, LightGBM, DuckDB (SQL), FastAPI, Streamlit, pytest, GitHub Actions, matplotlib/seaborn, Jupyter.
