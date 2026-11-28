# %% [markdown]
# # Screening fraudulent job postings: rules vs. machine learning under a review budget
#
# **Business question.** A job board's trust & safety team can only manually review a small share of new postings.
# Which postings should they review first, and how much fraud does each approach catch for the same review effort?
#
# **Data.** EMSCAD / "Real or Fake Job Posting" dataset: 17,880 postings, 866 labelled fraudulent (4.8%).
# See `data/README.md` for how to download it.
#
# **Approach.**
# 1. Profile where fraud concentrates (data-quality gaps turn out to be the strongest signal).
# 2. Build a transparent SQL rule baseline in DuckDB and measure each rule's precision, recall and alert volume.
# 3. Train two models (TF-IDF + metadata logistic regression, and LightGBM), select with 5-fold CV on the training set,
#    and evaluate once on a held-out 20% test set.
# 4. Compare rules and models *at equal review volume* and pick an operating point for a fixed daily review budget.

# %%
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve

# All modelling code lives in the package (src/fraud_screening); `fraud-screening train` runs the same steps
# from the command line and writes results/metrics.json, which the README numbers come from.
from fraud_screening.data import load_postings
from fraud_screening.pipeline import run

SEED = 42
pd.set_option("display.precision", 3)
sns.set_theme(style="whitegrid")
df = load_postings("data/fake_job_postings.csv")  # checks the file's SHA-256 against the published dataset
print(df.shape, "fraud rate:", round(df.fraudulent.mean(), 4), "| distinct posters:", df.poster.nunique())

# One call runs every step below (split, rules, 5-fold CV, final fit, test evaluation); the cells show its pieces.
metrics, art = run(df, seed=SEED)
train, test = art["train"], art["test"]

# %% [markdown]
# ## 1. Hold out unseen posters before looking at anything
# Many fraudulent postings are near-copies from the same few scam operations. A random split would put copies of the
# same scam in both train and test, and the model would simply memorise company names. Instead, the split is
# **grouped by poster**, so the 20% test set contains only companies the model has never seen: the realistic case of a new scammer.
# All exploration and rule design below uses the training set only.

# %%
assert set(train.poster).isdisjoint(test.poster)
print(f"train {len(train):,} ({train.fraudulent.sum()} fraud) | test {len(test):,} ({test.fraudulent.sum()} fraud) | shared posters: 0")

# %% [markdown]
# ## 2. Where does fraud concentrate? (training set)
# Missing information is the loudest signal: postings without a company logo or company profile are fraudulent
# far more often than the base rate.

# %%
def rate_by(col, min_n=50):
    g = train.groupby(train[col].fillna("Missing") if train[col].dtype == object else train[col]).fraudulent.agg(fraud_rate="mean", postings="size")
    return g[g.postings >= min_n].sort_values("fraud_rate", ascending=False)

missing = pd.DataFrame({
    c: {"fraud rate if missing": train[train[c].isna()].fraudulent.mean(),
        "fraud rate if present": train[train[c].notna()].fraudulent.mean(),
        "share missing": train[c].isna().mean()}
    for c in ["company_profile", "requirements", "benefits", "salary_range", "department"]}).T
display(missing)
display(rate_by("has_company_logo"))
display(rate_by("industry").head(8))
display(rate_by("country", 100).head(6))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rate_by("employment_type").fraud_rate.plot.barh(ax=axes[0], color="#4C72B0"); axes[0].set_title("Fraud rate by employment type")
rate_by("required_experience").fraud_rate.plot.barh(ax=axes[1], color="#4C72B0"); axes[1].set_title("Fraud rate by required experience")
for a in axes: a.axvline(train.fraudulent.mean(), color="grey", ls="--", lw=1); a.set_xlabel("fraud rate")
plt.tight_layout(); plt.savefig("images/fraud_rate_segments.png", dpi=120); plt.show()

# %% [markdown]
# ## 3. Transparent rule baseline (SQL in DuckDB)
# Rules live in `src/fraud_screening/sql/rules.sql`. For each rule: how many postings it flags (review workload), what share of flags
# are fraud (precision), and what share of all fraud it catches (recall). Measured on the **training** set, where rules were designed.

# %%
display(pd.DataFrame(metrics["rules_train"]).set_index("rule"))

# %% [markdown]
# ## 4. Models: TF-IDF text + structured metadata (5-fold CV, grouped by poster)
# Features: TF-IDF on title/company profile/description/requirements/benefits (word 1–2-grams),
# one-hot metadata (employment type, experience, education, industry, function, country), and missing-field flags.

# %%
cv_tbl = pd.DataFrame(metrics["cv"]).T
display(cv_tbl)
best = metrics["selected_model"]; print("selected on CV PR-AUC:", best)

# %% [markdown]
# PR-AUC (average precision) is the primary metric: with 4.8% fraud, ROC-AUC looks flattering because it rewards
# ranking the huge pool of legitimate postings correctly. PR-AUC measures how clean the review queue is.

# %% [markdown]
# ## 5. One-time evaluation on the held-out test set

# %%
p_test = art["p_test"]
display(pd.DataFrame(metrics["test"]).T)

# %% [markdown]
# ### How much would a random split have overstated performance?
# Same logistic regression, but trained and tested on a plain random 80/20 split, where copies of the same scam land on both sides.

# %%
display(pd.DataFrame(metrics["leakage"]).T)

# %% [markdown]
# ## 6. The decision: what does a fixed review budget buy?
# If reviewers can check the top *k*% of postings ranked by risk, how much fraud do they catch and how clean is the queue?
# Rules are compared at the review volume they actually generate.

# %%
y = test.fraudulent.values
display(pd.DataFrame(metrics["budgets"]).T)
display(pd.DataFrame(metrics["rules_vs_model"]).T)
anyrule = metrics["rules_vs_model"]["rules_any"]

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m, p in p_test.items():
    pr, rc, _ = precision_recall_curve(y, p); ax.plot(rc, pr, label=f"{m} (AP={average_precision_score(y, p):.2f})")
ax.scatter([anyrule["recall"]], [anyrule["precision"]], color="black", zorder=5, label="SQL rules (any fires)")
ax.axhline(y.mean(), color="grey", ls="--", lw=1, label="base rate")
ax.set_xlabel("recall (share of fraud caught)"); ax.set_ylabel("precision (share of queue that is fraud)")
ax.set_title("Held-out test set: precision vs recall"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("images/pr_curve_test.png", dpi=120); plt.show()

# %% [markdown]
# ## 7. What drives the logistic regression's risk score?

# %%
lr = art["models"]["logistic_regression"]
names = art["featurizer"].feature_names()
coef = pd.Series(lr.coef_[0], index=names).sort_values()
display(pd.DataFrame({"pushes toward FRAUD": coef.tail(15)[::-1].index, "pushes toward LEGIT": coef.head(15).index}))

# %% [markdown]
# ## 8. Error analysis: fraud the model misses in its top-5% queue

# %%
k = int(round(0.05 * len(test))); flagged = np.zeros(len(test), bool); flagged[np.argsort(-p_test[best], kind="stable")[:k]] = True
missed = test[(y == 1) & ~flagged]
print(f"fraud postings outside the top-5% queue: {len(missed)} of {y.sum()}")
display(pd.DataFrame({
    "missed fraud": missed[["has_company_logo", "telecommuting"]].mean().tolist() + [missed.company_profile.notna().mean()],
    "caught fraud": test[(y == 1) & flagged][["has_company_logo", "telecommuting"]].mean().tolist() + [test[(y == 1) & flagged].company_profile.notna().mean()]},
    index=["has company logo", "telecommuting", "has company profile"]))
