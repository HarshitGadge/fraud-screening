"""Demo: paste a job posting and see whether it would go to review, and why.

Run locally with ``streamlit run app/streamlit_app.py``. It loads the scorer committed next to it
(``app/scorer.joblib``, written by ``fraud-screening export`` with the versions pinned in
``app/requirements.txt``), or ``FRAUD_SCORER`` if set. Without one it downloads the public dataset,
checks its SHA-256 and builds the scorer once (about five minutes on a laptop), then reuses it.
"""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud runs this file from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_screening.data import EXPECTED_SHA256, load_postings  # noqa: E402
from fraud_screening.scorer import Scorer, build_scorer  # noqa: E402

DATA_URL = "https://media.githubusercontent.com/media/aghilissen/FakeJobDetection/master/data/fake_job_postings.csv"
SCORER_PATH = Path(os.environ.get("FRAUD_SCORER", Path(__file__).with_name("scorer.joblib")))

EXAMPLES = {
    "Blank form": {},
    "Typical scam pattern": {
        "title": "Data Entry Clerk - Work From Home",
        "location": "US, TX, Houston",
        "salary_range": "40000-60000",
        "description": "Earn $500 weekly pay from home. No experience needed. Data entry work, flexible hours. "
        "Send your details to get started today.",
        "telecommuting": True,
        "employment_type": "Part-time",
        "required_experience": "Entry level",
        "required_education": "High School or equivalent",
        "industry": "Oil & Energy",
        "function": "Administrative",
    },
    "Typical real posting": {
        "title": "Senior Data Engineer",
        "location": "US, NY, New York",
        "department": "Engineering",
        "company_profile": "We build analytics software used by hospitals to schedule staff and track outcomes.",
        "description": "You will design batch and streaming pipelines in Spark and Airflow, own data quality checks "
        "and work with analysts to model clinical data.",
        "requirements": "5+ years with Python and SQL, experience with Spark, cloud data warehouses.",
        "benefits": "Health, dental and vision, 401(k) match, four weeks of paid leave.",
        "has_company_logo": True,
        "has_questions": True,
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Hospital & Health Care",
        "function": "Engineering",
    },
}


@st.cache_resource(show_spinner="Building the model once from the public dataset (about five minutes)...")
def get_scorer() -> Scorer:
    if SCORER_PATH.exists():
        return Scorer.load(SCORER_PATH)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fake_job_postings.csv"
        urllib.request.urlretrieve(DATA_URL, path)
        df = load_postings(path, verify=True)  # refuses anything but the published file (SHA-256 check)
    return build_scorer(df)


st.set_page_config(page_title="Fake job posting screener", page_icon=":mag:")
st.title("Fake job posting screener")
st.write(
    "A LightGBM model on TF-IDF text and posting metadata, trained on the EMSCAD dataset with whole posters "
    "held out, plus six SQL screening rules. Paste a posting to see its fraud probability, whether it would go "
    "to a human reviewer, and the features that pushed it up."
)

scorer = get_scorer()
m = scorer.meta
st.caption(
    f"On {m['test_postings']:,} postings from posters it never saw: PR-AUC {m['test']['pr_auc']:.3f}. "
    f"The review cutoff sent {m['test_review_share']:.1%} of them to review, catching "
    f"{m['test_review_recall']:.0%} of the scams with {m['test_review_precision']:.0%} precision. "
    f"Dataset SHA-256 {EXPECTED_SHA256[:12]}..."
)

choice = st.radio("Start from", list(EXAMPLES), horizontal=True)
ex = EXAMPLES[choice]

with st.form("posting"):
    title = st.text_input("Title", ex.get("title", ""))
    location = st.text_input("Location (country, state, city)", ex.get("location", ""))
    c1, c2 = st.columns(2)
    department = c1.text_input("Department", ex.get("department", ""))
    salary_range = c2.text_input("Salary range", ex.get("salary_range", ""))
    company_profile = st.text_area("Company profile", ex.get("company_profile", ""))
    description = st.text_area("Description", ex.get("description", ""), height=150)
    requirements = st.text_area("Requirements", ex.get("requirements", ""))
    benefits = st.text_area("Benefits", ex.get("benefits", ""))
    c3, c4, c5 = st.columns(3)
    telecommuting = c3.checkbox("Remote", ex.get("telecommuting", False))
    has_company_logo = c4.checkbox("Has company logo", ex.get("has_company_logo", False))
    has_questions = c5.checkbox("Has screening questions", ex.get("has_questions", False))
    c6, c7 = st.columns(2)
    employment_type = c6.text_input("Employment type", ex.get("employment_type", ""))
    required_experience = c7.text_input("Required experience", ex.get("required_experience", ""))
    required_education = c6.text_input("Required education", ex.get("required_education", ""))
    industry = c7.text_input("Industry", ex.get("industry", ""))
    function = c6.text_input("Function", ex.get("function", ""))
    submitted = st.form_submit_button("Score posting")

if submitted:
    posting = dict(
        title=title,
        location=location,
        department=department,
        salary_range=salary_range,
        company_profile=company_profile,
        description=description,
        requirements=requirements,
        benefits=benefits,
        telecommuting=telecommuting,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
        employment_type=employment_type,
        required_experience=required_experience,
        required_education=required_education,
        industry=industry,
        function=function,
    )
    result = scorer.score([posting])[0]
    a, b = st.columns(2)
    a.metric("Fraud probability", f"{result['fraud_probability']:.1%}")
    b.metric("Decision", "Send to review" if result["send_to_review"] else "No review")
    st.subheader("Why the model scored it this way")
    st.write("\n".join(f"- {r}" for r in result["reasons"]) or "Nothing pushed this posting toward fraud.")
    st.subheader("Screening rules that fire")
    st.write("\n".join(f"- {r}" for r in result["rules_fired"]) or "None of the six rules fire.")
