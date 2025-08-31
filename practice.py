# app.py — upload-based matcher that survives reruns
import io
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume ↔ Job Matcher", page_icon="🧩")

st.title("🧩 Resume ↔ Job Matcher (Uploads)")

# ---------- Helpers ----------
def read_csv_safely(file):
    try:
        # Try utf-8 first; fall back to latin-1 if needed
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")

def first_present(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

@st.cache_data(show_spinner=False)
def compute_tfidf_sim(a: str, b: str) -> float:
    vec = TfidfVectorizer(min_df=1, ngram_range=(1,2), max_features=20000)
    X = vec.fit_transform([a, b])
    return float(cosine_similarity(X[0], X[1])[0,0])

def skills_coverage(resume_text: str, job_skills: str):
    if not isinstance(job_skills, str) or not job_skills.strip():
        return np.nan, []
    req = [x.strip().lower() for x in job_skills.replace("/", ",").replace("\n", ",").split(",") if x.strip()]
    if not req:
        return np.nan, []
    tokens = set(resume_text.lower().split())
    hits = sum(1 for s in req if any(tok in tokens for tok in s.split()))
    missing = [s for s in req if not any(tok in tokens for tok in s.split())]
    return hits/len(req), missing

# ---------- Session state to keep uploads persistent ----------
if "resumes_df" not in st.session_state: st.session_state.resumes_df = None
if "jobs_df" not in st.session_state:    st.session_state.jobs_df    = None

with st.sidebar:
    st.header("1) Upload CSVs")
    up_resumes = st.file_uploader("Resumes CSV", type=["csv"], key="up_resumes")
    up_jobs    = st.file_uploader("Jobs CSV",    type=["csv"], key="up_jobs")

    if up_resumes:
        st.session_state.resumes_df = read_csv_safely(up_resumes)
    if up_jobs:
        st.session_state.jobs_df = read_csv_safely(up_jobs)

    if st.session_state.resumes_df is not None:
        st.success(f"Resumes loaded: {len(st.session_state.resumes_df)} rows")
    if st.session_state.jobs_df is not None:
        st.success(f"Jobs loaded: {len(st.session_state.jobs_df)} rows")

    st.header("2) Choose columns")
    r_df = st.session_state.resumes_df
    j_df = st.session_state.jobs_df
    r_cols = r_df.columns.tolist() if r_df is not None else []
    j_cols = j_df.columns.tolist() if j_df is not None else []

    r_text_col = st.selectbox("Resume text column", r_cols, index=(r_cols.index("clean_text") if "clean_text" in r_cols else 0)) if r_cols else None
    j_text_col = st.selectbox("Job description column", j_cols, index=(j_cols.index("Job Description") if "Job Description" in j_cols else 0)) if j_cols else None
    j_title_col = st.selectbox("Job title column (optional)", ["(none)"] + j_cols, index=(j_cols.index("Job Title")+1 if "Job Title" in j_cols else 0)) if j_cols else "(none)"
    j_skills_col = st.selectbox("Job skills column (optional)", ["(none)"] + j_cols, index=(j_cols.index("skills")+1 if "skills" in j_cols else 0)) if j_cols else "(none)"

st.markdown("### 3) Pick a resume and a job, then **Check match**")

# Guardrails: show a clear message instead of “please upload”
if st.session_state.resumes_df is None or st.session_state.jobs_df is None:
    st.info("⬅️ Upload both **Resumes CSV** and **Jobs CSV** in the sidebar to begin.")
    st.stop()

resumes = st.session_state.resumes_df
jobs = st.session_state.jobs_df

# Validate chosen columns
if r_text_col is None or j_text_col is None:
    st.error("Select the resume text and job description columns in the sidebar.")
    st.stop()

# Simple selectors
col1, col2 = st.columns(2)
with col1:
    r_idx = st.number_input("Resume row index", 0, len(resumes)-1, 0)
    st.write(resumes.iloc[int(r_idx)].dropna())
with col2:
    if j_title_col != "(none)" and j_title_col in jobs.columns:
        top_titles = jobs[j_title_col].fillna("Unknown").astype(str).value_counts().head(30).index.tolist()
        picked = st.selectbox("Filter jobs by title (optional)", ["(no filter)"] + top_titles)
        view = jobs if picked == "(no filter)" else jobs[jobs[j_title_col].astype(str) == picked]
    else:
        view = jobs
    j_idx = st.number_input("Job row index (in current view)", 0, len(view)-1, 0)
    st.write(view.iloc[int(j_idx)].dropna())

# Button inside a form prevents accidental half-state, but session_state already protects uploads.
with st.form("match_form", clear_on_submit=False):
    submitted = st.form_submit_button("✅ Check match")
    if submitted:
        r = resumes.iloc[int(r_idx)]
        j = view.iloc[int(j_idx)]
        resume_text = str(r[r_text_col])
        job_text    = str(j[j_text_col])

        # Core similarity
        tfidf_sim = compute_tfidf_sim(resume_text, job_text)

        # Skills (optional)
        if j_skills_col != "(none)" and j_skills_col in view.columns:
            cov, missing = skills_coverage(resume_text, str(j[j_skills_col]))
        else:
            cov, missing = np.nan, []

        # Lightweight experience component (always 1.0 here)
        exp_component = 1.0

        # Final score
        w_tfidf, w_skills, w_exp = 0.5, 0.3, 0.2
        score = w_tfidf*tfidf_sim + w_skills*(0 if np.isnan(cov) else cov) + w_exp*exp_component

        st.subheader("📊 Match Score")
        st.metric("Overall", f"{score:.3f}")
        st.json({
            "tfidf_similarity": round(tfidf_sim, 3),
            "skills_coverage": None if np.isnan(cov) else round(cov, 3),
            "experience_component": round(exp_component, 3),
        })

        st.subheader("📝 Feedback")
        tips = []
        if missing:
            tips.append("Mention these missing skills: " + ", ".join(missing[:15]) + (" …" if len(missing) > 15 else ""))
        tips.append("Tailor your summary to echo key JD keywords and responsibilities.")
        for t in tips:
            st.write("- " + t)

