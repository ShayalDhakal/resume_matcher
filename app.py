# app.py
# Simple Streamlit Resume ↔ Job Description Matcher
# Run with: streamlit run app.py

import re
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- Helpers ----------------
DEFAULT_SKILLS = ["python","sql","pandas","numpy","excel","tableau","aws","machine learning","data analysis"]

def normalize(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_skills(text, vocab):
    return [s for s in vocab if s in text.lower()]

def tfidf_score(resume, jd):
    v = TfidfVectorizer(stop_words="english", max_features=5000)
    X = v.fit_transform([resume, jd])
    return float(cosine_similarity(X[0], X[1])[0,0])

# ---------------- UI ----------------
st.title("📌 Resume ↔ Job Matcher")

# ---- Upload datasets (optional for EDA) ----
jobs_file = st.file_uploader("Upload Jobs CSV (optional)", type="csv")
res_file  = st.file_uploader("Upload Resumes CSV (optional)", type="csv")

if jobs_file:
    jobs = pd.read_csv(jobs_file)
    st.subheader("EDA on Jobs Dataset")

    # Top job titles
    if "Job Title" in jobs.columns:
        top_titles = jobs["Job Title"].value_counts().head(10)
        fig, ax = plt.subplots()
        top_titles.plot(kind="barh", ax=ax)
        ax.set_title("Top Job Titles")
        st.pyplot(fig)

    # Salary distribution
    if "Salary Range" in jobs.columns:
        mids = jobs["Salary Range"].dropna().astype(str).str.extract(r"(\d+)").astype(float)
        if not mids.empty:
            fig2, ax2 = plt.subplots()
            mids[0].plot(kind="hist", bins=20, ax=ax2)
            ax2.set_title("Salary Distribution (approx)")
            st.pyplot(fig2)

    # Skills demand
    if "Job Description" in jobs.columns:
        skills = Counter()
        for t in jobs["Job Description"].dropna():
            skills.update(extract_skills(t, DEFAULT_SKILLS))
        if skills:
            fig3, ax3 = plt.subplots()
            pd.Series(skills).sort_values().plot(kind="barh", ax=ax3)
            ax3.set_title("Top Skills in JDs")
            st.pyplot(fig3)

# ---- Match a single Resume ↔ JD ----
st.header("Match Resume to Job Description")
resume_text = st.text_area("Paste Resume Text")
jd_text     = st.text_area("Paste Job Description")

if st.button("Check Match"):
    if resume_text and jd_text:
        score = tfidf_score(normalize(resume_text), normalize(jd_text))
        pct = int(score*100)
        st.metric("Match Score", f"{pct}%")

        # Feedback
        res_skills = extract_skills(resume_text, DEFAULT_SKILLS)
        jd_skills  = extract_skills(jd_text, DEFAULT_SKILLS)
        present = sorted(set(res_skills) & set(jd_skills))
        missing = sorted(set(jd_skills) - set(res_skills))

        st.subheader("Feedback Panel")
        st.write("**Present Skills:**", ", ".join(present) if present else "None")
        st.write("**Missing Skills:**", ", ".join(missing) if missing else "None")

        # Tips
        st.subheader("Resume Improvement Tips")
        if missing:
            st.write(f"- Add or highlight: {', '.join(missing)}")
        if not missing:
            st.write("- Good coverage! Just emphasize achievements with numbers.")
    else:
        st.warning("Please paste both resume and job description.")


