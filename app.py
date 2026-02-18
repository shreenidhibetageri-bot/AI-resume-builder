import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

st.title("AI Resume Keyword Analyzer")

resume_text = st.text_area("Paste Resume Here")
job_text = st.text_area("Paste Job Description Here")

if st.button("Analyze"):
    if resume_text and job_text:
        resume_clean = clean_text(resume_text)
        job_clean = clean_text(job_text)

        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([resume_clean, job_clean])

        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        score = round(similarity[0][0] * 100, 2)

        st.success(f"Match Score: {score}%")
    else:
        st.warning("Please enter both fields.")
