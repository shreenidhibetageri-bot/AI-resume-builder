import os

import streamlit as st

from analyzer import analyze
from llm_feedback import FeedbackError, get_feedback


def show_list(title, items, empty):
    st.subheader(title)
    if not items:
        st.write(empty)
    for item in items:
        st.text(f"• {item}")  # plain text: the content comes from the user or the LLM


st.title("AI Resume Analyzer")
st.caption("Compare a resume with a job description, then get feedback from Google Gemini.")

resume_text = st.text_area("Paste Resume Here", height=200)
job_text = st.text_area("Paste Job Description Here", height=200)
both_filled = bool(resume_text.strip() and job_text.strip())

api_key = os.environ.get("GEMINI_API_KEY") or st.sidebar.text_input(
    "Gemini API key", type="password",
    help="Used only for this session. Create one at https://aistudio.google.com/apikey")

if st.button("Analyze keywords"):
    if both_filled:
        result = analyze(resume_text, job_text)
        st.success(f"Match Score: {result['score']}%")
        show_list("Keywords you already have", result["matched"], "None found.")
        show_list("Keywords missing from your resume", result["missing"], "None missing.")
        st.caption("Add a missing keyword only if you really have that skill.")
    else:
        st.warning("Please enter both fields.")

st.caption("AI feedback sends both texts to Google. Remove your phone number and address first.")
if st.button("Get AI feedback"):
    if not both_filled:
        st.warning("Please enter both fields.")
    elif not api_key:
        st.warning("Add a Gemini API key in the sidebar, or set GEMINI_API_KEY.")
    else:
        try:
            with st.spinner("Asking Gemini..."):
                feedback = get_feedback(resume_text, job_text, api_key)
        except FeedbackError as e:
            st.error(str(e))
        else:
            st.subheader("Summary")
            st.text(feedback.summary)
            show_list("Strengths", feedback.strengths, "None listed.")
            show_list("Gaps", feedback.gaps, "None listed.")
            if feedback.rewrites:
                st.subheader("Suggested rewrites")
            for rewrite in feedback.rewrites:
                st.text(f"Before: {rewrite.original}\nAfter:  {rewrite.improved}")
