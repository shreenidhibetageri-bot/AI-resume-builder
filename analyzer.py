"""Keyword matching between a resume and a job description (classic NLP, runs locally)."""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A word may contain or end with + and #, and may contain dots: c++, c#, node.js, scikit-learn
TOKEN_PATTERN = r"[a-z0-9][a-z0-9+#]*(?:[.\-][a-z0-9+#]+)*"


def clean_text(text):
    """Lower-case the text and collapse spaces. Punctuation is handled by TOKEN_PATTERN."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def analyze(resume, job, top_n=10):
    """Return the match score (0-100) and the job's top keywords, split into matched and missing."""
    vectorizer = TfidfVectorizer(stop_words="english", token_pattern=TOKEN_PATTERN)
    try:
        matrix = vectorizer.fit_transform([clean_text(resume), clean_text(job)])
    except ValueError:  # only stop words or symbols, so there is nothing to compare
        return {"score": 0.0, "matched": [], "missing": []}

    score = round(float(cosine_similarity(matrix[0], matrix[1])[0][0]) * 100, 2)
    resume_weights, job_weights = matrix.toarray()
    words = vectorizer.get_feature_names_out()

    # Rank by how often the job uses the word, not by TF-IDF: with only two texts, IDF would
    # push every word they share below the words they don't.
    counts = job_weights / vectorizer.idf_
    ranked = sorted((i for i in range(len(words)) if counts[i] > 0),
                    key=lambda i: (-counts[i], words[i]))
    return {
        "score": score,
        "matched": [str(words[i]) for i in ranked if resume_weights[i] > 0][:top_n],
        "missing": [str(words[i]) for i in ranked if resume_weights[i] == 0][:top_n],
    }
