# AI Resume Analyzer

Compare a resume with a job description. The app gives a match score, lists the missing keywords, and asks an LLM (Google Gemini) for feedback.

## How AI is used

| Step | Technique | Runs where | Code |
|---|---|---|---|
| Match score and keywords | TF-IDF and cosine similarity | On your computer | [`analyzer.py`](analyzer.py) |
| Strengths, gaps and rewrites | Google Gemini API (LLM) | Google's servers | [`llm_feedback.py`](llm_feedback.py) |

What makes the LLM part more reliable:

- **Structured output:** Gemini must answer in a fixed JSON format, checked with Pydantic.
- **Hallucination check:** a suggested rewrite is shown only if its original line really is in the resume. The rewritten line can still contain mistakes, so read it before you use it.
- **Fallback:** if one Gemini model is unavailable or busy, the app tries a second one.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The match score works without a key. For AI feedback, create a [Gemini API key](https://aistudio.google.com/apikey) and paste it in the sidebar, or set `GEMINI_API_KEY`. Never commit the key.

## Run the tests

```bash
pip install pytest
pytest
```

The tests use a fake Gemini client, so they need no key.

## Limits

- The score counts matching words. It does not understand meaning, and it is not the score a company's hiring system would give.
- AI feedback sends both texts to Google. Remove your phone number and address first.
