import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from llm_feedback import MODELS, FeedbackError, get_feedback

RESUME = "Built a crop app in Python.\nLed a team of 3."
GOOD = json.dumps({
    "summary": "Good fit.", "strengths": ["Python"], "gaps": ["Docker"],
    "rewrites": [
        {"original": "Built a crop app in  Python.", "improved": "Developed a crop app in Python."},
        {"original": "Managed 50 servers.", "improved": "Ran 50 servers."},
    ],
})


class FakeClient:
    """Stands in for Gemini, so the tests need no key and no internet."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.models = SimpleNamespace(generate_content=self.generate)

    def generate(self, model, contents, config):
        self.calls.append(model)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


def api_error(code, message="x"):
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def test_invented_resume_lines_are_dropped():
    feedback = get_feedback(RESUME, "job", "key", FakeClient(GOOD))
    assert [r.improved for r in feedback.rewrites] == ["Developed a crop app in Python."]


@pytest.mark.parametrize("code", [404, 429, 503])
def test_next_model_is_tried(code):
    client = FakeClient(api_error(code), GOOD)
    assert get_feedback(RESUME, "job", "key", client).gaps == ["Docker"]
    assert client.calls == MODELS


@pytest.mark.parametrize("replies, message", [
    ([api_error(400, "API key not valid")], "rejected the API key"),
    ([api_error(503), api_error(503)], "unavailable"),
    (["{not json"], "incomplete"),
    ([None], "incomplete"),
])
def test_failures_give_a_clear_message(replies, message):
    with pytest.raises(FeedbackError, match=message):
        get_feedback(RESUME, "job", "key", FakeClient(*replies))
