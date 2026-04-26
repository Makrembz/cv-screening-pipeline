"""
tests/test_question_gen.py — Unit tests for question_gen.py

Covers:
  - Successful response: valid 5–8 string list
  - Markdown fence stripping fallback
  - JSON array buried in prose preamble
  - Graceful failure on Groq exception (unavailable, rate-limit)
  - Fallback model is tried after primary is rate-limited
  - Empty / malformed JSON responses raise QuestionParseError
  - System prompt format strings resolve correctly
  - Semantic bucket slicing (skill/gap/motivational)
  - API key missing raises EnvironmentError

No real HTTP calls are made — all outbound requests are mocked.
"""

import sys
import json
from pathlib import Path
from unittest.mock import MagicMock, patch, call
import pytest
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from question_gen import (
    generate_questions,
    QuestionSet,
    QuestionParseError,
    GroqUnavailableError,
    GroqRateLimitError,
    _strip_markdown_fences,
    _find_json_array,
    _parse_questions,
    _build_user_prompt,
    MIN_SKILL_QUESTIONS,
    MIN_GAP_QUESTIONS,
    MIN_MOTIVATIONAL_QUESTIONS,
    MIN_TOTAL_QUESTIONS,
    PRIMARY_MODEL,
    FALLBACK_MODEL,
)

# ── Shared test data ───────────────────────────────────────────────────
SKILLS       = ["python", "machine learning", "nlp", "docker"]
JD           = "Senior ML Engineer, 5+ years, Python, PyTorch, AWS, NLP."
CANDIDATE_ID = "test_candidate"

VALID_QUESTIONS = [
    "Describe a time you deployed an NLP model to production.",
    "Walk me through how you have used Docker in a machine learning pipeline.",
    "What gap do you see between your current experience and this role?",
    "Tell me what motivates you to apply for this position.",
    "How do you approach debugging a model that performs well offline but degrades in production?",
]

def _ok_response(questions=None):
    """Build a mock httpx.Response that returns the given questions as JSON."""
    qs = questions or VALID_QUESTIONS
    content = json.dumps(qs)
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    resp.raise_for_status = MagicMock()
    return resp

def _rate_limit_response():
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 429
    err = httpx.HTTPStatusError("rate limited", request=MagicMock(), response=resp)
    resp.raise_for_status.side_effect = err
    return resp


# ═══════════════════════════════════════════════════════════════════════
# 1. Markdown / preamble cleaning
# ═══════════════════════════════════════════════════════════════════════

class TestStripMarkdownFences:

    def test_strips_json_fence(self):
        raw = '```json\n["q1","q2"]\n```'
        assert _strip_markdown_fences(raw) == '["q1","q2"]'

    def test_strips_plain_fence(self):
        raw = '```\n["q1"]\n```'
        assert _strip_markdown_fences(raw) == '["q1"]'

    def test_strips_single_backtick(self):
        raw = '`["q1"]`'
        assert _strip_markdown_fences(raw) == '["q1"]'

    def test_passthrough_when_no_fences(self):
        raw = '["q1","q2"]'
        assert _strip_markdown_fences(raw) == raw

    def test_whitespace_trimmed(self):
        raw = '  ["q1"]  '
        assert _strip_markdown_fences(raw) == '["q1"]'


class TestFindJsonArray:

    def test_extracts_clean_array(self):
        assert _find_json_array('["a","b"]') == '["a","b"]'

    def test_extracts_from_prose_preamble(self):
        raw = 'Here are your questions:\n["q1","q2"]'
        assert _find_json_array(raw) == '["q1","q2"]'

    def test_raises_when_no_array(self):
        with pytest.raises(QuestionParseError):
            _find_json_array("Just some text with no brackets")

    def test_raises_when_unbalanced(self):
        with pytest.raises(QuestionParseError):
            _find_json_array('["q1"')


# ═══════════════════════════════════════════════════════════════════════
# 2. Question list validation
# ═══════════════════════════════════════════════════════════════════════

class TestParseQuestions:

    def test_valid_list_passes(self):
        raw = json.dumps(VALID_QUESTIONS)
        qs = _parse_questions(raw)
        assert len(qs) == len(VALID_QUESTIONS)
        assert all(isinstance(q, str) for q in qs)

    def test_too_few_questions_raises(self):
        raw = json.dumps(["Only one question here."])
        with pytest.raises(QuestionParseError, match="minimum"):
            _parse_questions(raw)

    def test_non_list_raises(self):
        raw = '{"error": "oops"}'
        with pytest.raises(QuestionParseError, match="array"):
            _parse_questions(raw)

    def test_strips_empty_strings(self):
        qs_with_empty = VALID_QUESTIONS + ["", "  "]
        raw = json.dumps(qs_with_empty)
        result = _parse_questions(raw)
        assert all(q.strip() for q in result)

    def test_invalid_json_raises(self):
        with pytest.raises(QuestionParseError):
            _parse_questions("not json at all")

    def test_markdown_fence_stripped_before_parse(self):
        raw = "```json\n" + json.dumps(VALID_QUESTIONS) + "\n```"
        result = _parse_questions(raw)
        assert len(result) == len(VALID_QUESTIONS)


# ═══════════════════════════════════════════════════════════════════════
# 3. generate_questions — happy path
# ═══════════════════════════════════════════════════════════════════════

class TestGenerateQuestionsHappyPath:

    def test_returns_question_set(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                candidate_id=CANDIDATE_ID,
                skills=SKILLS,
                years_of_experience=6.0,
                highest_degree="master",
                job_titles=["Data Scientist"],
                job_description=JD,
                api_key="test-key",
            )
        assert isinstance(result, QuestionSet)

    def test_question_count_in_valid_range(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert MIN_TOTAL_QUESTIONS <= len(result.questions) <= 8

    def test_all_questions_are_strings(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert all(isinstance(q, str) for q in result.questions)

    def test_semantic_buckets_sliced_correctly(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert len(result.skill_questions)        == MIN_SKILL_QUESTIONS
        assert len(result.gap_questions)          == MIN_GAP_QUESTIONS
        assert len(result.motivational_questions) == MIN_MOTIVATIONAL_QUESTIONS

    def test_model_used_is_recorded(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert result.model_used == PRIMARY_MODEL

    def test_raw_response_stored(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = _ok_response()
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert len(result.raw_response) > 0

    def test_markdown_fence_output_still_parsed(self):
        """Model wraps output in ```json despite being told not to — must still work."""
        fenced = "```json\n" + json.dumps(VALID_QUESTIONS) + "\n```"
        resp = _ok_response()
        resp.json.return_value = {"choices": [{"message": {"content": fenced}}]}

        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = resp
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert len(result.questions) == len(VALID_QUESTIONS)

    def test_prose_preamble_output_still_parsed(self):
        """Model prepends "Here are your questions:" — array must still be found."""
        preambled = "Here are your questions:\n" + json.dumps(VALID_QUESTIONS)
        resp = _ok_response()
        resp.json.return_value = {"choices": [{"message": {"content": preambled}}]}

        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = resp
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert len(result.questions) == len(VALID_QUESTIONS)


# ═══════════════════════════════════════════════════════════════════════
# 4. Rate-limit fallback
# ═══════════════════════════════════════════════════════════════════════

class TestRateLimitFallback:

    def test_fallback_model_used_after_primary_exhausted(self):
        """All retries on primary fail with 429 → fallback model succeeds."""
        with patch("question_gen.httpx.Client") as MockClient, \
             patch("question_gen.time.sleep"):                   # don't actually sleep

            mock_post = MockClient.return_value.__enter__.return_value.post
            # First 3 calls (primary retries) → 429; 4th call (fallback) → 200
            mock_post.side_effect = [
                _rate_limit_response(),
                _rate_limit_response(),
                _rate_limit_response(),
                _ok_response(),
            ]
            result = generate_questions(
                CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
            )
        assert result.model_used == FALLBACK_MODEL
        assert len(result.questions) >= MIN_TOTAL_QUESTIONS

    def test_both_models_exhausted_raises_rate_limit_error(self):
        """All retries on both models fail → GroqRateLimitError raised."""
        with patch("question_gen.httpx.Client") as MockClient, \
             patch("question_gen.time.sleep"):

            mock_post = MockClient.return_value.__enter__.return_value.post
            mock_post.side_effect = [_rate_limit_response()] * 10  # infinite 429s

            with pytest.raises(GroqRateLimitError):
                generate_questions(
                    CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
                )


# ═══════════════════════════════════════════════════════════════════════
# 5. Error handling
# ═══════════════════════════════════════════════════════════════════════

class TestErrorHandling:

    def test_network_error_raises_groq_unavailable(self):
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.side_effect = \
                httpx.RequestError("DNS failure", request=MagicMock())
            with pytest.raises(GroqUnavailableError):
                generate_questions(
                    CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
                )

    def test_malformed_json_raises_parse_error(self):
        resp = _ok_response()
        resp.json.return_value = {"choices": [{"message": {"content": "NOT JSON AT ALL"}}]}
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = resp
            with pytest.raises(QuestionParseError):
                generate_questions(
                    CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
                )

    def test_missing_api_key_raises_environment_error(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch("question_gen.os.getenv", return_value=None):
                with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
                    generate_questions(
                        CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key=None
                    )

    def test_too_few_questions_from_model_raises_parse_error(self):
        too_few = ["Just one question."]
        resp = _ok_response(too_few)
        with patch("question_gen.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = resp
            with pytest.raises(QuestionParseError, match="minimum"):
                generate_questions(
                    CANDIDATE_ID, SKILLS, 6.0, "master", [], JD, api_key="test-key"
                )


# ═══════════════════════════════════════════════════════════════════════
# 6. Prompt construction
# ═══════════════════════════════════════════════════════════════════════

class TestBuildUserPrompt:

    def test_contains_candidate_id(self):
        prompt = _build_user_prompt("jane_doe", ["python"], 5.0, "master", [], JD)
        assert "jane_doe" in prompt

    def test_contains_skills(self):
        prompt = _build_user_prompt("x", ["python", "docker"], 3.0, "bachelor", [], JD)
        assert "python" in prompt
        assert "docker" in prompt

    def test_contains_job_description(self):
        prompt = _build_user_prompt("x", [], 0.0, None, [], "Unique JD phrase XYZ123")
        assert "Unique JD phrase XYZ123" in prompt

    def test_no_degree_shows_not_specified(self):
        prompt = _build_user_prompt("x", [], 0.0, None, [], JD)
        assert "not specified" in prompt

    def test_no_skills_shows_not_specified(self):
        prompt = _build_user_prompt("x", [], 0.0, "bachelor", [], JD)
        assert "not specified" in prompt
