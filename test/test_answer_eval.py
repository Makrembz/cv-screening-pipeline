"""
tests/test_answer_eval.py — Unit tests for answer_eval.py

Covers:
  - Successful evaluation: all four required keys present and typed correctly
  - Score boundary conditions → correct flag derivation
  - Flag always recomputed from score (model mismatch overridden)
  - Blank answer short-circuit (no API call, score=0, flag=weak)
  - Malformed JSON: missing keys filled with safe defaults
  - Markdown fences and prose preamble stripped before parse
  - Rate-limit fallback: fallback model used after primary exhausted
  - Network error → GroqUnavailableError
  - Missing API key → EnvironmentError
  - evaluate_all_answers processes list in order
  - average_score and summary_flag helpers
"""

import sys
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer_eval import (
    evaluate_answer,
    evaluate_all_answers,
    average_score,
    summary_flag,
    EvaluationResult,
    EvaluationParseError,
    GroqUnavailableError,
    GroqRateLimitError,
    _strip_markdown_fences,
    _find_json_object,
    _parse_evaluation,
    _derive_flag,
    _build_user_prompt,
    STRONG_THRESHOLD,
    WEAK_THRESHOLD,
    PRIMARY_MODEL,
    FALLBACK_MODEL,
)

# ── Helpers ────────────────────────────────────────────────────────────
QUESTION = "Describe your experience with deploying ML models to production."
ANSWER   = "I deployed a PyTorch model on AWS SageMaker and reduced latency by 40%."
JD       = "Senior ML Engineer, Python, PyTorch, AWS, NLP, 5+ years."

def _groq_response(payload: dict):
    """Wrap a dict in a mock httpx response."""
    content = json.dumps(payload)
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status = MagicMock()
    return resp

def _rate_limit_response():
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 429
    err = httpx.HTTPStatusError("429", request=MagicMock(), response=resp)
    resp.raise_for_status.side_effect = err
    return resp

VALID_EVAL = {
    "score": 8,
    "justification": "Candidate gave a concrete, measurable example of production deployment.",
    "keywords_detected": ["PyTorch", "AWS SageMaker", "latency"],
    "flag": "strong",
}


# ═══════════════════════════════════════════════════════════════════════
# 1. Fence / object extraction helpers
# ═══════════════════════════════════════════════════════════════════════

class TestStripMarkdownFences:

    def test_json_fence_stripped(self):
        raw = '```json\n{"score":8}\n```'
        assert _strip_markdown_fences(raw) == '{"score":8}'

    def test_plain_fence_stripped(self):
        raw = '```\n{"score":5}\n```'
        assert _strip_markdown_fences(raw) == '{"score":5}'

    def test_passthrough_clean_json(self):
        raw = '{"score":7}'
        assert _strip_markdown_fences(raw) == raw


class TestFindJsonObject:

    def test_extracts_clean_object(self):
        assert _find_json_object('{"score":5}') == '{"score":5}'

    def test_extracts_from_prose(self):
        raw = 'Here is the evaluation: {"score":5}'
        assert _find_json_object(raw) == '{"score":5}'

    def test_handles_nested_braces_in_justification(self):
        raw = '{"score":5,"justification":"uses {key: val} pattern","keywords_detected":[],"flag":"neutral"}'
        result = _find_json_object(raw)
        assert result == raw

    def test_raises_when_no_object(self):
        with pytest.raises(EvaluationParseError):
            _find_json_object("No braces here at all")


# ═══════════════════════════════════════════════════════════════════════
# 2. Flag derivation
# ═══════════════════════════════════════════════════════════════════════

class TestDeriveFlag:

    @pytest.mark.parametrize("score,expected", [
        (0,  "weak"),
        (1,  "weak"),
        (3,  "weak"),   # boundary: WEAK_THRESHOLD = 3
        (4,  "neutral"),
        (5,  "neutral"),
        (6,  "neutral"),
        (7,  "strong"), # boundary: STRONG_THRESHOLD = 7
        (8,  "strong"),
        (9,  "strong"),
        (10, "strong"),
    ])
    def test_score_maps_to_correct_flag(self, score, expected):
        assert _derive_flag(score) == expected


# ═══════════════════════════════════════════════════════════════════════
# 3. _parse_evaluation — safe defaults and validation
# ═══════════════════════════════════════════════════════════════════════

class TestParseEvaluation:

    def _parse(self, payload):
        return _parse_evaluation(json.dumps(payload), QUESTION, ANSWER, "test-model")

    def test_valid_payload_returns_correct_result(self):
        r = self._parse(VALID_EVAL)
        assert r.score        == 8
        assert r.flag         == "strong"
        assert r.justification == VALID_EVAL["justification"]
        assert "PyTorch" in r.keywords_detected

    def test_score_clamped_above_10(self):
        r = self._parse({**VALID_EVAL, "score": 15})
        assert r.score == 10

    def test_score_clamped_below_0(self):
        r = self._parse({**VALID_EVAL, "score": -3})
        assert r.score == 0

    def test_flag_overridden_when_inconsistent_with_score(self):
        """Model says flag='neutral' but score=8 → must be 'strong'."""
        r = self._parse({**VALID_EVAL, "score": 8, "flag": "neutral"})
        assert r.flag == "strong"

    def test_flag_overridden_when_invalid(self):
        r = self._parse({**VALID_EVAL, "flag": "EXCELLENT"})
        assert r.flag in {"strong", "neutral", "weak"}

    def test_missing_score_defaults_to_zero(self):
        payload = {k: v for k, v in VALID_EVAL.items() if k != "score"}
        r = self._parse(payload)
        assert r.score == 0
        assert r.flag  == "weak"

    def test_missing_justification_gets_default(self):
        payload = {k: v for k, v in VALID_EVAL.items() if k != "justification"}
        r = self._parse(payload)
        assert isinstance(r.justification, str)
        assert len(r.justification) > 0

    def test_missing_keywords_defaults_to_empty_list(self):
        payload = {k: v for k, v in VALID_EVAL.items() if k != "keywords_detected"}
        r = self._parse(payload)
        assert r.keywords_detected == []

    def test_non_list_keywords_defaults_to_empty(self):
        r = self._parse({**VALID_EVAL, "keywords_detected": "not a list"})
        assert r.keywords_detected == []

    def test_string_score_coerced_to_int(self):
        r = self._parse({**VALID_EVAL, "score": "7"})
        assert r.score == 7

    def test_completely_malformed_json_raises(self):
        with pytest.raises(EvaluationParseError):
            _parse_evaluation("this is not json", QUESTION, ANSWER, "model")

    def test_markdown_fence_response_still_parsed(self):
        fenced = "```json\n" + json.dumps(VALID_EVAL) + "\n```"
        r = _parse_evaluation(fenced, QUESTION, ANSWER, "model")
        assert r.score == 8

    def test_model_used_recorded(self):
        r = self._parse(VALID_EVAL)
        assert r.model_used == "test-model"

    def test_question_and_answer_preserved(self):
        r = self._parse(VALID_EVAL)
        assert r.question == QUESTION
        assert r.answer   == ANSWER


# ═══════════════════════════════════════════════════════════════════════
# 4. evaluate_answer — integration with mocked Groq
# ═══════════════════════════════════════════════════════════════════════

class TestEvaluateAnswer:

    def test_happy_path_returns_evaluation_result(self):
        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = \
                _groq_response(VALID_EVAL)
            result = evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")
        assert isinstance(result, EvaluationResult)
        assert result.score == 8
        assert result.flag  == "strong"

    def test_score_3_produces_weak_flag(self):
        payload = {**VALID_EVAL, "score": 3, "flag": "weak",
                   "justification": "Vague and off-topic."}
        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = \
                _groq_response(payload)
            result = evaluate_answer(QUESTION, "Uh, I don't know.", JD, api_key="test-key")
        assert result.score == 3
        assert result.flag  == "weak"

    def test_score_7_produces_strong_flag(self):
        payload = {**VALID_EVAL, "score": 7, "flag": "strong"}
        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = \
                _groq_response(payload)
            result = evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")
        assert result.flag == "strong"

    def test_blank_answer_short_circuits_without_api_call(self):
        with patch("answer_eval.httpx.Client") as MockClient:
            result = evaluate_answer(QUESTION, "", JD, api_key="test-key")
            MockClient.assert_not_called()
        assert result.score == 0
        assert result.flag  == "weak"

    def test_whitespace_only_answer_short_circuits(self):
        with patch("answer_eval.httpx.Client") as MockClient:
            result = evaluate_answer(QUESTION, "   ", JD, api_key="test-key")
            MockClient.assert_not_called()
        assert result.score == 0

    def test_all_required_keys_present(self):
        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.return_value = \
                _groq_response(VALID_EVAL)
            result = evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")
        assert hasattr(result, "score")
        assert hasattr(result, "justification")
        assert hasattr(result, "keywords_detected")
        assert hasattr(result, "flag")

    def test_network_error_raises_groq_unavailable(self):
        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.side_effect = \
                httpx.RequestError("timeout", request=MagicMock())
            with pytest.raises(GroqUnavailableError):
                evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")

    def test_missing_api_key_raises_environment_error(self):
        with patch("answer_eval.os.getenv", return_value=None):
            with pytest.raises(EnvironmentError):
                evaluate_answer(QUESTION, ANSWER, JD, api_key=None)

    def test_fallback_model_used_after_rate_limit(self):
        with patch("answer_eval.httpx.Client") as MockClient, \
             patch("answer_eval.time.sleep"):
            mock_post = MockClient.return_value.__enter__.return_value.post
            mock_post.side_effect = [
                _rate_limit_response(),
                _rate_limit_response(),
                _rate_limit_response(),
                _groq_response(VALID_EVAL),
            ]
            result = evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")
        assert result.model_used == FALLBACK_MODEL

    def test_both_models_exhausted_raises_rate_limit_error(self):
        with patch("answer_eval.httpx.Client") as MockClient, \
             patch("answer_eval.time.sleep"):
            MockClient.return_value.__enter__.return_value.post.side_effect = \
                [_rate_limit_response()] * 10
            with pytest.raises(GroqRateLimitError):
                evaluate_answer(QUESTION, ANSWER, JD, api_key="test-key")


# ═══════════════════════════════════════════════════════════════════════
# 5. evaluate_all_answers
# ═══════════════════════════════════════════════════════════════════════

class TestEvaluateAllAnswers:

    def test_processes_all_pairs_in_order(self):
        payloads = [
            {**VALID_EVAL, "score": 8},
            {**VALID_EVAL, "score": 5, "flag": "neutral"},
            {**VALID_EVAL, "score": 2, "flag": "weak"},
        ]
        responses = [_groq_response(p) for p in payloads]

        with patch("answer_eval.httpx.Client") as MockClient:
            MockClient.return_value.__enter__.return_value.post.side_effect = responses
            results = evaluate_all_answers(
                [("Q1", "A1"), ("Q2", "A2"), ("Q3", "A3")],
                JD, api_key="test-key"
            )

        assert len(results) == 3
        assert results[0].score == 8
        assert results[1].score == 5
        assert results[2].score == 2


# ═══════════════════════════════════════════════════════════════════════
# 6. Aggregate helpers
# ═══════════════════════════════════════════════════════════════════════

class TestAggregateHelpers:

    def _make_result(self, score, flag):
        return EvaluationResult(
            question="q", answer="a", score=score,
            justification="ok", keywords_detected=[],
            flag=flag, model_used="x"
        )

    def test_average_score_correct(self):
        results = [
            self._make_result(8, "strong"),
            self._make_result(6, "neutral"),
            self._make_result(4, "neutral"),
        ]
        assert average_score(results) == pytest.approx(6.0)

    def test_average_score_empty_list(self):
        assert average_score([]) == 0.0

    def test_summary_flag_majority_strong(self):
        results = [
            self._make_result(8, "strong"),
            self._make_result(7, "strong"),
            self._make_result(4, "neutral"),
        ]
        assert summary_flag(results) == "strong"

    def test_summary_flag_majority_weak(self):
        results = [
            self._make_result(2, "weak"),
            self._make_result(1, "weak"),
            self._make_result(5, "neutral"),
        ]
        assert summary_flag(results) == "weak"

    def test_summary_flag_empty_list(self):
        assert summary_flag([]) == "neutral"
