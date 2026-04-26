"""
answer_eval.py — Stage 2: Candidate Answer Evaluation

Responsibilities:
  1. Accept a question, a candidate's answer, and the job description.
  2. Call Groq to evaluate the answer against a strict scoring rubric.
  3. Parse and validate the JSON response into an EvaluationResult dataclass.
  4. Return safe, auditable results with defaults for any missing/malformed fields.

Groq models used:
  Primary  : llama-3.3-70b-versatile
  Fallback : llama3-8b-8192  (on HTTP 429 rate-limit)

No CV text is ever sent to Groq. Only the question, the candidate's
typed answer, and the job description are transmitted.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Literal

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_API_URL    = "https://api.groq.com/openai/v1/chat/completions"
PRIMARY_MODEL   = "llama-3.3-70b-versatile"
FALLBACK_MODEL  = "llama3-8b-8192"

MAX_RETRIES          = 3
RETRY_BASE_DELAY_SEC = 5.0

# Flag thresholds (inclusive)
STRONG_THRESHOLD  = 7    # score >= 7  → "strong"
WEAK_THRESHOLD    = 3    # score <= 3  → "weak"
                          # 4–6         → "neutral"

Flag = Literal["strong", "neutral", "weak"]

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior technical recruiter and structured interview specialist. \
Your task is to evaluate a candidate's spoken answer to a single interview \
question and return a machine-readable assessment.

You will be given:
  - QUESTION: the interview question that was asked
  - ANSWER: the candidate's verbatim response
  - JOB CONTEXT: the job description, used to calibrate relevance

=== SCORING RUBRIC ===

Score 0–3  (WEAK)
  • Answer is vague, off-topic, too short to evaluate, or nonsensical.
  • Candidate shows no understanding of the concept being asked about.
  • Generic filler with no specifics ("I am a team player", "I work hard").
  • Blank or one-word answers always score 0.

Score 4–6  (NEUTRAL)
  • Answer is relevant and shows baseline understanding of the topic.
  • Missing concrete examples, metrics, or personal experience.
  • Candidate describes what they would do rather than what they have done.
  • Partial answers that address the question but leave significant gaps.

Score 7–9  (STRONG)
  • Clear, specific answer grounded in the candidate's actual experience.
  • Includes at least one concrete example, project, or measurable outcome.
  • Directly addresses both the question and its relevance to the job context.
  • Demonstrates depth: candidate shows they understand trade-offs or nuance.

Score 10  (EXCEPTIONAL — use sparingly)
  • Exceptional answer with direct, compelling, and verifiable evidence.
  • Candidate articulates impact clearly (e.g. "reduced latency by 40%").
  • Answer goes beyond the question and reveals genuine expertise.
  • Reserve score 10 for answers that would impress a senior hiring panel.

=== FLAG RULES ===
  • "strong"  — score is 7, 8, 9, or 10
  • "neutral"  — score is 4, 5, or 6
  • "weak"    — score is 0, 1, 2, or 3

=== OUTPUT FORMAT — ABSOLUTE REQUIREMENT ===
Return ONLY a raw JSON object. No preamble, no explanation, no markdown, \
no code fences. The very first character must be '{' and the very last '}'.

The object must have exactly these four keys:

{
  "score": <integer 0–10>,
  "justification": "<single sentence explaining the score, max 30 words>",
  "keywords_detected": ["<relevant term found verbatim or near-verbatim in the answer>", ...],
  "flag": "<strong | neutral | weak>"
}

Rules for each field:
  - "score": integer only, no decimals, no strings, range 0–10 inclusive.
  - "justification": one sentence, no line breaks, describes WHY this score \
was assigned. Be specific. Do not repeat the question.
  - "keywords_detected": list of strings — technical terms, skills, tools, \
methodologies, or domain concepts actually mentioned in the answer that \
are relevant to the job. Empty list [] if none detected. Do NOT fabricate \
terms not present in the answer.
  - "flag": exactly one of the three string literals "strong", "neutral", \
"weak" — no capitalisation variations, no other values.
"""

# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """Structured evaluation of one candidate answer."""
    question:           str
    answer:             str
    score:              int                  # 0–10
    justification:      str
    keywords_detected:  list[str]
    flag:               Flag
    model_used:         str
    raw_response:       str = ""             # preserved for debugging/audit

    # Derived convenience property
    @property
    def score_label(self) -> str:
        if self.score <= WEAK_THRESHOLD:
            return "weak"
        if self.score >= STRONG_THRESHOLD:
            return "strong"
        return "neutral"


# ---------------------------------------------------------------------------
# Custom exceptions (mirrors question_gen.py style)
# ---------------------------------------------------------------------------

class GroqUnavailableError(RuntimeError):
    """Raised when the Groq API cannot be reached."""

class GroqRateLimitError(RuntimeError):
    """Raised when both models are exhausted on rate limits."""

class EvaluationParseError(ValueError):
    """Raised when the model response cannot be parsed into a valid EvaluationResult."""


# ---------------------------------------------------------------------------
# Groq API client (same pattern as question_gen.py — no shared module yet)
# ---------------------------------------------------------------------------

def _call_groq(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    timeout: float = 30.0,
) -> str:
    """Single synchronous POST to Groq chat-completions. Returns raw content."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "temperature": 0.2,   # low — we want consistent, calibrated scores
        "max_tokens":  400,   # JSON object is small; plenty of headroom
    }
    with httpx.Client(timeout=timeout) as client:
        response = client.post(GROQ_API_URL, headers=headers, json=payload)
        response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _call_groq_with_fallback(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
) -> tuple[str, str]:
    """
    Try PRIMARY_MODEL; fall back to FALLBACK_MODEL on HTTP 429.
    Returns (raw_content, model_name_used).
    """
    models = [PRIMARY_MODEL, FALLBACK_MODEL]
    last_error: Optional[Exception] = None

    for model_idx, model in enumerate(models):
        for attempt in range(MAX_RETRIES):
            try:
                logger.info("Groq eval call: model=%s attempt=%d", model, attempt + 1)
                content = _call_groq(system_prompt, user_prompt, model, api_key)
                return content, model

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    delay = RETRY_BASE_DELAY_SEC * (2 ** attempt)
                    logger.warning(
                        "Rate limited on %s (attempt %d/%d). Sleeping %.1fs…",
                        model, attempt + 1, MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    last_error = exc
                else:
                    raise

            except httpx.RequestError as exc:
                raise GroqUnavailableError(f"Groq API unreachable: {exc}") from exc

        if model_idx == 0:
            logger.warning(
                "Primary model %s exhausted. Switching to fallback %s.",
                PRIMARY_MODEL, FALLBACK_MODEL,
            )

    raise GroqRateLimitError(
        f"Both {PRIMARY_MODEL} and {FALLBACK_MODEL} are rate-limited after "
        f"{MAX_RETRIES} attempts each. Try again later."
    ) from last_error


# ---------------------------------------------------------------------------
# Response parsing & validation
# ---------------------------------------------------------------------------

def _strip_markdown_fences(text: str) -> str:
    """Remove ```json … ``` or ``` … ``` wrappers the model may add."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    if text.startswith("`") and text.endswith("`"):
        text = text[1:-1]
    return text.strip()


def _find_json_object(text: str) -> str:
    """
    Extract the first complete { … } span from text.

    Handles models that emit a preamble sentence before the JSON object
    despite being explicitly told not to. We track brace depth to find
    the exact closing brace of the top-level object, which is more robust
    than a simple rfind('}') when justification text contains braces.
    """
    start = text.find("{")
    if start == -1:
        raise EvaluationParseError(
            f"No JSON object found in model response.\nRaw:\n{text}"
        )
    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise EvaluationParseError(
        f"Unbalanced braces in model response.\nRaw:\n{text}"
    )


def _derive_flag(score: int) -> Flag:
    """Compute the correct flag from a score, independent of model output."""
    if score >= STRONG_THRESHOLD:
        return "strong"
    if score <= WEAK_THRESHOLD:
        return "weak"
    return "neutral"


_VALID_FLAGS: set[str] = {"strong", "neutral", "weak"}


def _parse_evaluation(raw_response: str, question: str, answer: str, model_used: str) -> EvaluationResult:
    """
    Parse the model's raw JSON string into a validated EvaluationResult.

    Safe-default strategy:
      - If a key is missing or its value has the wrong type, we substitute
        a safe default rather than crashing — the evaluator must never block
        the chatbot flow due to a malformed LLM response.
      - The "flag" field is always recomputed from the parsed score so that
        even if the model returns a mismatched flag, the delivered result
        is internally consistent.
      - "score" is clamped to [0, 10] in case the model returns 11 or -1.
      - "keywords_detected" is filtered to strings-only to handle mixed lists.

    This approach prioritises system resilience over strict rejection, which
    is appropriate for a prototype where the human recruiter sees the full
    result and can judge quality themselves.
    """
    cleaned  = _strip_markdown_fences(raw_response)
    json_str = _find_json_object(cleaned)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise EvaluationParseError(
            f"JSON decode error: {exc}\nCleaned response:\n{json_str}"
        ) from exc

    if not isinstance(data, dict):
        raise EvaluationParseError(
            f"Expected a JSON object (dict), got {type(data).__name__}."
        )

    # --- score ---
    raw_score = data.get("score", 0)
    try:
        score = int(raw_score)
    except (TypeError, ValueError):
        logger.warning("Invalid score value %r; defaulting to 0.", raw_score)
        score = 0
    score = max(0, min(10, score))   # clamp

    # --- justification ---
    justification = data.get("justification", "")
    if not isinstance(justification, str) or not justification.strip():
        justification = f"No justification provided by the model (score: {score})."
    justification = justification.strip()

    # --- keywords_detected ---
    raw_keywords = data.get("keywords_detected", [])
    if isinstance(raw_keywords, list):
        keywords = [str(k).strip() for k in raw_keywords if k and str(k).strip()]
    else:
        logger.warning("keywords_detected is not a list (%r); defaulting to [].", raw_keywords)
        keywords = []

    # --- flag (always recomputed from score for consistency) ---
    raw_flag = data.get("flag", "")
    derived_flag = _derive_flag(score)
    if raw_flag not in _VALID_FLAGS:
        logger.warning("Invalid flag %r from model; overriding with %r.", raw_flag, derived_flag)
    elif raw_flag != derived_flag:
        logger.warning(
            "Model flag %r inconsistent with score %d; overriding with %r.",
            raw_flag, score, derived_flag,
        )
    flag: Flag = derived_flag

    return EvaluationResult(
        question=question,
        answer=answer,
        score=score,
        justification=justification,
        keywords_detected=keywords,
        flag=flag,
        model_used=model_used,
        raw_response=raw_response,
    )


# ---------------------------------------------------------------------------
# User prompt builder
# ---------------------------------------------------------------------------

def _build_user_prompt(
    question: str,
    answer: str,
    job_description: str,
) -> str:
    """
    Format the evaluation request as a clearly labelled user message.

    Labelling each section explicitly (QUESTION / ANSWER / JOB CONTEXT)
    prevents the model from confusing which text it is evaluating.
    We truncate the job description to 800 characters to keep total prompt
    tokens low — the full JD is not needed for per-answer scoring, just
    enough to establish the role's domain and seniority level.
    """
    jd_snippet = job_description.strip()[:800]
    if len(job_description.strip()) > 800:
        jd_snippet += " [truncated]"

    return f"""\
=== QUESTION ===
{question.strip()}

=== CANDIDATE ANSWER ===
{answer.strip() if answer.strip() else "[No answer provided]"}

=== JOB CONTEXT ===
{jd_snippet}

Evaluate the answer now. Return only the raw JSON object.\
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_answer(
    question: str,
    answer: str,
    job_description: str,
    api_key: Optional[str] = None,
) -> EvaluationResult:
    """
    Evaluate a single candidate answer using Groq.

    Parameters
    ----------
    question        : The interview question that was asked.
    answer          : The candidate's verbatim response.
    job_description : Job description text used to calibrate relevance.
    api_key         : Groq API key. Falls back to GROQ_API_KEY env var.

    Returns
    -------
    EvaluationResult with score, justification, keywords, and flag.

    Raises
    ------
    EnvironmentError      : No API key found.
    GroqUnavailableError  : API unreachable.
    GroqRateLimitError    : Both models exhausted.
    EvaluationParseError  : Response cannot be parsed (after safe-default fallback).
    """
    resolved_key = api_key or os.getenv("GROQ_API_KEY")
    if not resolved_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to your .env file or pass it explicitly."
        )

    # Handle blank answers gracefully without wasting an API call
    if not answer or not answer.strip():
        logger.info("Empty answer detected for question; returning zero score without API call.")
        return EvaluationResult(
            question=question,
            answer=answer,
            score=0,
            justification="Candidate provided no answer.",
            keywords_detected=[],
            flag="weak",
            model_used="none (empty answer shortcut)",
        )

    user_prompt = _build_user_prompt(question, answer, job_description)

    raw_response, model_used = _call_groq_with_fallback(
        SYSTEM_PROMPT, user_prompt, resolved_key
    )
    logger.info("Evaluation response received from model: %s", model_used)

    return _parse_evaluation(raw_response, question, answer, model_used)


def evaluate_all_answers(
    qa_pairs: list[tuple[str, str]],
    job_description: str,
    api_key: Optional[str] = None,
) -> list[EvaluationResult]:
    """
    Evaluate a complete list of (question, answer) pairs for one candidate.

    Returns results in the same order as the input list.
    Individual evaluation failures raise immediately — callers should wrap
    in try/except if partial results are acceptable.
    """
    return [
        evaluate_answer(question, answer, job_description, api_key)
        for question, answer in qa_pairs
    ]


def average_score(results: list[EvaluationResult]) -> float:
    """Compute the mean score across a list of EvaluationResults."""
    if not results:
        return 0.0
    return sum(r.score for r in results) / len(results)


def summary_flag(results: list[EvaluationResult]) -> Flag:
    """
    Derive an overall flag for a candidate from their full result set.

    Logic: majority rules among the per-answer flags.
    Ties between strong and weak resolve to neutral.
    """
    if not results:
        return "neutral"
    counts = {"strong": 0, "neutral": 0, "weak": 0}
    for r in results:
        counts[r.flag] += 1
    return max(counts, key=lambda k: counts[k])  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    sample_jd = """
    Senior Machine Learning Engineer. Requirements: Python, PyTorch, MLOps,
    AWS deployment, experience with LLMs and RAG pipelines, 5+ years experience.
    """

    test_cases = [
        (
            "Describe a time you deployed a machine learning model to production "
            "and the challenges you faced.",
            "I deployed a PyTorch-based NLP model on AWS SageMaker for a fintech client. "
            "The main challenge was latency — inference was too slow for real-time use. "
            "I switched to TorchScript and reduced P95 latency from 320ms to 85ms, "
            "which met the SLA. I also set up blue-green deployments to avoid downtime.",
        ),
        (
            "How do you approach debugging a model that performs well offline "
            "but degrades in production?",
            "I usually check the data and look at logs.",
        ),
        (
            "Tell me about a gap in your experience you are actively working to fill.",
            "",   # blank answer edge case
        ),
    ]

    print("answer_eval.py — smoke test")
    print("=" * 60)

    try:
        for i, (q, a) in enumerate(test_cases, 1):
            print(f"\n--- Test {i} ---")
            print(f"Q: {q[:80]}…" if len(q) > 80 else f"Q: {q}")
            print(f"A: {a[:80] if a else '[blank]'}")
            result = evaluate_answer(q, a, sample_jd)
            print(f"Score          : {result.score}/10")
            print(f"Flag           : {result.flag}")
            print(f"Justification  : {result.justification}")
            print(f"Keywords       : {result.keywords_detected}")
            print(f"Model          : {result.model_used}")

    except EnvironmentError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)
    except (GroqUnavailableError, GroqRateLimitError) as e:
        print(f"[GROQ ERROR] {e}")
        sys.exit(1)
