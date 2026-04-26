"""
question_gen.py — Stage 2: Personalized Interview Question Generation

Responsibilities:
  1. Accept a candidate's ExtractedAttributes (from cv_filter.py) and
     a job description string.
  2. Build a structured prompt that instructs Groq to generate personalized,
     open-ended interview questions following strict composition rules.
  3. Call the Groq API with automatic fallback on rate-limit errors.
  4. Parse and validate the JSON response, stripping markdown fences if
     the model disobeys formatting instructions.
  5. Return a validated QuestionSet dataclass ready for the chatbot loop.

IMPORTANT: CV text is never sent to Groq. Only structured attributes
           (skills list, degree, years of experience, job titles) are
           included in the prompt. Raw CV text stays local per spec.
"""

from __future__ import annotations

import json
import os
import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import httpx
from dotenv import load_dotenv

# Load GROQ_API_KEY from .env file if present
load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

PRIMARY_MODEL   = "llama-3.3-70b-versatile"
FALLBACK_MODEL  = "llama3-8b-8192"

# Retry config for rate-limit (HTTP 429) responses
MAX_RETRIES          = 3
RETRY_BASE_DELAY_SEC = 5.0   # seconds; doubles each attempt

# Minimum question-composition requirements (mirrors spec)
MIN_SKILL_QUESTIONS       = 2
MIN_GAP_QUESTIONS         = 1
MIN_MOTIVATIONAL_QUESTIONS = 1
MIN_TOTAL_QUESTIONS       = MIN_SKILL_QUESTIONS + MIN_GAP_QUESTIONS + MIN_MOTIVATIONAL_QUESTIONS

# ---------------------------------------------------------------------------
# The system prompt — design explained in module docstring below
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional HR interviewer conducting a structured pre-screening \
interview. Your task is to generate personalised, open-ended interview \
questions for a specific candidate based only on the structured CV summary \
and job description you are given.

STRICT RULES — follow every rule exactly or the output will be rejected:

1. Return ONLY a raw JSON array of strings. No preamble, no explanation, \
no markdown, no code fences, no trailing text. The very first character of \
your response must be '[' and the very last must be ']'.

2. Every question must be open-ended. Never write a yes/no question. \
Begin questions with words like "Describe", "Tell me", "How", "What", \
"Walk me through", "Can you explain", "Give me an example of".

3. Compose the array with exactly this structure:
   - The first {min_skill} questions must probe skills listed in the \
candidate's CV that are also relevant to the job. Make them specific \
to a skill the candidate actually claims to have.
   - The next {min_gap} question(s) must address a visible gap or mismatch \
between what the job requires and what is evident from the candidate's CV. \
Do not invent gaps; base them on what is clearly absent.
   - The next {min_motivational} question(s) must explore the candidate's \
motivation, career goals, or reasons for applying to this specific role.
   - Any additional questions may cover experience depth, teamwork, \
problem-solving, or other relevant topics.

4. Never invent or assume facts not present in the CV summary. If a skill \
appears in the job description but NOT in the CV summary, that is a gap — \
do not ask about it as if the candidate has it.

5. Each question must be self-contained and clearly worded. Do not number \
the questions inside the strings themselves.

6. Produce between {min_total} and 8 questions total.
"""

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class QuestionSet:
    """Validated set of interview questions for one candidate."""
    candidate_id: str
    questions: list[str]
    model_used: str                          # which Groq model actually responded
    skill_questions: list[str]  = field(default_factory=list)   # indices 0..1
    gap_questions: list[str]    = field(default_factory=list)   # index 2
    motivational_questions: list[str] = field(default_factory=list)  # index 3
    raw_response: str = ""                   # kept for debugging


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_user_prompt(
    candidate_id: str,
    skills: list[str],
    years_of_experience: float,
    highest_degree: Optional[str],
    job_titles: list[str],
    job_description: str,
) -> str:
    """
    Construct the user-turn prompt from structured CV attributes.

    Design choices:
    - We present CV data as a labelled summary, not raw text, for two reasons:
        a) Privacy/spec: raw CV text must never leave the local machine.
        b) Clarity: a structured summary focuses the model on the signal
           that matters for question generation and avoids distraction from
           formatting artefacts in the raw PDF extraction.
    - We explicitly label each field so the model can perform the
      skill ↔ JD alignment and gap detection tasks reliably.
    - We include the full job description so the model has both sides
      of the matching problem in a single context window.
    """
    skills_str      = ", ".join(skills) if skills else "not specified"
    titles_str      = ", ".join(job_titles) if job_titles else "not specified"
    degree_str      = highest_degree if highest_degree else "not specified"
    exp_str         = f"{years_of_experience:.1f} years"

    return f"""\
=== CANDIDATE SUMMARY (ID: {candidate_id}) ===
Detected skills:          {skills_str}
Years of experience:      {exp_str}
Highest degree:           {degree_str}
Previous job titles:      {titles_str}

=== JOB DESCRIPTION ===
{job_description.strip()}

Generate the interview questions now. Remember: raw JSON array only, \
first character '[', last character ']'.\
"""


# ---------------------------------------------------------------------------
# Groq API client
# ---------------------------------------------------------------------------

def _call_groq(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    timeout: float = 30.0,
) -> str:
    """
    Make a single synchronous call to the Groq chat-completions endpoint.

    Returns the raw assistant message content string.
    Raises httpx.HTTPStatusError on non-2xx responses.
    """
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
        "temperature": 0.7,   # enough creativity for varied questions, not wild
        "max_tokens":  800,   # 8 questions × ~80 tokens each, with headroom
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(GROQ_API_URL, headers=headers, json=payload)
        response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]


def _call_groq_with_fallback(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
) -> tuple[str, str]:
    """
    Try the primary model; fall back to the smaller model on HTTP 429.

    Returns (raw_content, model_name_used).

    Retry strategy:
      - On 429, wait RETRY_BASE_DELAY_SEC * 2^attempt seconds then retry.
      - After MAX_RETRIES on the primary model, switch to the fallback model
        and retry once more with the same back-off logic.
      - Any other HTTP error is re-raised immediately (not a rate-limit issue).

    Groq's free-tier rate limits are per-model, so switching models is
    genuinely useful — the fallback model has its own independent quota.
    """
    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]

    for model_index, model in enumerate(models_to_try):
        last_error: Optional[Exception] = None

        for attempt in range(MAX_RETRIES):
            try:
                logger.info("Groq call: model=%s attempt=%d", model, attempt + 1)
                content = _call_groq(system_prompt, user_prompt, model, api_key)
                return content, model

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    delay = RETRY_BASE_DELAY_SEC * (2 ** attempt)
                    logger.warning(
                        "Rate limited on %s (attempt %d/%d). "
                        "Retrying in %.1fs…",
                        model, attempt + 1, MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    last_error = exc
                else:
                    # Non-rate-limit HTTP error — don't retry
                    raise

            except httpx.RequestError as exc:
                # Network-level failure (DNS, timeout, connection refused)
                raise GroqUnavailableError(
                    f"Groq API is unreachable: {exc}"
                ) from exc

        # Exhausted retries on this model
        if model_index == 0:
            logger.warning(
                "Exhausted %d retries on primary model %s. "
                "Switching to fallback model %s.",
                MAX_RETRIES, PRIMARY_MODEL, FALLBACK_MODEL,
            )
        else:
            raise GroqRateLimitError(
                f"Both models ({PRIMARY_MODEL}, {FALLBACK_MODEL}) are rate-limited "
                f"after {MAX_RETRIES} attempts each. Try again later."
            ) from last_error

    # Should never reach here, but satisfies type checkers
    raise GroqUnavailableError("Unexpected exit from retry loop.")


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class GroqUnavailableError(RuntimeError):
    """Raised when the Groq API cannot be reached at all."""

class GroqRateLimitError(RuntimeError):
    """Raised when both models are exhausted on rate limits."""

class QuestionParseError(ValueError):
    """Raised when the model response cannot be parsed into a valid question list."""


# ---------------------------------------------------------------------------
# Response parsing & validation
# ---------------------------------------------------------------------------

def _strip_markdown_fences(text: str) -> str:
    """
    Remove markdown code fences that the model may add despite instructions.

    Handles common variants:
      ```json\n[...]\n```
      ```\n[...]\n```
      `[...]`

    We do NOT simply strip all backticks — that would corrupt question text
    that legitimately contains backtick-quoted code terms.
    """
    # Remove triple-backtick blocks (with optional language tag)
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    # Remove single-backtick wrapping on the whole response
    if text.startswith("`") and text.endswith("`"):
        text = text[1:-1]
    return text.strip()


def _find_json_array(text: str) -> str:
    """
    Locate the first '[' … ']' span in text, ignoring surrounding prose.

    This handles the case where the model emits a preamble sentence before
    the JSON, e.g. "Here are your questions:\n[...]".
    """
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise QuestionParseError(
            f"No JSON array found in model response. Raw response:\n{text}"
        )
    return text[start : end + 1]


def _parse_questions(raw_response: str) -> list[str]:
    """
    Parse and validate the model's raw response into a list of question strings.

    Validation checks:
      1. Must be parseable as JSON.
      2. Must be a list.
      3. Must contain at least MIN_TOTAL_QUESTIONS items.
      4. Every item must be a non-empty string.
      5. No item should look like a yes/no question (basic heuristic guard).
    """
    cleaned = _strip_markdown_fences(raw_response)
    json_str = _find_json_array(cleaned)

    try:
        questions = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise QuestionParseError(
            f"Model response is not valid JSON. Error: {exc}\n"
            f"Cleaned response:\n{json_str}"
        ) from exc

    if not isinstance(questions, list):
        raise QuestionParseError(
            f"Expected a JSON array, got {type(questions).__name__}."
        )

    # Filter out any non-string or empty entries (defensive)
    questions = [q.strip() for q in questions if isinstance(q, str) and q.strip()]

    if len(questions) < MIN_TOTAL_QUESTIONS:
        raise QuestionParseError(
            f"Model returned only {len(questions)} questions; "
            f"minimum required is {MIN_TOTAL_QUESTIONS}."
        )

    # Soft guard: warn if any question looks closed-ended
    closed_starters = re.compile(
        r"^\s*(do you|did you|have you|are you|is it|can you|will you|would you)",
        re.IGNORECASE,
    )
    for i, q in enumerate(questions):
        if closed_starters.match(q):
            logger.warning(
                "Question %d may be closed-ended: %r", i + 1, q
            )

    return questions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_questions(
    candidate_id: str,
    skills: list[str],
    years_of_experience: float,
    highest_degree: Optional[str],
    job_titles: list[str],
    job_description: str,
    api_key: Optional[str] = None,
) -> QuestionSet:
    """
    Generate a personalised QuestionSet for a single candidate.

    Parameters
    ----------
    candidate_id        : Human-readable ID (e.g. CV filename stem).
    skills              : Skills list from ExtractedAttributes.
    years_of_experience : Float years from ExtractedAttributes.
    highest_degree      : Degree label or None from ExtractedAttributes.
    job_titles          : Titles list from ExtractedAttributes.
    job_description     : Full job description text.
    api_key             : Groq API key. If None, reads GROQ_API_KEY from env.

    Returns
    -------
    QuestionSet with validated questions and metadata.

    Raises
    ------
    GroqUnavailableError  : If the API cannot be reached.
    GroqRateLimitError    : If both models are exhausted.
    QuestionParseError    : If the model output cannot be parsed/validated.
    EnvironmentError      : If no API key is found.
    """
    # Resolve API key
    resolved_key = api_key or os.getenv("GROQ_API_KEY")
    if not resolved_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to your .env file or pass it explicitly."
        )

    # Build prompts
    system = SYSTEM_PROMPT.format(
        min_skill=MIN_SKILL_QUESTIONS,
        min_gap=MIN_GAP_QUESTIONS,
        min_motivational=MIN_MOTIVATIONAL_QUESTIONS,
        min_total=MIN_TOTAL_QUESTIONS,
    )
    user = _build_user_prompt(
        candidate_id=candidate_id,
        skills=skills,
        years_of_experience=years_of_experience,
        highest_degree=highest_degree,
        job_titles=job_titles,
        job_description=job_description,
    )

    # Call Groq with fallback
    raw_response, model_used = _call_groq_with_fallback(system, user, resolved_key)
    logger.info("Response received from model: %s", model_used)

    # Parse and validate
    questions = _parse_questions(raw_response)

    # Slice into semantic buckets for downstream consumers (answer_eval, ranker)
    skill_qs        = questions[:MIN_SKILL_QUESTIONS]
    gap_qs          = questions[MIN_SKILL_QUESTIONS : MIN_SKILL_QUESTIONS + MIN_GAP_QUESTIONS]
    motivational_qs = questions[
        MIN_SKILL_QUESTIONS + MIN_GAP_QUESTIONS :
        MIN_SKILL_QUESTIONS + MIN_GAP_QUESTIONS + MIN_MOTIVATIONAL_QUESTIONS
    ]

    return QuestionSet(
        candidate_id=candidate_id,
        questions=questions,
        model_used=model_used,
        skill_questions=skill_qs,
        gap_questions=gap_qs,
        motivational_questions=motivational_qs,
        raw_response=raw_response,
    )


def generate_questions_from_attributes(
    candidate_id: str,
    attributes,           # cv_filter.ExtractedAttributes — avoid circular import
    job_description: str,
    api_key: Optional[str] = None,
) -> QuestionSet:
    """
    Convenience wrapper that accepts an ExtractedAttributes object directly.
    Use this when integrating with cv_filter.py in the FastAPI backend.
    """
    return generate_questions(
        candidate_id=candidate_id,
        skills=attributes.skills,
        years_of_experience=attributes.years_of_experience,
        highest_degree=attributes.highest_degree,
        job_titles=attributes.job_titles,
        job_description=job_description,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Smoke test (run directly — requires GROQ_API_KEY in environment)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    sample_skills = ["python", "machine learning", "nlp", "docker", "sql"]
    sample_jd = """
    We are hiring a Senior Machine Learning Engineer with 5+ years of experience.
    Required: Python, PyTorch or TensorFlow, MLOps, cloud deployment (AWS or GCP),
    strong communication skills, and experience with LLMs and RAG pipelines.
    A Master's degree in Computer Science or related field is preferred.
    """

    print("question_gen.py — smoke test")
    print("=" * 60)

    try:
        qset = generate_questions(
            candidate_id="jane_doe",
            skills=sample_skills,
            years_of_experience=6.0,
            highest_degree="master",
            job_titles=["Senior Data Scientist", "Data Scientist"],
            job_description=sample_jd,
        )
        print(f"Model used : {qset.model_used}")
        print(f"Total Qs   : {len(qset.questions)}\n")
        print("--- SKILL QUESTIONS ---")
        for q in qset.skill_questions:
            print(f"  • {q}")
        print("--- GAP QUESTIONS ---")
        for q in qset.gap_questions:
            print(f"  • {q}")
        print("--- MOTIVATIONAL QUESTIONS ---")
        for q in qset.motivational_questions:
            print(f"  • {q}")
        print("--- ALL QUESTIONS ---")
        for i, q in enumerate(qset.questions, 1):
            print(f"  {i}. {q}")

    except EnvironmentError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)
    except (GroqUnavailableError, GroqRateLimitError) as e:
        print(f"[GROQ ERROR] {e}")
        sys.exit(1)
    except QuestionParseError as e:
        print(f"[PARSE ERROR] {e}")
        sys.exit(1)
