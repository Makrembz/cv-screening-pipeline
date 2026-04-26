"""
main.py — FastAPI Backend: Recruitment Filtering System

Wires together:
  cv_filter.py    → PDF extraction, attribute parsing, CV scoring
  question_gen.py → Groq-powered personalised question generation
  answer_eval.py  → Groq-powered answer evaluation
  ranker.py       → Weighted final scoring and shortlist recommendation

All state is stored in two in-memory dicts — no database required.
The service is stateless across restarts (prototype scope).

# --------------------------------------------------------------------------
# .env.example
# --------------------------------------------------------------------------
# Copy this file to .env and fill in your key before running.
#
# GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
#
# Optional tuning (all have defaults if omitted):
# CV_WEIGHT=0.40
# CHATBOT_WEIGHT=0.60
# SHORTLIST_THRESHOLD=0.65
# MIN_YEARS_EXPERIENCE=0.0
# MIN_DEGREE=
# --------------------------------------------------------------------------

State flow:
  1. POST /upload-cv
       → extract_text_from_pdf()  [cv_filter]
       → extract_attributes()     [cv_filter]
       → filter_and_rank_cvs()    [cv_filter]  (single-candidate call)
       → stored in CANDIDATE_STORE[candidate_id]

  2. POST /start-session
       → guard: must have passed CV filter
       → generate_questions_from_attributes()  [question_gen]
       → stored in SESSION_STORE[candidate_id]

  3. POST /submit-answer  (called once per question)
       → guard: session must exist, question_index must be valid
       → evaluate_answer()  [answer_eval]
       → appended to SESSION_STORE[candidate_id]["evaluations"]

  4. GET /results
       → rank_from_results()  [ranker]
       → returns sorted RankedCandidate list with full breakdowns

  5. GET /health
       → static status response; reports active Groq model names
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── project modules ──────────────────────────────────────────────────────────
from cv_filter import (
    CandidateResult,
    CVScorer,
    ExtractedAttributes,
    ScoreBreakdown as CVScoreBreakdown,   # renamed to avoid clash with ranker.ScoreBreakdown
    extract_attributes,
    extract_text_from_pdf,
    passes_hard_filters,
    build_justification,
    WEIGHT_SKILLS,
    WEIGHT_EXPERIENCE,
    WEIGHT_DEGREE,
    WEIGHT_TITLES,
)
from question_gen import (
    QuestionSet,
    generate_questions_from_attributes,
    GroqUnavailableError as QGenUnavailable,
    GroqRateLimitError   as QGenRateLimit,
    QuestionParseError,
    PRIMARY_MODEL,
    FALLBACK_MODEL,
)
from answer_eval import (
    EvaluationResult,
    evaluate_answer,
    GroqUnavailableError as AEvalUnavailable,
    GroqRateLimitError   as AEvalRateLimit,
    EvaluationParseError,
)
from ranker import (
    RankedCandidate,
    ScoreBreakdown,
    rank_from_results,
    DEFAULT_CV_WEIGHT,
    DEFAULT_CHATBOT_WEIGHT,
    SHORTLIST_THRESHOLD,
)

# ── bootstrap ─────────────────────────────────────────────────────────────────
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ── environment / config ──────────────────────────────────────────────────────
GROQ_API_KEY         = os.getenv("GROQ_API_KEY", "")
CV_WEIGHT            = float(os.getenv("CV_WEIGHT",            DEFAULT_CV_WEIGHT))
CHATBOT_WEIGHT       = float(os.getenv("CHATBOT_WEIGHT",       DEFAULT_CHATBOT_WEIGHT))
SHORTLIST_THRESH     = float(os.getenv("SHORTLIST_THRESHOLD",  SHORTLIST_THRESHOLD))
MIN_YEARS_EXP        = float(os.getenv("MIN_YEARS_EXPERIENCE", "0.0"))
MIN_DEGREE: Optional[str] = os.getenv("MIN_DEGREE") or None   # empty string → None

if not GROQ_API_KEY:
    logger.warning(
        "GROQ_API_KEY is not set. /start-session and /submit-answer will fail. "
        "Add it to your .env file."
    )

# ── shared sentence-transformer scorer (loaded once at startup) ───────────────
logger.info("Loading sentence-transformer model…")
_CV_SCORER = CVScorer()
logger.info("Model ready.")

# ── in-memory state stores ────────────────────────────────────────────────────
#
# CANDIDATE_STORE: dict[candidate_id, CandidateResult]
#   Populated by POST /upload-cv.
#   Holds CV similarity score, extracted attributes, filter status.
#
# SESSION_STORE: dict[candidate_id, dict]
#   Populated by POST /start-session, extended by POST /submit-answer.
#   Structure:
#     {
#       "question_set":  QuestionSet,
#       "evaluations":   list[EvaluationResult],   # grows per /submit-answer call
#       "job_description": str,
#     }
#
CANDIDATE_STORE: dict[str, CandidateResult] = {}
SESSION_STORE:   dict[str, dict]            = {}

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Recruitment Filtering API",
    description=(
        "Two-stage candidate filtering: CV scoring (local NLP) "
        "followed by chatbot pre-screening (Groq LLM)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten to ["http://localhost:5500"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic response models ──────────────────────────────────────────────────

class CVScoreBreakdownOut(BaseModel):
    """Per-field sub-score breakdown returned by the upgraded cv_filter.py."""
    skills_raw:          float
    experience_raw:      float
    degree_raw:          float
    titles_raw:          float
    skills_weighted:     float
    experience_weighted: float
    degree_weighted:     float
    titles_weighted:     float
    final:               float
    weight_skills:       float = WEIGHT_SKILLS
    weight_experience:   float = WEIGHT_EXPERIENCE
    weight_degree:       float = WEIGHT_DEGREE
    weight_titles:       float = WEIGHT_TITLES


class AttributesOut(BaseModel):
    skills:              list[str]
    years_of_experience: float
    highest_degree:      Optional[str]
    job_titles:          list[str]
    score_breakdown:     Optional[CVScoreBreakdownOut] = None


class UploadCVResponse(BaseModel):
    candidate_id:        str
    passed_filters:      bool
    similarity_score:    float
    justification:       str
    attributes:          AttributesOut
    filter_failure_reason: Optional[str] = None


class StartSessionResponse(BaseModel):
    candidate_id: str
    questions:    list[str]
    model_used:   str
    total:        int


class SubmitAnswerResponse(BaseModel):
    candidate_id:      str
    question_index:    int
    question:          str
    score:             int
    flag:              str
    justification:     str
    keywords_detected: list[str]
    model_used:        str


class BreakdownOut(BaseModel):
    cv_similarity:       float
    cv_component:        float
    avg_chatbot_score:   float
    chatbot_normalized:  float
    chatbot_component:   float
    raw_score:           float
    weak_flag_count:     int
    strong_flag_count:   int
    penalty_applied:     float
    bonus_applied:       float
    adjusted_score:      float
    final_score:         float
    cv_weight_used:      float
    chatbot_weight_used: float
    chatbot_score_count: int


class RankedCandidateOut(BaseModel):
    rank:             int
    candidate_id:     str
    final_score:      float
    recommendation:   str
    summary:          str
    passed_cv_filter: bool
    breakdown:        BreakdownOut


class ResultsResponse(BaseModel):
    total_candidates:  int
    shortlisted:       int
    rejected:          int
    candidates:        list[RankedCandidateOut]


class HealthResponse(BaseModel):
    status:         str
    groq_key_set:   bool
    primary_model:  str
    fallback_model: str
    candidates_loaded: int
    sessions_active:   int


# ── helpers ───────────────────────────────────────────────────────────────────

def _cv_score_breakdown_to_out(bd) -> Optional[CVScoreBreakdownOut]:
    """Convert a cv_filter.ScoreBreakdown to its Pydantic output model."""
    if bd is None:
        return None
    return CVScoreBreakdownOut(
        skills_raw=bd.skills_raw,
        experience_raw=bd.experience_raw,
        degree_raw=bd.degree_raw,
        titles_raw=bd.titles_raw,
        skills_weighted=bd.skills_weighted,
        experience_weighted=bd.experience_weighted,
        degree_weighted=bd.degree_weighted,
        titles_weighted=bd.titles_weighted,
        final=bd.final,
    )


def _attrs_to_out(attrs: ExtractedAttributes) -> AttributesOut:
    return AttributesOut(
        skills=attrs.skills,
        years_of_experience=attrs.years_of_experience,
        highest_degree=attrs.highest_degree,
        job_titles=attrs.job_titles,
        score_breakdown=_cv_score_breakdown_to_out(attrs.score_breakdown),
    )


def _breakdown_to_out(bd: ScoreBreakdown) -> BreakdownOut:
    return BreakdownOut(
        cv_similarity       = bd.cv_similarity,
        cv_component        = bd.cv_component,
        avg_chatbot_score   = bd.avg_chatbot_score,
        chatbot_normalized  = bd.chatbot_normalized,
        chatbot_component   = bd.chatbot_component,
        raw_score           = bd.raw_score,
        weak_flag_count     = bd.weak_flag_count,
        strong_flag_count   = bd.strong_flag_count,
        penalty_applied     = bd.penalty_applied,
        bonus_applied       = bd.bonus_applied,
        adjusted_score      = bd.adjusted_score,
        final_score         = bd.final_score,
        cv_weight_used      = bd.cv_weight_used,
        chatbot_weight_used = bd.chatbot_weight_used,
        chatbot_score_count = bd.chatbot_score_count,
    )


def _require_api_key() -> str:
    """Return the API key or raise 503 if it is not configured."""
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "GROQ_API_KEY is not configured on this server. "
                "Add it to the .env file and restart."
            ),
        )
    return GROQ_API_KEY


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """
    Returns service status and configuration summary.
    Safe to call without authentication — no sensitive data is exposed.
    """
    return HealthResponse(
        status            = "ok",
        groq_key_set      = bool(GROQ_API_KEY),
        primary_model     = PRIMARY_MODEL,
        fallback_model    = FALLBACK_MODEL,
        candidates_loaded = len(CANDIDATE_STORE),
        sessions_active   = len(SESSION_STORE),
    )


@app.post("/upload-cv", response_model=UploadCVResponse, tags=["Stage 1 — CV Filter"])
async def upload_cv(
    file:            UploadFile = File(...,  description="Candidate CV as a PDF file"),
    job_description: str        = Form(...,  description="Full job description text"),
    candidate_id:    Optional[str] = Form(None, description="Optional custom ID; defaults to filename stem"),
) -> UploadCVResponse:
    """
    **Stage 1 — CV Upload & Scoring**

    Accepts a PDF CV and job description. Extracts text locally, parses
    attributes, applies hard filters, scores with sentence-transformers,
    stores the result, and returns the candidate's status.

    State written: `CANDIDATE_STORE[candidate_id]`

    The `candidate_id` defaults to the PDF filename (without `.pdf`).
    Supply a custom ID if the same file is uploaded multiple times or
    if you want deterministic IDs from your frontend.
    """
    # Resolve candidate ID
    file_stem  = (file.filename or "candidate").removesuffix(".pdf")
    cid        = (candidate_id or file_stem).strip().replace(" ", "_")

    if not cid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not determine a candidate_id. Supply one explicitly.",
        )

    # Read and validate the uploaded file
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Expected a PDF file; received content-type '{file.content_type}'.",
        )

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # Write to a temp location pdfplumber can open
    import tempfile, pathlib
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = pathlib.Path(tmp.name)

    try:
        raw_text = extract_text_from_pdf(tmp_path)
    except Exception as exc:
        logger.exception("PDF extraction failed for %s", cid)
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not extract text from PDF: {exc}",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    if not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No text could be extracted from this PDF. "
                "It may be a scanned image — please use a text-based PDF."
            ),
        )

    # Parse attributes and apply hard filters
    attrs = extract_attributes(raw_text)
    passed, failure_reason = passes_hard_filters(attrs, MIN_YEARS_EXP, MIN_DEGREE)

    # Score with weighted sub-scores only if passed
    if passed:
        score, breakdown = _CV_SCORER.score_with_breakdown(attrs, job_description)
        attrs.score_breakdown = breakdown
    else:
        score = 0.0

    justification = build_justification(cid, attrs, score, passed, failure_reason)

    result = CandidateResult(
        candidate_id          = cid,
        passed_filters        = passed,
        similarity_score      = score,
        justification         = justification,
        attributes            = attrs,
        filter_failure_reason = failure_reason,
    )

    CANDIDATE_STORE[cid] = result
    logger.info("Stored CV result for %s | passed=%s | score=%.4f", cid, passed, score)

    return UploadCVResponse(
        candidate_id          = cid,
        passed_filters        = passed,
        similarity_score      = round(score, 4),
        justification         = justification,
        attributes            = _attrs_to_out(attrs),
        filter_failure_reason = failure_reason,
    )


@app.post("/start-session", response_model=StartSessionResponse, tags=["Stage 2 — Chatbot"])
def start_session(
    candidate_id:    str = Form(..., description="Candidate ID returned by /upload-cv"),
    job_description: str = Form(..., description="Full job description text"),
) -> StartSessionResponse:
    """
    **Stage 2 — Generate Interview Questions**

    Looks up the candidate's CV result, generates personalised questions
    via Groq, and stores the session.  The candidate must have passed the
    CV filter; otherwise a `403` is returned.

    State read:    `CANDIDATE_STORE[candidate_id]`
    State written: `SESSION_STORE[candidate_id]`
    """
    api_key = _require_api_key()

    # Guard: candidate must exist
    cv_result = CANDIDATE_STORE.get(candidate_id)
    if cv_result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No CV found for candidate '{candidate_id}'. Upload a CV first.",
        )

    # Guard: candidate must have passed Stage 1
    if not cv_result.passed_filters:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Candidate '{candidate_id}' did not pass the CV filter and "
                f"cannot proceed to the chatbot stage. "
                f"Reason: {cv_result.filter_failure_reason}"
            ),
        )

    # Generate questions via Groq
    try:
        qset: QuestionSet = generate_questions_from_attributes(
            candidate_id    = candidate_id,
            attributes      = cv_result.attributes,
            job_description = job_description,
            api_key         = api_key,
        )
    except (QGenUnavailable, AEvalUnavailable) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Groq API is unreachable: {exc}",
        )
    except (QGenRateLimit, AEvalRateLimit) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Groq rate limit exhausted on both models: {exc}",
        )
    except QuestionParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not parse Groq response into valid questions: {exc}",
        )

    SESSION_STORE[candidate_id] = {
        "question_set":   qset,
        "evaluations":    [],
        "job_description": job_description,
    }
    logger.info(
        "Session created for %s | %d questions | model=%s",
        candidate_id, len(qset.questions), qset.model_used,
    )

    return StartSessionResponse(
        candidate_id = candidate_id,
        questions    = qset.questions,
        model_used   = qset.model_used,
        total        = len(qset.questions),
    )


@app.post("/submit-answer", response_model=SubmitAnswerResponse, tags=["Stage 2 — Chatbot"])
def submit_answer(
    candidate_id:    str = Form(..., description="Candidate ID"),
    question_index:  int = Form(..., description="0-based index of the question being answered"),
    answer:          str = Form(..., description="Candidate's answer text"),
    job_description: str = Form(..., description="Job description for context"),
) -> SubmitAnswerResponse:
    """
    **Stage 2 — Submit and Evaluate One Answer**

    Evaluates the candidate's answer to a specific question using Groq,
    stores the EvaluationResult, and returns the score and flag.

    Answers can be submitted in any order and may be resubmitted —
    each call appends a new EvaluationResult. The `/results` endpoint
    uses all stored evaluations.

    State read:    `SESSION_STORE[candidate_id]`
    State written: `SESSION_STORE[candidate_id]["evaluations"]` (append)
    """
    api_key = _require_api_key()

    # Guard: session must exist
    session = SESSION_STORE.get(candidate_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No active session for candidate '{candidate_id}'. "
                "Call /start-session first."
            ),
        )

    qset: QuestionSet = session["question_set"]

    # Guard: question index must be valid
    if question_index < 0 or question_index >= len(qset.questions):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"question_index {question_index} is out of range. "
                f"Valid range: 0 – {len(qset.questions) - 1}."
            ),
        )

    question = qset.questions[question_index]

    # Evaluate the answer
    try:
        eval_result: EvaluationResult = evaluate_answer(
            question        = question,
            answer          = answer,
            job_description = job_description,
            api_key         = api_key,
        )
    except (AEvalUnavailable, QGenUnavailable) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Groq API is unreachable: {exc}",
        )
    except (AEvalRateLimit, QGenRateLimit) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Groq rate limit exhausted on both models: {exc}",
        )
    except EvaluationParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not parse Groq evaluation response: {exc}",
        )

    session["evaluations"].append(eval_result)
    logger.info(
        "Answer evaluated for %s | Q%d | score=%d | flag=%s",
        candidate_id, question_index, eval_result.score, eval_result.flag,
    )

    return SubmitAnswerResponse(
        candidate_id      = candidate_id,
        question_index    = question_index,
        question          = question,
        score             = eval_result.score,
        flag              = eval_result.flag,
        justification     = eval_result.justification,
        keywords_detected = eval_result.keywords_detected,
        model_used        = eval_result.model_used,
    )


@app.get("/results", response_model=ResultsResponse, tags=["Ranking"])
def get_results(
    cv_weight:           float = CV_WEIGHT,
    chatbot_weight:      float = CHATBOT_WEIGHT,
    shortlist_threshold: float = SHORTLIST_THRESH,
) -> ResultsResponse:
    """
    **Final Ranking — Shortlist**

    Runs the ranker over all stored candidates (both Stage 1 only and
    Stage 1 + Stage 2) and returns a sorted shortlist.

    Accepts optional query parameters to override the default weights
    and threshold at call time — useful for live recruiter tuning.

    Candidates with no chatbot evaluations are included but will score
    lower than equivalently-CVed candidates who completed Stage 2.

    State read: `CANDIDATE_STORE` (all) + `SESSION_STORE` (where available)
    State written: none
    """
    if not CANDIDATE_STORE:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No candidates have been uploaded yet.",
        )

    # Build the eval_results_map: candidate_id → list[EvaluationResult]
    eval_map: dict[str, list[EvaluationResult]] = {
        cid: session["evaluations"]
        for cid, session in SESSION_STORE.items()
    }

    ranked: list[RankedCandidate] = rank_from_results(
        cv_results          = list(CANDIDATE_STORE.values()),
        eval_results_map    = eval_map,
        cv_weight           = cv_weight,
        chatbot_weight      = chatbot_weight,
        shortlist_threshold = shortlist_threshold,
    )

    shortlisted = sum(1 for r in ranked if r.recommendation == "shortlist")

    candidates_out = [
        RankedCandidateOut(
            rank             = rc.rank,
            candidate_id     = rc.candidate_id,
            final_score      = rc.final_score,
            recommendation   = rc.recommendation,
            summary          = rc.summary,
            passed_cv_filter = rc.passed_cv_filter,
            breakdown        = _breakdown_to_out(rc.breakdown),
        )
        for rc in ranked
    ]

    return ResultsResponse(
        total_candidates = len(ranked),
        shortlisted      = shortlisted,
        rejected         = len(ranked) - shortlisted,
        candidates       = candidates_out,
    )


# ── dev entrypoint ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
