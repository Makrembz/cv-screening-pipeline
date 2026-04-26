"""
cv_filter.py — Stage 1: CV Extraction, Filtering, and Scoring  (v2 — spaCy NER)

Responsibilities:
  1. Extract raw text from PDF CVs using pdfplumber.
  2. Parse structured attributes using spaCy en_core_web_md:
       skills          — noun chunks matched against a domain vocabulary,
                         with semantic similarity fallback via the md vectors
       years_of_exp    — cardinal entities near temporal context + date-range regex
       degree level    — entity (ORG/PERSON labels near education keywords) +
                         keyword scan over DEGREE_KEYWORDS
       job titles      — noun chunks adjacent to ORG entities and GPE markers
  3. Apply hard filters (minimum years of experience, minimum degree level).
  4. Score CVs with a weighted sub-score breakdown:
         skills_score      x 0.45
         experience_score  x 0.30
         degree_score      x 0.15
         titles_score      x 0.10
     Each sub-score is derived from cosine similarity between the
     candidate's extracted field text and the matching fragment of the
     job description, computed via sentence-transformers.
  5. Return CandidateResult objects with .score_breakdown for auditability.
     All public names imported by main.py are preserved exactly.

No external APIs. Everything runs locally.
"""

from __future__ import annotations

import re
import math
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber
import spacy
from sentence_transformers import SentenceTransformer, util

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# spaCy model
# ---------------------------------------------------------------------------

try:
    _NLP = spacy.load("en_core_web_md")
except OSError:
    raise RuntimeError(
        "spaCy model 'en_core_web_md' not found. "
        "Run:  python -m spacy download en_core_web_md"
    )

_DISABLED = ["lemmatizer"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEGREE_HIERARCHY: list[str] = [
    "high school",
    "associate",
    "bachelor",
    "master",
    "mba",
    "phd",
    "doctorate",
]

DEGREE_KEYWORDS: dict[str, list[str]] = {
    "high school":  ["high school", "secondary school", "ged", "a-level", "baccalaureate"],
    "associate":    ["associate", "a.s.", "a.a.", "associate's"],
    "bachelor":     ["bachelor", "b.s.", "b.a.", "bsc", "ba ", "undergraduate", "licence"],
    "master":       ["master", "m.s.", "m.a.", "msc", "m.eng", "postgraduate", "graduate degree"],
    "mba":          ["mba", "master of business"],
    "phd":          ["phd", "ph.d", "doctorate", "doctoral", "d.phil"],
    "doctorate":    ["phd", "ph.d", "doctorate", "doctoral", "d.phil"],
}

SKILLS_VOCABULARY: list[str] = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "kotlin", "swift", "scala", "r", "matlab", "sql", "bash", "php", "ruby",
    "react", "angular", "vue", "django", "flask", "fastapi", "spring",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "keras",
    "node.js", "express", "next.js",
    "machine learning", "deep learning", "nlp", "computer vision",
    "data analysis", "data science", "big data", "statistics",
    "transformer", "bert", "llm", "rag", "fine-tuning",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd",
    "git", "linux", "devops", "mlops",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "sqlite",
    "cassandra", "snowflake", "bigquery",
    "leadership", "communication", "teamwork", "project management",
    "agile", "scrum", "problem solving", "critical thinking",
]

_SKILLS_EXACT: set[str] = {s.lower() for s in SKILLS_VOCABULARY}
_SKILLS_SINGLE_WORD: list[str] = [s for s in SKILLS_VOCABULARY if " " not in s]

_EDU_TRIGGERS: frozenset[str] = frozenset({
    "education", "academic", "qualification", "degree", "university",
    "college", "institute", "school", "faculty",
})

_TITLE_FRAGMENTS: list[str] = [
    "engineer", "scientist", "analyst", "developer", "architect",
    "manager", "director", "lead", "head", "officer", "consultant",
    "researcher", "specialist", "coordinator", "principal", "associate",
    "intern", "cto", "ceo", "vp", "vice president",
]

WEIGHT_SKILLS:      float = 0.45
WEIGHT_EXPERIENCE:  float = 0.30
WEIGHT_DEGREE:      float = 0.15
WEIGHT_TITLES:      float = 0.10

_MODEL_NAME = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ScoreBreakdown:
    """Per-field sub-scores and their weighted contributions."""
    skills_raw:          float = 0.0
    experience_raw:      float = 0.0
    degree_raw:          float = 0.0
    titles_raw:          float = 0.0
    skills_weighted:     float = 0.0
    experience_weighted: float = 0.0
    degree_weighted:     float = 0.0
    titles_weighted:     float = 0.0
    final:               float = 0.0


@dataclass
class ExtractedAttributes:
    """Structured attributes parsed from a single CV."""
    skills:              list[str]             = field(default_factory=list)
    years_of_experience: float                 = 0.0
    highest_degree:      Optional[str]         = None
    job_titles:          list[str]             = field(default_factory=list)
    raw_text:            str                   = ""
    score_breakdown:     Optional[ScoreBreakdown] = None


@dataclass
class CandidateResult:
    """Complete result for one candidate after filtering and scoring."""
    candidate_id:          str
    passed_filters:        bool
    similarity_score:      float
    justification:         str
    attributes:            ExtractedAttributes
    filter_failure_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# PDF extraction (unchanged from v1)
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str | Path) -> str:
    pdf_path = Path(pdf_path)
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# spaCy extraction helpers
# ---------------------------------------------------------------------------

def _spacy_doc(text: str):
    with _NLP.select_pipes(disable=_DISABLED):
        return _NLP(text)


def _extract_skills_spacy(doc) -> list[str]:
    """
    Noun-chunk + vocabulary matching with vector-similarity fallback.

    Pass 1: substring scan over raw text for exact vocabulary entries
            (handles comma-separated lists pdfplumber extracts as flat strings).
    Pass 2: for each noun chunk not caught by pass 1, compare the chunk's
            word vector to each single-word skill vector. Threshold 0.82
            catches cased/inflected forms ('PyTorch' -> 'pytorch') without
            false positives on generic words.
    """
    found: set[str] = set()
    lower_text = doc.text.lower()

    # Pass 1: fast substring scan
    for skill in SKILLS_VOCABULARY:
        if skill in lower_text:
            found.add(skill)

    # Pass 2: vector similarity for single-token noun chunks
    for chunk in doc.noun_chunks:
        chunk_lower = chunk.text.lower().strip()
        if chunk_lower in _SKILLS_EXACT:
            found.add(chunk_lower)
            continue
        if len(chunk) == 1 and chunk[0].has_vector:
            token = chunk[0]
            for skill in _SKILLS_SINGLE_WORD:
                skill_token = _NLP.vocab[skill]
                if skill_token.has_vector and token.similarity(skill_token) >= 0.82:
                    found.add(skill)

    return sorted(found)


def _extract_years_of_experience_spacy(doc) -> float:
    """
    CARDINAL entities near 'year' + experience context,
    supplemented by regex phrase and date-range patterns.
    Returns the maximum of all estimates (candidate-friendly).
    """
    text    = doc.text
    lower   = text.lower()
    estimates: list[float] = []

    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    }
    exp_context = {"experience", "professional", "industry", "working", "career"}

    for ent in doc.ents:
        if ent.label_ != "CARDINAL":
            continue
        raw = ent.text.strip().lower().rstrip("+")
        try:
            value = float(raw)
        except ValueError:
            value = float(word_to_num.get(raw, 0))
        if value <= 0 or value > 50:
            continue
        window = doc[max(0, ent.start - 3): min(len(doc), ent.end + 6)]
        if "year" not in window.text.lower():
            continue
        sent = ent.sent.text.lower() if ent.sent else window.text.lower()
        if any(ctx in sent for ctx in exp_context):
            estimates.append(value)

    # Pattern A: digit phrases
    for pat in [
        r"(\d+)\s*\+?\s*years?\s+of\s+(?:professional\s+)?experience",
        r"(\d+)\s*\+?\s*years?\s+(?:professional\s+)?experience",
        r"experience\s+of\s+(\d+)\s*\+?\s*years?",
        r"over\s+(\d+)\s+years?",
    ]:
        for m in re.finditer(pat, lower):
            estimates.append(float(m.group(1)))

    # Pattern B: date ranges
    range_pat = re.compile(
        r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?\s*)"
        r"((?:19|20)\d{2})\s*[-\u2013\u2014to]+\s*"
        r"((?:19|20)\d{2}|present|current|now|ongoing)",
        re.IGNORECASE,
    )
    current_year = 2025
    intervals: list[tuple[int, int]] = []
    for m in range_pat.finditer(text):
        s = int(m.group(2))
        e_raw = m.group(3).lower().strip()
        e = current_year if e_raw in {"present", "current", "now", "ongoing"} else int(e_raw)
        if 1970 <= s <= current_year and s <= e <= current_year + 1:
            intervals.append((s, e))
    if intervals:
        intervals.sort()
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        estimates.append(float(sum(e - s for s, e in merged)))

    return max(estimates) if estimates else 0.0


def _extract_highest_degree_spacy(doc) -> Optional[str]:
    """
    Keyword scan (Signal 1) + ORG entity near education trigger (Signal 2).
    Returns highest level found in DEGREE_HIERARCHY.
    """
    lower = doc.text.lower()

    # Signal 1: fast keyword scan
    for degree in reversed(DEGREE_HIERARCHY):
        for kw in DEGREE_KEYWORDS[degree]:
            if kw in lower:
                return degree

    # Signal 2: ORG entity near education context
    for ent in doc.ents:
        if ent.label_ not in ("ORG", "GPE", "FAC"):
            continue
        window = doc[max(0, ent.start - 15): min(len(doc), ent.end + 15)]
        if not any(t in window.text.lower() for t in _EDU_TRIGGERS):
            continue
        sent_lower = ent.sent.text.lower() if ent.sent else window.text.lower()
        for degree in reversed(DEGREE_HIERARCHY):
            for kw in DEGREE_KEYWORDS[degree]:
                if kw in sent_lower:
                    return degree

    return None


def _extract_job_titles_spacy(doc) -> list[str]:
    """
    Three-pass title extraction:
      1. Noun chunks containing a title fragment, near an ORG entity.
      2. Trigger-word regex ('Position: ...').
      3. Direct compound-role substring scan.
    """
    titles: set[str] = set()

    # Pass 1: ORG-adjacent noun chunks
    for chunk in doc.noun_chunks:
        if not any(frag in chunk.text.lower() for frag in _TITLE_FRAGMENTS):
            continue
        sent = chunk.sent
        sent_ents = [e for e in sent.ents if e.label_ in ("ORG", "GPE")]
        sent_lower = sent.text.lower()
        if sent_ents or any(
            kw in sent_lower for kw in ("present", "current", "|", "\u2013", "\u2014")
        ):
            titles.add(chunk.text.strip())

    # Pass 2: trigger patterns
    for m in re.finditer(
        r"(?:position|title|role|job\s+title)\s*[:\-]\s*([A-Z][^\n,|]{3,50})",
        doc.text, re.IGNORECASE,
    ):
        titles.add(m.group(1).strip())

    # Pass 3: compound role scan
    lower = doc.text.lower()
    for role in [
        "machine learning engineer", "data scientist", "data analyst",
        "software engineer", "backend developer", "frontend developer",
        "full-stack developer", "devops engineer", "ml engineer",
        "ai engineer", "research scientist", "nlp engineer",
        "solutions architect", "cloud architect", "engineering manager",
        "product manager", "tech lead", "principal engineer",
    ]:
        if role in lower:
            idx = lower.index(role)
            titles.add(doc.text[idx: idx + len(role)])

    return sorted(titles)


def extract_attributes(text: str) -> ExtractedAttributes:
    """Parse all structured attributes from raw CV text using spaCy."""
    doc = _spacy_doc(text)
    return ExtractedAttributes(
        skills              = _extract_skills_spacy(doc),
        years_of_experience = _extract_years_of_experience_spacy(doc),
        highest_degree      = _extract_highest_degree_spacy(doc),
        job_titles          = _extract_job_titles_spacy(doc),
        raw_text            = text,
        score_breakdown     = None,
    )


# ---------------------------------------------------------------------------
# Hard filters (unchanged from v1)
# ---------------------------------------------------------------------------

def _degree_index(degree: Optional[str]) -> int:
    if degree is None:
        return -1
    try:
        return DEGREE_HIERARCHY.index(degree)
    except ValueError:
        return -1


def passes_hard_filters(
    attrs: ExtractedAttributes,
    min_years_experience: float,
    min_degree: Optional[str],
) -> tuple[bool, Optional[str]]:
    if attrs.years_of_experience < min_years_experience:
        return (
            False,
            f"Requires {min_years_experience:.0f}+ years of experience; "
            f"detected only {attrs.years_of_experience:.1f}.",
        )
    if min_degree is not None:
        required_idx  = _degree_index(min_degree)
        candidate_idx = _degree_index(attrs.highest_degree)
        if candidate_idx < required_idx:
            detected_label = attrs.highest_degree or "no recognised degree"
            return (
                False,
                f"Requires at least a {min_degree} degree; "
                f"detected '{detected_label}'.",
            )
    return True, None


# ---------------------------------------------------------------------------
# Weighted sub-score CVScorer
# ---------------------------------------------------------------------------

class CVScorer:
    """
    Weighted composite scorer with per-field breakdown.

    Sub-score weights:  skills 0.45 | experience 0.30 | degree 0.15 | titles 0.10

    skills_raw:
      Cosine similarity between candidate's joined skill list and the
      skill-requirement fragment of the JD.  Semantic, not lexical.

    experience_raw:
      Linear normalisation against JD-stated requirement (min(years/req, 1.0)).
      Falls back to log-normalisation against 10-year ceiling when JD states
      no requirement.

    degree_raw:
      Stepped score:  no degree=0.0, below req=0.33, meets=0.67, exceeds=1.0.
      When JD states no requirement: smooth fraction of DEGREE_HIERARCHY length.

    titles_raw:
      Cosine similarity between candidate's job-title text and the role/
      responsibilities fragment of the JD.
    """

    def __init__(self, model_name: str = _MODEL_NAME):
        self._model = SentenceTransformer(model_name)

    # ── JD fragment helpers ─────────────────────────────────────────────────

    @staticmethod
    def _jd_skills_fragment(jd: str) -> str:
        sents = [s.strip() for s in re.split(r"[.!?\n]", jd) if s.strip()]
        skill_sents = [
            s for s in sents
            if any(kw in s.lower() for kw in
                   ("require", "skill", "proficien", "knowledge of",
                    "experience with", "familiar", "expertise"))
        ]
        return " ".join(skill_sents) if skill_sents else jd

    @staticmethod
    def _jd_required_years(jd: str) -> float:
        lower = jd.lower()
        values: list[float] = []
        for pat in [
            r"(\d+)\s*\+?\s*years?\s+of\s+(?:professional\s+)?experience",
            r"(\d+)\s*\+?\s*years?\s+(?:professional\s+)?experience",
            r"minimum\s+(?:of\s+)?(\d+)\s*\+?\s*years?",
            r"at\s+least\s+(\d+)\s*\+?\s*years?",
        ]:
            for m in re.finditer(pat, lower):
                values.append(float(m.group(1)))
        return min(values) if values else 0.0

    @staticmethod
    def _jd_required_degree(jd: str) -> Optional[str]:
        lower = jd.lower()
        for degree in reversed(DEGREE_HIERARCHY):
            for kw in DEGREE_KEYWORDS[degree]:
                if kw in lower:
                    return degree
        return None

    @staticmethod
    def _jd_titles_fragment(jd: str) -> str:
        sents = [s.strip() for s in re.split(r"[.!?\n]", jd) if s.strip()]
        title_sents = [
            s for s in sents
            if any(kw in s.lower() for kw in
                   ("role", "position", "responsibilit", "you will",
                    "we are looking", "candidate", "ideal"))
        ]
        return " ".join(title_sents) if title_sents else jd[:500]

    # ── Sub-score computations ──────────────────────────────────────────────

    def _skills_score(self, attrs: ExtractedAttributes, jd: str) -> float:
        if not attrs.skills:
            return 0.0
        embs = self._model.encode(
            [", ".join(attrs.skills), self._jd_skills_fragment(jd)],
            convert_to_tensor=True, normalize_embeddings=True,
        )
        return float(max(0.0, min(1.0, util.cos_sim(embs[0], embs[1]))))

    def _experience_score(self, attrs: ExtractedAttributes, jd: str) -> float:
        years = attrs.years_of_experience
        req   = self._jd_required_years(jd)
        if req > 0:
            return min(years / req, 1.0)
        if years <= 0:
            return 0.0
        return min(math.log(1 + years) / math.log(11), 1.0)

    def _degree_score(self, attrs: ExtractedAttributes, jd: str) -> float:
        cand_idx = _degree_index(attrs.highest_degree)
        if cand_idx < 0:
            return 0.0
        req_idx = _degree_index(self._jd_required_degree(jd))
        if req_idx < 0:
            return cand_idx / (len(DEGREE_HIERARCHY) - 1)
        if cand_idx < req_idx:
            return 0.33
        if cand_idx == req_idx:
            return 0.67
        return 1.0

    def _titles_score(self, attrs: ExtractedAttributes, jd: str) -> float:
        if not attrs.job_titles:
            return 0.0
        embs = self._model.encode(
            [", ".join(attrs.job_titles), self._jd_titles_fragment(jd)],
            convert_to_tensor=True, normalize_embeddings=True,
        )
        return float(max(0.0, min(1.0, util.cos_sim(embs[0], embs[1]))))

    # ── Public API ──────────────────────────────────────────────────────────

    def score(self, cv_text: str, job_description: str) -> float:
        """
        Backward-compatible single-float API used by tests and direct callers.
        Parses the CV text internally; does not attach breakdown to any attrs.
        """
        attrs = extract_attributes(cv_text)
        final, _ = self._compute(attrs, job_description)
        return final

    def score_with_breakdown(
        self,
        attrs: ExtractedAttributes,
        job_description: str,
    ) -> tuple[float, ScoreBreakdown]:
        """
        Score a pre-parsed ExtractedAttributes object.
        Returns (composite_score, ScoreBreakdown).
        Used by filter_and_rank_cvs() so the breakdown can be attached to attrs.
        """
        return self._compute(attrs, job_description)

    def _compute(
        self, attrs: ExtractedAttributes, jd: str
    ) -> tuple[float, ScoreBreakdown]:
        s_r = self._skills_score(attrs, jd)
        e_r = self._experience_score(attrs, jd)
        d_r = self._degree_score(attrs, jd)
        t_r = self._titles_score(attrs, jd)

        s_w = s_r * WEIGHT_SKILLS
        e_w = e_r * WEIGHT_EXPERIENCE
        d_w = d_r * WEIGHT_DEGREE
        t_w = t_r * WEIGHT_TITLES

        final = round(max(0.0, min(1.0, s_w + e_w + d_w + t_w)), 4)

        bd = ScoreBreakdown(
            skills_raw=round(s_r, 4), experience_raw=round(e_r, 4),
            degree_raw=round(d_r, 4), titles_raw=round(t_r, 4),
            skills_weighted=round(s_w, 4), experience_weighted=round(e_w, 4),
            degree_weighted=round(d_w, 4), titles_weighted=round(t_w, 4),
            final=final,
        )
        return final, bd


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def build_justification(
    candidate_id: str,
    attrs: ExtractedAttributes,
    score: float,
    passed: bool,
    failure_reason: Optional[str],
) -> str:
    """One-sentence outcome summary. Signature identical to v1."""
    if not passed:
        return f"{candidate_id} was filtered out: {failure_reason}"

    top_skills   = ", ".join(attrs.skills[:5]) if attrs.skills else "no specific skills detected"
    degree_label = attrs.highest_degree or "unspecified degree"

    base = (
        f"{candidate_id} ({attrs.years_of_experience:.1f} yrs exp, {degree_label}) "
        f"scored {score:.2f}; strongest matching skills: {top_skills}."
    )
    if attrs.score_breakdown is not None:
        bd = attrs.score_breakdown
        base += (
            f" [skills {bd.skills_raw:.2f}x{WEIGHT_SKILLS}"
            f" | exp {bd.experience_raw:.2f}x{WEIGHT_EXPERIENCE}"
            f" | deg {bd.degree_raw:.2f}x{WEIGHT_DEGREE}"
            f" | titles {bd.titles_raw:.2f}x{WEIGHT_TITLES}]"
        )
    return base


def filter_and_rank_cvs(
    cv_paths: list[str | Path],
    job_description: str,
    min_years_experience: float = 0.0,
    min_degree: Optional[str] = None,
    scorer: Optional[CVScorer] = None,
) -> list[CandidateResult]:
    """
    Main entry point — signature unchanged from v1.
    Attaches ScoreBreakdown to attrs.score_breakdown for API auditability.
    """
    if scorer is None:
        scorer = CVScorer()

    passed_results: list[CandidateResult] = []
    failed_results: list[CandidateResult] = []

    for path in cv_paths:
        path         = Path(path)
        candidate_id = path.stem

        raw_text = extract_text_from_pdf(path)
        if not raw_text.strip():
            failed_results.append(CandidateResult(
                candidate_id=candidate_id,
                passed_filters=False,
                similarity_score=0.0,
                justification=(
                    f"{candidate_id} was filtered out: PDF appears to be a "
                    "scanned image with no extractable text."
                ),
                attributes=ExtractedAttributes(raw_text=""),
                filter_failure_reason="No extractable text found in PDF.",
            ))
            continue

        attrs = extract_attributes(raw_text)

        passed, failure_reason = passes_hard_filters(
            attrs, min_years_experience, min_degree
        )
        if not passed:
            failed_results.append(CandidateResult(
                candidate_id=candidate_id,
                passed_filters=False,
                similarity_score=0.0,
                justification=build_justification(
                    candidate_id, attrs, 0.0, False, failure_reason
                ),
                attributes=attrs,
                filter_failure_reason=failure_reason,
            ))
            continue

        final_score, breakdown = scorer.score_with_breakdown(attrs, job_description)
        attrs.score_breakdown = breakdown

        passed_results.append(CandidateResult(
            candidate_id=candidate_id,
            passed_filters=True,
            similarity_score=final_score,
            justification=build_justification(
                candidate_id, attrs, final_score, True, None
            ),
            attributes=attrs,
        ))

    passed_results.sort(key=lambda r: r.similarity_score, reverse=True)
    return passed_results + failed_results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_cv = """
    Jane Doe - Senior Data Scientist
    jane.doe@email.com

    SUMMARY
    Over 6 years of experience in machine learning and NLP. Proven track
    record in deploying production ML models on AWS.

    EDUCATION
    Master of Science in Computer Science - MIT, 2018
    Bachelor of Science in Mathematics - UCLA, 2016

    EXPERIENCE
    Senior Data Scientist | TechCorp | 2020 - present
    Data Scientist        | StartupXYZ | 2018 - 2020

    SKILLS
    Python, TensorFlow, PyTorch, SQL, Docker, Kubernetes, NLP, scikit-learn
    """

    sample_jd = """
    We are looking for a Data Scientist with 4+ years of experience.
    Requirements: Python, machine learning, NLP, cloud deployment (AWS/GCP).
    A Master's degree in a technical field is required.
    """

    print("cv_filter.py v2 (spaCy) -- smoke test")
    print("=" * 60)

    attrs = extract_attributes(sample_cv)
    print(f"Skills:      {attrs.skills}")
    print(f"Experience:  {attrs.years_of_experience} yrs")
    print(f"Degree:      {attrs.highest_degree}")
    print(f"Titles:      {attrs.job_titles}")

    passed, reason = passes_hard_filters(attrs, 4.0, "master")
    print(f"\nHard filter (4yr, master): passed={passed}, reason={reason}")

    scorer = CVScorer()
    final, bd = scorer.score_with_breakdown(attrs, sample_jd)
    print(f"\nWeighted score: {final:.4f}")
    print(f"  Skills    {bd.skills_raw:.3f} x {WEIGHT_SKILLS} = {bd.skills_weighted:.3f}")
    print(f"  Exp       {bd.experience_raw:.3f} x {WEIGHT_EXPERIENCE} = {bd.experience_weighted:.3f}")
    print(f"  Degree    {bd.degree_raw:.3f} x {WEIGHT_DEGREE} = {bd.degree_weighted:.3f}")
    print(f"  Titles    {bd.titles_raw:.3f} x {WEIGHT_TITLES} = {bd.titles_weighted:.3f}")

    attrs.score_breakdown = bd
    print(f"\nJustification:\n  {build_justification('jane_doe', attrs, final, passed, reason)}")
