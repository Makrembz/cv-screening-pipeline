"""
demo.py — End-to-End Recruiter Session Simulation (no frontend required)

Simulates a complete recruitment pipeline run against three synthetic
candidates, printing a full audit trail at every stage.

Usage:
    python demo.py

Requires:
    - GROQ_API_KEY set in .env or environment
    - All project modules installed (pip install -r requirements.txt)

Stages executed:
  1. CV filtering  — local, no API
  2. Question gen  — Groq API
  3. Answer eval   — Groq API
  4. Final ranking — local, no API
"""

from __future__ import annotations

import os
import sys
import textwrap
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from dotenv import load_dotenv
load_dotenv()

# ── import project modules ─────────────────────────────────────────────
from cv_filter import (
    extract_attributes,
    passes_hard_filters,
    CVScorer,
    ExtractedAttributes,
    CandidateResult,
    build_justification,
)
from question_gen import generate_questions, QuestionSet
from answer_eval import evaluate_answer, average_score
from ranker import rank_from_results, format_ranking_report

# ═══════════════════════════════════════════════════════════════════════
# Colour helpers (terminal output only)
# ═══════════════════════════════════════════════════════════════════════
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"

def hdr(text): print(f"\n{BOLD}{CYAN}{'═'*60}{RESET}\n{BOLD}{CYAN}  {text}{RESET}\n{BOLD}{CYAN}{'═'*60}{RESET}")
def sep():     print(f"{DIM}{'─'*60}{RESET}")
def ok(t):     print(f"  {GREEN}✓{RESET} {t}")
def warn(t):   print(f"  {YELLOW}⚠{RESET}  {t}")
def err(t):    print(f"  {RED}✗{RESET} {t}")
def info(t):   print(f"  {DIM}{t}{RESET}")


# ═══════════════════════════════════════════════════════════════════════
# Sample data
# ═══════════════════════════════════════════════════════════════════════

JOB_DESCRIPTION = """
Senior Machine Learning Engineer

We are looking for a Senior ML Engineer to join our AI Platform team.

REQUIREMENTS
- 5+ years of professional experience in machine learning or data science
- Strong Python skills with hands-on experience in PyTorch or TensorFlow
- Production ML deployment experience (AWS SageMaker, GCP Vertex, or similar)
- Familiarity with NLP techniques including transformers and LLMs
- Experience with MLOps tooling: experiment tracking, model registries, CI/CD for ML
- A Master's degree or higher in Computer Science, Statistics, or a related field

NICE TO HAVE
- RAG pipeline experience
- Docker and Kubernetes for model serving
- Strong communication and mentoring skills

We offer competitive compensation and a fully remote work environment.
"""

CANDIDATE_TEXTS = {
    "alice_chen": """
Alice Chen — Senior Data Scientist
alice.chen@email.com | linkedin.com/in/alicechen

SUMMARY
8 years of experience in machine learning and NLP. Deep expertise in deploying
production ML systems on AWS. Published researcher in transformer architectures.

EDUCATION
PhD in Computer Science, Stanford University, 2016
Bachelor of Engineering, Tsinghua University, 2012

EXPERIENCE
Senior ML Engineer | AICore Inc.         | 2021 – present
ML Engineer        | DataSystems Ltd.    | 2018 – 2021
Research Scientist | Stanford NLP Group  | 2016 – 2018

SKILLS
Python, PyTorch, TensorFlow, scikit-learn, NLP, transformers, BERT, LLM,
RAG, AWS, SageMaker, Docker, Kubernetes, MLOps, experiment tracking, SQL,
data analysis, machine learning, deep learning, leadership, communication
""",

    "bob_martinez": """
Bob Martinez — Software Developer
bob.m@email.com

SUMMARY
3 years of software development experience. Interested in ML.
Learning Python and data science in my spare time.

EDUCATION
Bachelor of Science in Information Technology, City College, 2021

EXPERIENCE
Junior Software Developer | WebAgency | 2021 – present

SKILLS
JavaScript, HTML, CSS, Python (beginner), SQL, git
""",

    "carol_osei": """
Carol Osei — Machine Learning Engineer
carol.osei@email.com

SUMMARY
6 years of experience building and shipping ML models. Strong background
in NLP and deep learning. Passionate about responsible AI.

EDUCATION
Master of Science in Data Science, Imperial College London, 2018
Bachelor of Mathematics, University of Ghana, 2016

EXPERIENCE
ML Engineer        | FinTechAI Ltd.   | 2020 – present
Data Scientist     | Analytics Co.    | 2018 – 2020

SKILLS
Python, PyTorch, NLP, transformer, machine learning, deep learning,
AWS, GCP, Docker, MLOps, scikit-learn, data analysis, SQL
""",
}

# Hardcoded chatbot answers for the demo (2 per candidate)
DEMO_ANSWERS = {
    "alice_chen": [
        (
            "Describe a time you deployed an NLP model to production and the "
            "challenges you encountered.",
            "At AICore I led the deployment of a BERT-based document classifier on "
            "AWS SageMaker. The main challenges were latency and cost — the model was "
            "too slow for real-time inference. I switched to TorchScript and applied "
            "knowledge distillation, reducing P95 latency from 310ms to 72ms and "
            "cutting inference costs by 60%. I also built a shadow deployment pipeline "
            "to validate the distilled model against production traffic before cutover."
        ),
        (
            "Walk me through how you approach RAG pipeline design.",
            "I start with retrieval quality — chunking strategy and embedding model "
            "selection matter more than the generator. I evaluate retrieval recall with "
            "a held-out question set before plugging in the LLM. For generation I use "
            "a faithfulness metric to catch hallucinations. I've built RAG systems where "
            "the retriever alone solved 40% of queries, significantly reducing LLM costs."
        ),
    ],
    "carol_osei": [
        (
            "How have you handled model degradation in production?",
            "At FinTechAI we built a monitoring pipeline that tracked data drift using "
            "PSI on input feature distributions. When drift exceeded threshold we "
            "triggered automated retraining with a challenger model evaluated on a "
            "held-out validation set. This reduced mean time to recovery from a week "
            "to under 24 hours."
        ),
        (
            "Tell me what motivates you to apply for this role specifically.",
            "I'm drawn to the MLOps and platform focus. My current work is mostly "
            "model development and I want to work at the infrastructure layer — building "
            "the tooling that lets teams ship models faster. The remote-first culture "
            "and the team's published work on responsible AI also resonated with me."
        ),
    ],
}

MIN_YEARS    = 5.0
MIN_DEGREE   = "master"


# ═══════════════════════════════════════════════════════════════════════
# Helpers — create fake PDFs pdfplumber can read
# ═══════════════════════════════════════════════════════════════════════

def _make_fake_pdf_readable(text: str) -> Path:
    """
    For the demo we bypass real PDF creation: we mock pdfplumber.open
    so it returns `text` directly.  This keeps the demo runnable without
    a PDF generation library.
    """
    # We just need a path that "exists" conceptually
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.write(b"%PDF-1.4 demo")
    tmp.close()
    return Path(tmp.name)


def _make_pdfplumber_mock(text_map: dict[str, str]):
    """
    Return a pdfplumber.open mock that maps path stem → text.
    """
    def _open(path):
        stem = Path(path).stem
        text = text_map.get(stem, "")
        page = MagicMock(); page.extract_text.return_value = text
        pdf  = MagicMock()
        pdf.pages = [page]
        pdf.__enter__ = lambda s: pdf
        pdf.__exit__  = MagicMock(return_value=False)
        return pdf
    return _open


# ═══════════════════════════════════════════════════════════════════════
# Stage 1 — CV filtering
# ═══════════════════════════════════════════════════════════════════════

def run_stage1() -> list[CandidateResult]:
    hdr("STAGE 1 — CV FILTERING")

    scorer = CVScorer()
    cv_results: list[CandidateResult] = []

    for cid, text in CANDIDATE_TEXTS.items():
        attrs  = extract_attributes(text)
        passed, reason = passes_hard_filters(attrs, MIN_YEARS, MIN_DEGREE)
        score  = scorer.score(text, JOB_DESCRIPTION) if passed else 0.0
        justif = build_justification(cid, attrs, score, passed, reason)

        result = CandidateResult(
            candidate_id          = cid,
            passed_filters        = passed,
            similarity_score      = score,
            justification         = justif,
            attributes            = attrs,
            filter_failure_reason = reason,
        )
        cv_results.append(result)

        if passed:
            ok(f"{cid}  |  CV score: {score:.2%}  |  {attrs.years_of_experience:.0f} yrs exp  |  {attrs.highest_degree}")
        else:
            warn(f"{cid}  FILTERED — {reason}")
        info(f"    {justif}")
        sep()

    passed = [r for r in cv_results if r.passed_filters]
    print(f"\n  Passed: {len(passed)} / {len(cv_results)}")
    return cv_results


# ═══════════════════════════════════════════════════════════════════════
# Stage 2 — Question generation
# ═══════════════════════════════════════════════════════════════════════

def run_stage2(cv_results: list[CandidateResult]) -> dict[str, QuestionSet]:
    hdr("STAGE 2 — QUESTION GENERATION")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        err("GROQ_API_KEY not set — skipping question generation.")
        err("Add it to .env and re-run for a full demo.")
        return {}

    question_sets: dict[str, QuestionSet] = {}

    for cr in cv_results:
        if not cr.passed_filters:
            info(f"  Skipping {cr.candidate_id} (filtered at Stage 1)")
            continue

        print(f"\n  Generating questions for {BOLD}{cr.candidate_id}{RESET}…")
        try:
            qset = generate_questions(
                candidate_id        = cr.candidate_id,
                skills              = cr.attributes.skills,
                years_of_experience = cr.attributes.years_of_experience,
                highest_degree      = cr.attributes.highest_degree,
                job_titles          = cr.attributes.job_titles,
                job_description     = JOB_DESCRIPTION,
                api_key             = api_key,
            )
            question_sets[cr.candidate_id] = qset
            ok(f"  {len(qset.questions)} questions generated via {qset.model_used}")
            for i, q in enumerate(qset.questions, 1):
                print(f"    {DIM}Q{i}: {textwrap.shorten(q, 90)}{RESET}")
        except Exception as e:
            err(f"  Question generation failed for {cr.candidate_id}: {e}")

    return question_sets


# ═══════════════════════════════════════════════════════════════════════
# Stage 3 — Answer evaluation
# ═══════════════════════════════════════════════════════════════════════

def run_stage3(
    question_sets: dict[str, QuestionSet],
) -> dict[str, list]:
    hdr("STAGE 3 — ANSWER EVALUATION")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        err("GROQ_API_KEY not set — skipping answer evaluation.")
        return {}

    eval_map: dict[str, list] = {}

    for cid, answers in DEMO_ANSWERS.items():
        if cid not in question_sets:
            info(f"  No question set for {cid} — skipping")
            continue

        print(f"\n  Evaluating answers for {BOLD}{cid}{RESET}…")
        evals = []
        for question, answer in answers:
            try:
                result = evaluate_answer(question, answer, JOB_DESCRIPTION, api_key=api_key)
                evals.append(result)
                flag_colour = GREEN if result.flag == "strong" else (YELLOW if result.flag == "neutral" else RED)
                print(f"    {flag_colour}[{result.flag.upper():7}  {result.score:2}/10]{RESET}  {textwrap.shorten(result.justification, 70)}")
                if result.keywords_detected:
                    info(f"             Keywords: {', '.join(result.keywords_detected[:5])}")
            except Exception as e:
                err(f"    Evaluation failed: {e}")
        eval_map[cid] = evals
        if evals:
            avg = average_score(evals)
            print(f"    {'─'*50}")
            print(f"    Average score: {avg:.1f}/10")

    return eval_map


# ═══════════════════════════════════════════════════════════════════════
# Stage 4 — Final ranking
# ═══════════════════════════════════════════════════════════════════════

def run_stage4(cv_results: list[CandidateResult], eval_map: dict[str, list]) -> None:
    hdr("STAGE 4 — FINAL RANKING")

    ranked = rank_from_results(cv_results, eval_map)
    print(format_ranking_report(ranked))

    print(f"\n{BOLD}SHORTLIST:{RESET}")
    shortlisted = [r for r in ranked if r.recommendation == "shortlist"]
    if shortlisted:
        for r in shortlisted:
            ok(f"  #{r.rank}  {r.candidate_id}  —  final score {r.final_score:.2%}")
    else:
        warn("  No candidates reached the shortlist threshold.")

    print(f"\n{BOLD}REJECTED:{RESET}")
    rejected = [r for r in ranked if r.recommendation == "reject"]
    for r in rejected:
        err(f"  #{r.rank}  {r.candidate_id}  —  {r.summary}")


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════

def main():
    print(f"\n{BOLD}RecruitIQ — End-to-End Demo{RESET}")
    print(f"{DIM}Job: Senior Machine Learning Engineer{RESET}")
    print(f"{DIM}Candidates: {', '.join(CANDIDATE_TEXTS.keys())}{RESET}")
    print(f"{DIM}Filters: {MIN_YEARS}+ yrs exp, {MIN_DEGREE}+ degree{RESET}")

    cv_results    = run_stage1()
    question_sets = run_stage2(cv_results)
    eval_map      = run_stage3(question_sets)
    run_stage4(cv_results, eval_map)

    print(f"\n{BOLD}{GREEN}Demo complete.{RESET}\n")


if __name__ == "__main__":
    main()
