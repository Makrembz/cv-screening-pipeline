"""
ranker.py — Final Candidate Ranking & Recommendation

Responsibilities:
  1. Accept a CandidateResult (from cv_filter.py) and a list of
     EvaluationResult objects (from answer_eval.py) for each candidate.
  2. Compute a weighted final score from CV similarity and chatbot performance.
  3. Apply flag-based bonuses and penalties.
  4. Clamp, rank, and attach a shortlist/reject recommendation.
  5. Return a sorted list of RankedCandidate objects with full audit trails.

No LLM or external API is used. Everything runs locally with pure arithmetic.

Scoring formula
---------------
  cv_component      = cv_similarity_score * cv_weight          (default: 0.40)
  chatbot_component = avg_chatbot_score_0_to_1 * chatbot_weight (default: 0.60)
  raw_score         = cv_component + chatbot_component
  penalty           = min(weak_flag_count  * 0.05, 0.15)
  bonus             = min(strong_flag_count * 0.03, 0.09)  ← capped at 0.15 total
  adjusted_score    = raw_score - penalty + bonus
  final_score       = clamp(adjusted_score, 0.0, 1.0)

Recommendation threshold: final_score >= 0.65 → "shortlist", else "reject"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Literal

# Type-only imports to avoid circular dependency issues at runtime.
# cv_filter.CandidateResult and answer_eval.EvaluationResult are referenced
# via duck-typing (structural attributes) so the module stays standalone.

# ---------------------------------------------------------------------------
# Constants & configurable defaults
# ---------------------------------------------------------------------------

DEFAULT_CV_WEIGHT       = 0.40
DEFAULT_CHATBOT_WEIGHT  = 0.60

WEAK_PENALTY_PER_FLAG   = 0.05
WEAK_PENALTY_CAP        = 0.15

STRONG_BONUS_PER_FLAG   = 0.03
STRONG_BONUS_CAP        = 0.09   # 3 strong flags × 0.03 = 0.09 ≤ 0.15 cap

SHORTLIST_THRESHOLD     = 0.65

Recommendation = Literal["shortlist", "reject"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ScoreBreakdown:
    """
    Full audit trail for a single candidate's final score.
    Stored on RankedCandidate so recruiters can inspect every component.
    """
    cv_similarity:        float   # raw cosine similarity from cv_filter (0–1)
    cv_component:         float   # cv_similarity × cv_weight
    avg_chatbot_score:    float   # mean of EvaluationResult.score values (0–10)
    chatbot_normalized:   float   # avg_chatbot_score / 10 → (0–1)
    chatbot_component:    float   # chatbot_normalized × chatbot_weight
    raw_score:            float   # cv_component + chatbot_component
    weak_flag_count:      int
    strong_flag_count:    int
    penalty_applied:      float   # actual penalty after cap
    bonus_applied:        float   # actual bonus after cap
    adjusted_score:       float   # raw_score - penalty + bonus
    final_score:          float   # clamped to [0.0, 1.0]
    cv_weight_used:       float
    chatbot_weight_used:  float
    chatbot_score_count:  int     # number of answers evaluated; 0 = no chatbot yet


@dataclass
class RankedCandidate:
    """Complete ranked entry for one candidate."""
    candidate_id:      str
    recommendation:    Recommendation
    final_score:       float
    summary:           str              # one human-readable sentence
    breakdown:         ScoreBreakdown
    rank:              int = 0          # assigned after sorting the full list
    passed_cv_filter:  bool = True


# ---------------------------------------------------------------------------
# Core scoring logic
# ---------------------------------------------------------------------------

def _compute_flag_counts(eval_results: list) -> tuple[int, int]:
    """
    Count weak and strong flags in a list of EvaluationResult-like objects.
    Accepts any object with a .flag attribute.
    """
    weak   = sum(1 for r in eval_results if getattr(r, "flag", "") == "weak")
    strong = sum(1 for r in eval_results if getattr(r, "flag", "") == "strong")
    return weak, strong


def _average_chatbot_score(eval_results: list) -> float:
    """
    Return mean score (0–10) from a list of EvaluationResult-like objects.
    Returns 0.0 for empty lists (no chatbot stage completed yet).
    """
    if not eval_results:
        return 0.0
    scores = [getattr(r, "score", 0) for r in eval_results]
    return sum(scores) / len(scores)


def compute_final_score(
    cv_similarity: float,
    eval_results: list,
    cv_weight: float = DEFAULT_CV_WEIGHT,
    chatbot_weight: float = DEFAULT_CHATBOT_WEIGHT,
) -> ScoreBreakdown:
    """
    Compute the full ScoreBreakdown for a single candidate.

    Parameters
    ----------
    cv_similarity   : Cosine similarity score from cv_filter (0.0–1.0).
    eval_results    : List of EvaluationResult objects from answer_eval.
                      May be empty if candidate has not yet done the chatbot.
    cv_weight       : Fraction of final score from CV (default 0.40).
    chatbot_weight  : Fraction of final score from chatbot (default 0.60).

    Notes on edge cases
    -------------------
    No chatbot scores:
      chatbot_component = 0.0. The CV score alone drives ranking.
      This is intentional — it incentivises completing the chatbot stage,
      and it correctly places chatbot-less candidates below equally-CV-ranked
      candidates who did complete the stage.

    All weak flags (worst case):
      penalty = min(N × 0.05, 0.15) = 0.15 cap.
      A candidate with a perfect CV score (1.0) and all-weak chatbot:
        raw   = 0.40 + 0.60×0.0 = 0.40 (chatbot avg = 0)
        adj   = 0.40 - 0.15 = 0.25 → reject (below 0.65 threshold).
      This correctly penalises candidates who perform terribly in the
      chatbot despite a polished CV.

    Weights do not need to sum to 1.0:
      If a recruiter sets cv_weight=0.5, chatbot_weight=0.5, the formula
      still works; the cap and clamp absorb any excess. However the default
      0.40 + 0.60 = 1.0 ensures the raw_score is naturally bounded [0,1]
      before adjustments, which makes the numbers intuitive.
    """
    # Guard: clamp cv_similarity to valid range in case of float rounding
    cv_similarity = max(0.0, min(1.0, cv_similarity))

    avg_chatbot   = _average_chatbot_score(eval_results)
    chatbot_norm  = avg_chatbot / 10.0          # normalise 0–10 → 0–1

    cv_component      = cv_similarity * cv_weight
    chatbot_component = chatbot_norm  * chatbot_weight
    raw_score         = cv_component  + chatbot_component

    weak_count, strong_count = _compute_flag_counts(eval_results)

    penalty = min(weak_count   * WEAK_PENALTY_PER_FLAG,  WEAK_PENALTY_CAP)
    bonus   = min(strong_count * STRONG_BONUS_PER_FLAG,  STRONG_BONUS_CAP)

    adjusted = raw_score - penalty + bonus
    final    = max(0.0, min(1.0, adjusted))

    return ScoreBreakdown(
        cv_similarity       = round(cv_similarity, 4),
        cv_component        = round(cv_component, 4),
        avg_chatbot_score   = round(avg_chatbot, 2),
        chatbot_normalized  = round(chatbot_norm, 4),
        chatbot_component   = round(chatbot_component, 4),
        raw_score           = round(raw_score, 4),
        weak_flag_count     = weak_count,
        strong_flag_count   = strong_count,
        penalty_applied     = round(penalty, 4),
        bonus_applied       = round(bonus, 4),
        adjusted_score      = round(adjusted, 4),
        final_score         = round(final, 4),
        cv_weight_used      = cv_weight,
        chatbot_weight_used = chatbot_weight,
        chatbot_score_count = len(eval_results),
    )


# ---------------------------------------------------------------------------
# Summary sentence builder
# ---------------------------------------------------------------------------

def _build_summary(candidate_id: str, bd: ScoreBreakdown, rec: Recommendation) -> str:
    """
    Produce a single recruiter-facing sentence combining all key signals.

    Format:
      "{id} scored {final} (CV: {cv_sim}, chatbot avg: {avg}/10,
       {W} weak / {S} strong flags) — {recommendation}."

    Edge-case phrasing:
      - No chatbot:  "chatbot not yet completed"
      - All-weak:    flag count included so recruiter sees the full picture
    """
    cv_pct      = f"{bd.cv_similarity:.0%}"
    chatbot_str = (
        f"chatbot avg {bd.avg_chatbot_score:.1f}/10"
        if bd.chatbot_score_count > 0
        else "chatbot not yet completed"
    )
    flag_parts: list[str] = []
    if bd.weak_flag_count:
        flag_parts.append(f"{bd.weak_flag_count} weak flag{'s' if bd.weak_flag_count > 1 else ''}")
    if bd.strong_flag_count:
        flag_parts.append(f"{bd.strong_flag_count} strong flag{'s' if bd.strong_flag_count > 1 else ''}")
    flag_str = ", ".join(flag_parts) if flag_parts else "no flags"

    action = "recommended for shortlist" if rec == "shortlist" else "not recommended"

    return (
        f"{candidate_id} achieved a final score of {bd.final_score:.2f} "
        f"(CV similarity {cv_pct}, {chatbot_str}, {flag_str}) — {action}."
    )


# ---------------------------------------------------------------------------
# Single-candidate ranking
# ---------------------------------------------------------------------------

def rank_candidate(
    candidate_id: str,
    cv_similarity: float,
    eval_results: list,
    passed_cv_filter: bool = True,
    cv_weight: float = DEFAULT_CV_WEIGHT,
    chatbot_weight: float = DEFAULT_CHATBOT_WEIGHT,
    shortlist_threshold: float = SHORTLIST_THRESHOLD,
) -> RankedCandidate:
    """
    Compute and package the full RankedCandidate for a single person.

    Parameters
    ----------
    candidate_id        : Identifier string (CV filename stem or similar).
    cv_similarity       : Score from cv_filter.CandidateResult.similarity_score.
    eval_results        : List of answer_eval.EvaluationResult objects.
    passed_cv_filter    : False if the candidate was hard-filtered out in Stage 1.
                          Such candidates always receive recommendation="reject"
                          regardless of score arithmetic.
    cv_weight           : Configurable CV weight (default 0.40).
    chatbot_weight      : Configurable chatbot weight (default 0.60).
    shortlist_threshold : Score above which candidate is shortlisted (default 0.65).
    """
    breakdown = compute_final_score(
        cv_similarity=cv_similarity,
        eval_results=eval_results,
        cv_weight=cv_weight,
        chatbot_weight=chatbot_weight,
    )

    # Hard-filtered candidates are always rejected, score is purely informational
    if not passed_cv_filter:
        rec: Recommendation = "reject"
    else:
        rec = "shortlist" if breakdown.final_score >= shortlist_threshold else "reject"

    summary = _build_summary(candidate_id, breakdown, rec)

    return RankedCandidate(
        candidate_id     = candidate_id,
        recommendation   = rec,
        final_score      = breakdown.final_score,
        summary          = summary,
        breakdown        = breakdown,
        passed_cv_filter = passed_cv_filter,
    )


# ---------------------------------------------------------------------------
# Multi-candidate ranking (primary public API)
# ---------------------------------------------------------------------------

def rank_candidates(
    candidates: list[dict],
    cv_weight: float = DEFAULT_CV_WEIGHT,
    chatbot_weight: float = DEFAULT_CHATBOT_WEIGHT,
    shortlist_threshold: float = SHORTLIST_THRESHOLD,
) -> list[RankedCandidate]:
    """
    Rank a list of candidates and return them sorted by final_score descending.

    Each item in `candidates` must be a dict with:
      - "candidate_id"     : str
      - "cv_similarity"    : float   (from CandidateResult.similarity_score)
      - "eval_results"     : list    (from answer_eval — may be empty)
      - "passed_cv_filter" : bool    (from CandidateResult.passed_filters)

    This dict-based interface keeps ranker.py decoupled from the exact
    dataclass definitions in cv_filter.py and answer_eval.py, making
    the module independently testable.

    Convenience wrapper: `rank_from_results()` below accepts the dataclasses
    directly for use inside the FastAPI backend (main.py, Prompt 5).

    Edge cases handled
    ------------------
    Single candidate:
      Ranked at position 1. Shortlist/reject is still applied normally.
      No special handling needed — sorting a one-element list is safe.

    All candidates filtered out (passed_cv_filter=False for all):
      All receive recommendation="reject". List is sorted by final_score
      so the recruiter can see which filtered-out candidates came closest.

    Tied scores:
      Ties broken alphabetically by candidate_id for deterministic ordering.
    """
    ranked: list[RankedCandidate] = []

    for entry in candidates:
        rc = rank_candidate(
            candidate_id        = entry["candidate_id"],
            cv_similarity       = entry["cv_similarity"],
            eval_results        = entry.get("eval_results", []),
            passed_cv_filter    = entry.get("passed_cv_filter", True),
            cv_weight           = cv_weight,
            chatbot_weight      = chatbot_weight,
            shortlist_threshold = shortlist_threshold,
        )
        ranked.append(rc)

    # Sort: descending score, then ascending candidate_id for tie-breaking
    ranked.sort(key=lambda r: (-r.final_score, r.candidate_id))

    # Assign 1-based ranks after sorting
    for i, rc in enumerate(ranked, 1):
        rc.rank = i

    return ranked


def rank_from_results(
    cv_results: list,
    eval_results_map: dict[str, list],
    cv_weight: float = DEFAULT_CV_WEIGHT,
    chatbot_weight: float = DEFAULT_CHATBOT_WEIGHT,
    shortlist_threshold: float = SHORTLIST_THRESHOLD,
) -> list[RankedCandidate]:
    """
    Convenience wrapper accepting cv_filter and answer_eval dataclasses directly.

    Parameters
    ----------
    cv_results        : List of CandidateResult objects from cv_filter.filter_and_rank_cvs().
    eval_results_map  : Dict mapping candidate_id → list[EvaluationResult].
                        Candidates not in the map are treated as having no chatbot data.
    """
    candidates_dicts = [
        {
            "candidate_id":     cr.candidate_id,
            "cv_similarity":    cr.similarity_score,
            "eval_results":     eval_results_map.get(cr.candidate_id, []),
            "passed_cv_filter": cr.passed_filters,
        }
        for cr in cv_results
    ]
    return rank_candidates(
        candidates_dicts,
        cv_weight=cv_weight,
        chatbot_weight=chatbot_weight,
        shortlist_threshold=shortlist_threshold,
    )


# ---------------------------------------------------------------------------
# Formatting helper for CLI / demo output
# ---------------------------------------------------------------------------

def format_ranking_report(ranked: list[RankedCandidate]) -> str:
    """
    Return a plain-text leaderboard suitable for terminal display or logging.
    """
    lines: list[str] = []
    lines.append("=" * 70)
    lines.append(f"{'RANK':<5} {'CANDIDATE':<25} {'SCORE':<8} {'RECOMMENDATION'}")
    lines.append("-" * 70)
    for rc in ranked:
        lines.append(
            f"#{rc.rank:<4} {rc.candidate_id:<25} {rc.final_score:<8.4f} "
            f"{rc.recommendation.upper()}"
        )
    lines.append("=" * 70)

    shortlisted = [r for r in ranked if r.recommendation == "shortlist"]
    lines.append(f"Shortlisted: {len(shortlisted)} / {len(ranked)}")
    lines.append("")

    for rc in ranked:
        lines.append(f"[#{rc.rank}] {rc.summary}")
        bd = rc.breakdown
        lines.append(
            f"      CV {bd.cv_similarity:.2%} × {bd.cv_weight_used} = {bd.cv_component:.4f} | "
            f"Chatbot {bd.avg_chatbot_score:.1f}/10 × {bd.chatbot_weight_used} = "
            f"{bd.chatbot_component:.4f} | "
            f"Penalty -{bd.penalty_applied:.4f} | Bonus +{bd.bonus_applied:.4f}"
        )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ---------- Mock EvaluationResult-like objects ----------
    class MockEval:
        def __init__(self, score: int, flag: str):
            self.score = score
            self.flag = flag

    # ---------- Test scenarios ----------

    candidates = [
        # Scenario 1: Strong all-round candidate
        {
            "candidate_id":     "alice_chen",
            "cv_similarity":    0.87,
            "eval_results":     [
                MockEval(8, "strong"),
                MockEval(9, "strong"),
                MockEval(7, "strong"),
                MockEval(6, "neutral"),
            ],
            "passed_cv_filter": True,
        },
        # Scenario 2: Good CV, mixed chatbot
        {
            "candidate_id":     "bob_martin",
            "cv_similarity":    0.74,
            "eval_results":     [
                MockEval(5, "neutral"),
                MockEval(3, "weak"),
                MockEval(7, "strong"),
                MockEval(2, "weak"),
            ],
            "passed_cv_filter": True,
        },
        # Scenario 3: No chatbot yet (Stage 1 only)
        {
            "candidate_id":     "carol_diaz",
            "cv_similarity":    0.81,
            "eval_results":     [],           # chatbot not yet completed
            "passed_cv_filter": True,
        },
        # Scenario 4: All weak flags (worst-case chatbot)
        {
            "candidate_id":     "dave_patel",
            "cv_similarity":    0.65,
            "eval_results":     [
                MockEval(1, "weak"),
                MockEval(2, "weak"),
                MockEval(0, "weak"),
                MockEval(1, "weak"),
            ],
            "passed_cv_filter": True,
        },
        # Scenario 5: Hard-filtered at Stage 1 (degree/experience mismatch)
        {
            "candidate_id":     "eve_johnson",
            "cv_similarity":    0.0,
            "eval_results":     [],
            "passed_cv_filter": False,
        },
        # Scenario 6: Single candidate edge case is implicitly tested
        # by running rank_candidates on a slice of this list
    ]

    print("ranker.py — smoke test")
    print("=" * 70)

    ranked = rank_candidates(candidates)
    print(format_ranking_report(ranked))

    # Single-candidate edge case
    print("\n--- Single candidate edge case ---")
    single = rank_candidates([candidates[0]])
    print(f"Rank: #{single[0].rank} | Score: {single[0].final_score:.4f} | {single[0].recommendation}")

    # Custom weights edge case
    print("\n--- Custom weights (CV=0.6, Chatbot=0.4) ---")
    custom = rank_candidates(candidates, cv_weight=0.6, chatbot_weight=0.4)
    for rc in custom:
        print(f"  #{rc.rank} {rc.candidate_id}: {rc.final_score:.4f} ({rc.recommendation})")
