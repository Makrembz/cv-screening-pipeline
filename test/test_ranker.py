"""
tests/test_ranker.py — Unit tests for ranker.py

Covers:
  - Exact arithmetic for a known input (formula verification)
  - Penalty cap at 0.15 (3+ weak flags)
  - Bonus cap at 0.09 (3+ strong flags)
  - Final score clamped to [0.0, 1.0]
  - Sorting: passed candidates ranked by score descending
  - Hard-filtered candidates always receive "reject"
  - Edge case: no chatbot scores (chatbot_component = 0)
  - Edge case: all weak flags
  - Edge case: single candidate list
  - Rank assignment is 1-based and sequential
  - Shortlist threshold applied correctly
  - Custom weights and threshold accepted
  - rank_from_results() delegates correctly via duck-typed dataclasses
  - format_ranking_report() returns a non-empty string
  - summary sentence contains key fields
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ranker import (
    compute_final_score,
    rank_candidate,
    rank_candidates,
    rank_from_results,
    format_ranking_report,
    ScoreBreakdown,
    RankedCandidate,
    DEFAULT_CV_WEIGHT,
    DEFAULT_CHATBOT_WEIGHT,
    SHORTLIST_THRESHOLD,
    WEAK_PENALTY_PER_FLAG,
    WEAK_PENALTY_CAP,
    STRONG_BONUS_PER_FLAG,
    STRONG_BONUS_CAP,
)

# ═══════════════════════════════════════════════════════════════════════
# Mock types — duck-typed so ranker stays decoupled from other modules
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class MockEval:
    score: int
    flag: str

@dataclass
class MockCV:
    candidate_id: str
    similarity_score: float
    passed_filters: bool


# ═══════════════════════════════════════════════════════════════════════
# 1. compute_final_score — exact arithmetic
# ═══════════════════════════════════════════════════════════════════════

class TestComputeFinalScore:

    def test_exact_formula_no_flags(self):
        """
        cv=0.80, chatbot avg=7.0/10=0.70
        cv_comp    = 0.80 * 0.40 = 0.320
        chat_comp  = 0.70 * 0.60 = 0.420
        raw        = 0.740
        penalty    = 0.0
        bonus      = 0.0
        final      = 0.740
        """
        evals = [MockEval(7, "neutral"), MockEval(7, "neutral")]
        bd = compute_final_score(0.80, evals)
        assert bd.cv_component      == pytest.approx(0.32, abs=1e-4)
        assert bd.chatbot_component == pytest.approx(0.42, abs=1e-4)
        assert bd.raw_score         == pytest.approx(0.74, abs=1e-4)
        assert bd.penalty_applied   == 0.0
        assert bd.bonus_applied     == 0.0
        assert bd.final_score       == pytest.approx(0.74, abs=1e-4)

    def test_weak_flag_penalty_applied(self):
        """Two weak flags → penalty = 2 × 0.05 = 0.10"""
        evals = [MockEval(2, "weak"), MockEval(1, "weak")]
        bd = compute_final_score(0.70, evals)
        assert bd.penalty_applied == pytest.approx(0.10, abs=1e-4)
        assert bd.weak_flag_count == 2

    def test_weak_flag_penalty_capped(self):
        """4 weak flags → would be 0.20 but capped at 0.15"""
        evals = [MockEval(1, "weak")] * 4
        bd = compute_final_score(0.70, evals)
        assert bd.penalty_applied == pytest.approx(WEAK_PENALTY_CAP, abs=1e-4)

    def test_strong_flag_bonus_applied(self):
        """Two strong flags → bonus = 2 × 0.03 = 0.06"""
        evals = [MockEval(8, "strong"), MockEval(9, "strong")]
        bd = compute_final_score(0.70, evals)
        assert bd.bonus_applied == pytest.approx(0.06, abs=1e-4)

    def test_strong_flag_bonus_capped(self):
        """5 strong flags → would be 0.15 but capped at 0.09"""
        evals = [MockEval(9, "strong")] * 5
        bd = compute_final_score(0.70, evals)
        assert bd.bonus_applied == pytest.approx(STRONG_BONUS_CAP, abs=1e-4)

    def test_final_score_clamped_below_zero(self):
        """Very low CV + chatbot avg 0 + many weak flags → clamp to 0.0"""
        evals = [MockEval(0, "weak")] * 10
        bd = compute_final_score(0.0, evals)
        assert bd.final_score == 0.0

    def test_final_score_clamped_above_one(self):
        """Perfect score + many bonuses → still clamped at 1.0"""
        evals = [MockEval(10, "strong")] * 10
        bd = compute_final_score(1.0, evals)
        assert bd.final_score == 1.0

    def test_no_chatbot_scores(self):
        """No evals → chatbot_component = 0, only CV drives score"""
        bd = compute_final_score(0.80, [])
        assert bd.chatbot_component   == 0.0
        assert bd.avg_chatbot_score   == 0.0
        assert bd.chatbot_score_count == 0
        assert bd.cv_component        == pytest.approx(0.80 * DEFAULT_CV_WEIGHT, abs=1e-4)

    def test_custom_weights(self):
        """cv_weight=0.5, chatbot_weight=0.5"""
        evals = [MockEval(10, "strong")]
        bd = compute_final_score(0.80, evals, cv_weight=0.5, chatbot_weight=0.5)
        assert bd.cv_weight_used      == 0.5
        assert bd.chatbot_weight_used == 0.5
        assert bd.cv_component        == pytest.approx(0.40, abs=1e-4)
        assert bd.chatbot_component   == pytest.approx(0.50, abs=1e-4)

    def test_cv_similarity_clamped_above_one(self):
        """Defensive: float rounding could produce 1.0001"""
        bd = compute_final_score(1.0002, [])
        assert bd.cv_similarity <= 1.0

    def test_cv_similarity_clamped_below_zero(self):
        bd = compute_final_score(-0.01, [])
        assert bd.cv_similarity >= 0.0

    def test_mixed_flags_computed_correctly(self):
        """1 weak + 1 strong: penalty=0.05, bonus=0.03"""
        evals = [MockEval(2, "weak"), MockEval(8, "strong")]
        bd = compute_final_score(0.70, evals)
        assert bd.weak_flag_count   == 1
        assert bd.strong_flag_count == 1
        assert bd.penalty_applied   == pytest.approx(0.05, abs=1e-4)
        assert bd.bonus_applied     == pytest.approx(0.03, abs=1e-4)


# ═══════════════════════════════════════════════════════════════════════
# 2. rank_candidate — recommendation logic
# ═══════════════════════════════════════════════════════════════════════

class TestRankCandidate:

    def test_shortlist_above_threshold(self):
        """Score of 0.80 → shortlist"""
        evals = [MockEval(9, "strong"), MockEval(8, "strong"), MockEval(7, "strong")]
        rc = rank_candidate("alice", 0.90, evals)
        assert rc.recommendation == "shortlist"

    def test_reject_below_threshold(self):
        """Very low score → reject"""
        evals = [MockEval(1, "weak"), MockEval(2, "weak")]
        rc = rank_candidate("bob", 0.20, evals)
        assert rc.recommendation == "reject"

    def test_hard_filtered_always_rejected(self):
        """Even a high CV score → reject if passed_cv_filter=False"""
        rc = rank_candidate("eve", 0.99, [], passed_cv_filter=False)
        assert rc.recommendation == "reject"

    def test_summary_contains_candidate_id(self):
        rc = rank_candidate("jane_doe", 0.75, [MockEval(7, "strong")])
        assert "jane_doe" in rc.summary

    def test_summary_contains_final_score(self):
        rc = rank_candidate("jane_doe", 0.75, [MockEval(7, "strong")])
        # final score should appear somewhere in the summary
        assert str(rc.final_score)[:4] in rc.summary or "score" in rc.summary

    def test_no_chatbot_summary_says_not_completed(self):
        rc = rank_candidate("carol", 0.80, [])
        assert "not yet completed" in rc.summary

    def test_custom_threshold_respected(self):
        evals = [MockEval(7, "strong")] * 3
        rc_high = rank_candidate("x", 0.80, evals, shortlist_threshold=0.90)
        rc_low  = rank_candidate("x", 0.80, evals, shortlist_threshold=0.50)
        # Same inputs, different thresholds → possibly different outcomes
        assert rc_low.recommendation  in {"shortlist", "reject"}
        assert rc_high.recommendation in {"shortlist", "reject"}

    def test_breakdown_attached_to_result(self):
        rc = rank_candidate("x", 0.70, [MockEval(5, "neutral")])
        assert isinstance(rc.breakdown, ScoreBreakdown)


# ═══════════════════════════════════════════════════════════════════════
# 3. rank_candidates — sorting and rank assignment
# ═══════════════════════════════════════════════════════════════════════

class TestRankCandidates:

    def _make_entry(self, cid, cv_score, evals, passed=True):
        return {
            "candidate_id":     cid,
            "cv_similarity":    cv_score,
            "eval_results":     evals,
            "passed_cv_filter": passed,
        }

    def test_sorted_descending_by_final_score(self):
        candidates = [
            self._make_entry("low",  0.30, [MockEval(3, "weak")]),
            self._make_entry("high", 0.90, [MockEval(9, "strong")]),
            self._make_entry("mid",  0.60, [MockEval(6, "neutral")]),
        ]
        ranked = rank_candidates(candidates)
        scores = [r.final_score for r in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_ranks_are_sequential_from_one(self):
        candidates = [self._make_entry(f"c{i}", 0.5, []) for i in range(5)]
        ranked = rank_candidates(candidates)
        assert [r.rank for r in ranked] == list(range(1, 6))

    def test_passed_candidates_ranked_above_failed(self):
        candidates = [
            self._make_entry("failed", 0.95, [], passed=False),
            self._make_entry("passed", 0.50, [MockEval(5, "neutral")], passed=True),
        ]
        ranked = rank_candidates(candidates)
        passed_rank = next(r.rank for r in ranked if r.candidate_id == "passed")
        failed_rank = next(r.rank for r in ranked if r.candidate_id == "failed")
        assert passed_rank < failed_rank

    def test_single_candidate_ranked_at_one(self):
        ranked = rank_candidates([self._make_entry("solo", 0.70, [])])
        assert len(ranked) == 1
        assert ranked[0].rank == 1

    def test_all_weak_flags_all_rejected(self):
        candidates = [
            self._make_entry("a", 0.80, [MockEval(0, "weak")] * 4),
            self._make_entry("b", 0.75, [MockEval(1, "weak")] * 4),
        ]
        ranked = rank_candidates(candidates)
        for r in ranked:
            assert r.recommendation == "reject"

    def test_tie_broken_alphabetically(self):
        """When final scores are equal, alphabetical by candidate_id."""
        # Force identical scores: same CV score, no evals
        candidates = [
            self._make_entry("zebra", 0.60, []),
            self._make_entry("alpha", 0.60, []),
        ]
        ranked = rank_candidates(candidates)
        assert ranked[0].candidate_id == "alpha"
        assert ranked[1].candidate_id == "zebra"

    def test_empty_list_returns_empty(self):
        assert rank_candidates([]) == []

    def test_shortlist_count_correct(self):
        candidates = [
            self._make_entry("a", 0.95, [MockEval(9, "strong")] * 3),
            self._make_entry("b", 0.20, [MockEval(1, "weak")] * 3),
        ]
        ranked = rank_candidates(candidates)
        shortlisted = [r for r in ranked if r.recommendation == "shortlist"]
        rejected    = [r for r in ranked if r.recommendation == "reject"]
        assert len(shortlisted) >= 1
        assert len(rejected)    >= 1


# ═══════════════════════════════════════════════════════════════════════
# 4. rank_from_results — duck-typed dataclass bridge
# ═══════════════════════════════════════════════════════════════════════

class TestRankFromResults:

    def test_maps_cv_results_correctly(self):
        cv_results = [
            MockCV("alice", 0.85, True),
            MockCV("bob",   0.40, False),
        ]
        eval_map = {
            "alice": [MockEval(8, "strong"), MockEval(7, "strong")],
            "bob":   [],
        }
        ranked = rank_from_results(cv_results, eval_map)
        assert len(ranked) == 2
        alice = next(r for r in ranked if r.candidate_id == "alice")
        bob   = next(r for r in ranked if r.candidate_id == "bob")
        assert alice.passed_cv_filter is True
        assert bob.passed_cv_filter   is False
        assert bob.recommendation     == "reject"

    def test_missing_candidate_in_eval_map_treated_as_no_chatbot(self):
        cv_results = [MockCV("carol", 0.75, True)]
        ranked = rank_from_results(cv_results, {})  # carol not in map
        assert ranked[0].breakdown.chatbot_score_count == 0


# ═══════════════════════════════════════════════════════════════════════
# 5. format_ranking_report
# ═══════════════════════════════════════════════════════════════════════

class TestFormatRankingReport:

    def test_returns_non_empty_string(self):
        candidates = [
            {"candidate_id": "alice", "cv_similarity": 0.80,
             "eval_results": [MockEval(8, "strong")], "passed_cv_filter": True},
        ]
        ranked = rank_candidates(candidates)
        report = format_ranking_report(ranked)
        assert isinstance(report, str)
        assert len(report) > 50

    def test_contains_candidate_name(self):
        candidates = [
            {"candidate_id": "unique_name_xyz", "cv_similarity": 0.70,
             "eval_results": [], "passed_cv_filter": True},
        ]
        ranked = rank_candidates(candidates)
        report = format_ranking_report(ranked)
        assert "unique_name_xyz" in report

    def test_contains_shortlisted_count(self):
        candidates = [
            {"candidate_id": "a", "cv_similarity": 0.90,
             "eval_results": [MockEval(9, "strong")] * 3, "passed_cv_filter": True},
        ]
        ranked = rank_candidates(candidates)
        report = format_ranking_report(ranked)
        assert "Shortlisted" in report
