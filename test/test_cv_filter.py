"""
tests/test_cv_filter.py - Unit tests for cv_filter.py (spaCy v2)

Covers:
  - PDF text extraction (mocked via pdfplumber)
  - spaCy helper extractors (skills, years, degree, titles)
  - hard-filter behavior
  - weighted-scoring pipeline integration in filter_and_rank_cvs
  - justification output (with and without score breakdown)
"""

import sys
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_filter import (
    extract_text_from_pdf,
    extract_attributes,
    passes_hard_filters,
    build_justification,
    filter_and_rank_cvs,
    CVScorer,
    ExtractedAttributes,
    ScoreBreakdown,
    _spacy_doc,
    _extract_skills_spacy,
    _extract_years_of_experience_spacy,
    _extract_highest_degree_spacy,
    _extract_job_titles_spacy,
)


STRONG_CV = """
Jane Doe - Senior Data Scientist
jane.doe@email.com

SUMMARY
Over 7 years of experience in machine learning and NLP. Proven track record
in deploying production ML models on AWS.

EDUCATION
PhD in Computer Science - MIT, 2017

EXPERIENCE
Senior Data Scientist | TechCorp | 2020 - present
Data Scientist | StartupXYZ | 2018 - 2020
Junior Data Scientist | ResearchLab | 2017 - 2018

SKILLS
Python, TensorFlow, PyTorch, SQL, Docker, Kubernetes, NLP, scikit-learn,
machine learning, deep learning, AWS, data analysis
"""

BORDERLINE_CV = """
Bob Smith - Junior Developer
bob.smith@email.com

EDUCATION
Bachelor of Science in Computer Science - State University, 2021

EXPERIENCE
Software Developer | SmallCo | 2021 - present

SKILLS
Python, SQL, git
"""

FAILING_CV = """
Alice Johnson - Marketing Assistant
alice@email.com

EDUCATION
High school diploma, 2019

EXPERIENCE
Sales assistant | RetailStore | 2020 - 2021

SKILLS
Microsoft Word, Excel, PowerPoint
"""

SAMPLE_JD = """
Senior Data Scientist position requiring 5+ years of experience.
Required: Python, machine learning, NLP, cloud deployment (AWS/GCP).
A PhD or Master's degree in Computer Science or related field is required.
"""


class TestExtractTextFromPdf:

    def test_returns_concatenated_page_text(self, tmp_path):
        page1 = MagicMock()
        page1.extract_text.return_value = "Page one content"
        page2 = MagicMock()
        page2.extract_text.return_value = "Page two content"

        fake_pdf = MagicMock()
        fake_pdf.pages = [page1, page2]
        fake_pdf.__enter__ = lambda s: fake_pdf
        fake_pdf.__exit__ = MagicMock(return_value=False)

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch("cv_filter.pdfplumber.open", return_value=fake_pdf):
            result = extract_text_from_pdf(pdf_path)

        assert result == "Page one content\nPage two content"

    def test_skips_empty_pages(self, tmp_path):
        page1 = MagicMock()
        page1.extract_text.return_value = "Real content"
        page2 = MagicMock()
        page2.extract_text.return_value = None
        page3 = MagicMock()
        page3.extract_text.return_value = ""

        fake_pdf = MagicMock()
        fake_pdf.pages = [page1, page2, page3]
        fake_pdf.__enter__ = lambda s: fake_pdf
        fake_pdf.__exit__ = MagicMock(return_value=False)

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF")

        with patch("cv_filter.pdfplumber.open", return_value=fake_pdf):
            result = extract_text_from_pdf(pdf_path)

        assert result == "Real content"

    def test_all_empty_pages_returns_empty_string(self, tmp_path):
        page = MagicMock()
        page.extract_text.return_value = None

        fake_pdf = MagicMock()
        fake_pdf.pages = [page]
        fake_pdf.__enter__ = lambda s: fake_pdf
        fake_pdf.__exit__ = MagicMock(return_value=False)

        pdf_path = tmp_path / "scan.pdf"
        pdf_path.write_bytes(b"%PDF")

        with patch("cv_filter.pdfplumber.open", return_value=fake_pdf):
            result = extract_text_from_pdf(pdf_path)

        assert result == ""


class TestSpacyHelpers:

    def test_extract_skills_spacy_detects_expected_skills(self):
        doc = _spacy_doc("I used Python, TensorFlow and SQL in production.")
        skills = _extract_skills_spacy(doc)
        assert "python" in skills
        assert "tensorflow" in skills
        assert "sql" in skills

    def test_extract_skills_spacy_is_case_insensitive(self):
        doc = _spacy_doc("PYTORCH and DOCKER are my tools.")
        skills = _extract_skills_spacy(doc)
        assert "pytorch" in skills
        assert "docker" in skills

    def test_extract_years_from_explicit_phrase(self):
        doc = _spacy_doc("I have 6 years of professional experience in data science.")
        years = _extract_years_of_experience_spacy(doc)
        assert years == 6.0

    def test_extract_years_from_range(self):
        doc = _spacy_doc("Data Scientist | CorpX | 2019 - 2022")
        years = _extract_years_of_experience_spacy(doc)
        assert years == 3.0

    def test_extract_years_takes_max_estimate(self):
        doc = _spacy_doc("8 years of experience. Engineer | OldCo | 2022 - present")
        years = _extract_years_of_experience_spacy(doc)
        assert years == 8.0

    def test_extract_years_merges_overlapping_ranges(self):
        doc = _spacy_doc("Role A | 2018 - 2021\nRole B | 2019 - 2022")
        years = _extract_years_of_experience_spacy(doc)
        assert years == 4.0

    def test_extract_highest_degree_detects_phd(self):
        doc = _spacy_doc("I have a Bachelor and a PhD in CS.")
        assert _extract_highest_degree_spacy(doc) in {"phd", "doctorate"}

    def test_extract_highest_degree_detects_master(self):
        doc = _spacy_doc("Master of Science, 2018")
        assert _extract_highest_degree_spacy(doc) == "master"

    def test_extract_highest_degree_none_when_absent(self):
        doc = _spacy_doc("Certified Yoga Instructor")
        assert _extract_highest_degree_spacy(doc) is None

    def test_extract_job_titles_from_trigger_pattern(self):
        doc = _spacy_doc("Position: Senior Data Scientist")
        titles = _extract_job_titles_spacy(doc)
        assert any("senior data scientist" in t.lower() for t in titles)

    def test_extract_job_titles_from_compound_scan(self):
        doc = _spacy_doc("I worked as a machine learning engineer at TechCorp.")
        titles = _extract_job_titles_spacy(doc)
        assert any("machine learning engineer" in t.lower() for t in titles)


class TestExtractAttributes:

    def test_extract_attributes_populates_fields(self):
        attrs = extract_attributes(STRONG_CV)
        assert isinstance(attrs.skills, list)
        assert attrs.years_of_experience > 0
        assert attrs.highest_degree in {"phd", "doctorate", "master", "mba", "bachelor", "associate", "high school", None}
        assert isinstance(attrs.job_titles, list)
        assert attrs.score_breakdown is None


class TestPassesHardFilters:

    @staticmethod
    def _attrs(years=0.0, degree=None):
        return ExtractedAttributes(
            skills=[],
            years_of_experience=years,
            highest_degree=degree,
            job_titles=[],
            raw_text="",
        )

    def test_passes_with_no_filters(self):
        passed, reason = passes_hard_filters(self._attrs(years=0.0, degree=None), 0.0, None)
        assert passed is True
        assert reason is None

    def test_fails_on_insufficient_experience(self):
        passed, reason = passes_hard_filters(self._attrs(years=2.0), 5.0, None)
        assert passed is False
        assert "2.0" in reason

    def test_passes_exact_experience(self):
        passed, _ = passes_hard_filters(self._attrs(years=5.0), 5.0, None)
        assert passed is True

    def test_fails_on_degree_too_low(self):
        passed, reason = passes_hard_filters(self._attrs(years=10.0, degree="bachelor"), 0.0, "phd")
        assert passed is False
        assert "bachelor" in reason

    def test_none_degree_fails_degree_requirement(self):
        passed, reason = passes_hard_filters(self._attrs(years=5.0, degree=None), 0.0, "bachelor")
        assert passed is False
        assert "no recognised degree" in reason


class TestFilterAndRankCvs:

    @staticmethod
    def _pdf_mock(text: str):
        page = MagicMock()
        page.extract_text.return_value = text
        pdf = MagicMock()
        pdf.pages = [page]
        pdf.__enter__ = lambda s: pdf
        pdf.__exit__ = MagicMock(return_value=False)
        return pdf

    @staticmethod
    def _breakdown_for(score: float) -> ScoreBreakdown:
        return ScoreBreakdown(
            skills_raw=score,
            experience_raw=score,
            degree_raw=score,
            titles_raw=score,
            skills_weighted=round(score * 0.45, 4),
            experience_weighted=round(score * 0.30, 4),
            degree_weighted=round(score * 0.15, 4),
            titles_weighted=round(score * 0.10, 4),
            final=round(score, 4),
        )

    def _run_pipeline(self, texts_and_scores, min_years=0.0, min_degree=None):
        """
        texts_and_scores: list[tuple[str, float]]
        Returns: (results, scorer_mock)
        """
        temp_paths: list[Path] = []
        text_by_path: dict[Path, str] = {}

        for text, _ in texts_and_scores:
            handle, tmp_name = tempfile.mkstemp(suffix=".pdf")
            os.close(handle)
            path = Path(tmp_name)
            temp_paths.append(path)
            text_by_path[path] = text

        try:
            score_by_text = {text: score for text, score in texts_and_scores}
            scorer = MagicMock(spec=CVScorer)

            def _score_with_breakdown(attrs, _jd):
                score = score_by_text[attrs.raw_text]
                return score, self._breakdown_for(score)

            scorer.score_with_breakdown.side_effect = _score_with_breakdown

            def _open_mock(path):
                return self._pdf_mock(text_by_path[Path(path)])

            with patch("cv_filter.pdfplumber.open", side_effect=_open_mock):
                results = filter_and_rank_cvs(
                    cv_paths=temp_paths,
                    job_description=SAMPLE_JD,
                    min_years_experience=min_years,
                    min_degree=min_degree,
                    scorer=scorer,
                )

            return results, scorer
        finally:
            for p in temp_paths:
                p.unlink(missing_ok=True)

    def test_passed_candidate_gets_weighted_breakdown(self):
        results, scorer = self._run_pipeline([(STRONG_CV, 0.87)], min_years=5.0, min_degree="master")
        assert len(results) == 1

        r = results[0]
        assert r.passed_filters is True
        assert r.similarity_score == pytest.approx(0.87)
        assert r.filter_failure_reason is None
        assert r.attributes.score_breakdown is not None
        assert r.attributes.score_breakdown.final == pytest.approx(0.87)

        scorer.score_with_breakdown.assert_called_once()

    def test_failed_candidate_skips_scorer(self):
        results, scorer = self._run_pipeline([(FAILING_CV, 0.91)], min_years=5.0, min_degree="master")
        assert len(results) == 1

        r = results[0]
        assert r.passed_filters is False
        assert r.similarity_score == 0.0
        assert r.filter_failure_reason is not None
        assert r.attributes.score_breakdown is None

        scorer.score_with_breakdown.assert_not_called()

    def test_passed_candidates_sorted_descending_by_score(self):
        results, _ = self._run_pipeline(
            [(STRONG_CV, 0.50), (BORDERLINE_CV, 0.80)],
            min_years=0.0,
            min_degree=None,
        )

        passed_scores = [r.similarity_score for r in results if r.passed_filters]
        assert passed_scores == sorted(passed_scores, reverse=True)

    def test_passed_candidates_come_before_failed_candidates(self):
        results, _ = self._run_pipeline(
            [(STRONG_CV, 0.80), (FAILING_CV, 0.95)],
            min_years=5.0,
            min_degree="master",
        )

        assert len(results) == 2
        assert results[0].passed_filters is True
        assert results[1].passed_filters is False

    def test_empty_text_pdf_treated_as_failed(self):
        results, scorer = self._run_pipeline([("", 0.99)], min_years=0.0, min_degree=None)
        assert len(results) == 1

        r = results[0]
        assert r.passed_filters is False
        assert "scanned" in r.justification.lower() or "no extractable" in r.justification.lower()
        scorer.score_with_breakdown.assert_not_called()


class TestBuildJustification:

    def test_passed_justification_contains_score(self):
        attrs = ExtractedAttributes(
            skills=["python", "machine learning"],
            years_of_experience=6.0,
            highest_degree="master",
            job_titles=["Data Scientist"],
            raw_text="",
        )
        text = build_justification("alice", attrs, 0.82, True, None)
        assert "alice" in text
        assert "0.82" in text

    def test_passed_justification_includes_breakdown_when_present(self):
        attrs = ExtractedAttributes(
            skills=["python"],
            years_of_experience=5.0,
            highest_degree="master",
            job_titles=["ML Engineer"],
            raw_text="",
            score_breakdown=ScoreBreakdown(
                skills_raw=0.9,
                experience_raw=1.0,
                degree_raw=0.67,
                titles_raw=0.8,
                skills_weighted=0.405,
                experience_weighted=0.3,
                degree_weighted=0.1005,
                titles_weighted=0.08,
                final=0.8855,
            ),
        )
        text = build_justification("alice", attrs, 0.8855, True, None)
        assert "[skills" in text
        assert "exp" in text
        assert "deg" in text
        assert "titles" in text

    def test_failed_justification_contains_reason(self):
        attrs = ExtractedAttributes(
            skills=[],
            years_of_experience=1.0,
            highest_degree=None,
            job_titles=[],
            raw_text="",
        )
        reason = "Requires 5+ years of experience; detected only 1.0."
        text = build_justification("bob", attrs, 0.0, False, reason)
        assert "bob" in text
        assert reason in text
