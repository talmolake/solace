"""Validation tests for review-ready report artifacts."""

from pathlib import Path

from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_feature_engineering_report_is_complete_four_page_draft():
    markdown_path = REPO_ROOT / "reports/feature_engineering_report.md"
    pdf_path = REPO_ROOT / "reports/final/feature_engineering_report.pdf"
    markdown = markdown_path.read_text(encoding="utf-8")
    reader = PdfReader(pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) == 4
    assert pdf_path.stat().st_size > 100_000
    assert markdown.count("<!-- PAGEBREAK -->") == 3
    assert "Review status" in pdf_text
    assert "Team review required" in pdf_text
    assert "TODO" not in markdown
    assert "TODO" not in pdf_text


def test_feature_engineering_report_names_required_evidence():
    markdown = (REPO_ROOT / "reports/feature_engineering_report.md").read_text(
        encoding="utf-8"
    )
    for filename in [
        "merge_validation_summary.csv",
        "feature_candidate_evidence.csv",
        "feature_redundancy.csv",
        "stationarity_results.csv",
        "lag_relationships.csv",
        "final_feature_decisions.csv",
        "leakage_audit.csv",
        "feature_dictionary.csv",
    ]:
        assert filename in markdown
