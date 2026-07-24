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


def test_model_comparison_report_is_complete_five_page_draft():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    pdf_path = REPO_ROOT / "reports/final/model_comparison_report.pdf"
    reader = PdfReader(pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) == 5
    assert pdf_path.stat().st_size > 250_000
    assert markdown.count("<!-- PAGEBREAK -->") == 4
    assert "TODO" not in markdown
    assert "TODO" not in pdf_text
    assert "DRAFT" in pdf_text
    for expected_value in ["4.368", "4.221", "3.35%", "30", "0.529", "0.387"]:
        assert expected_value in markdown
    for evidence_file in [
        "model_comparison.csv",
        "model_fold_comparison.csv",
        "paired_error_analysis.csv",
        "model_selection_decision.json",
    ]:
        assert evidence_file in markdown


def test_model_comparison_records_qualified_selection_and_forecast_gate():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    assert "compact LSTM is selected" in markdown
    assert "not a claim that LSTM is statistically superior" in markdown
    assert "does not authorize or contain the January-December 2024 forecast" in markdown
    assert "2022-2023" in markdown
    assert "seed sensitivity" in markdown.lower()
    assert "residual autocorrelation" in markdown.lower()


def test_hcp_report_is_complete_two_page_memo():
    markdown = (REPO_ROOT / "reports/hcp_linkage_memo.md").read_text(encoding="utf-8")
    pdf_path = REPO_ROOT / "reports/final/hcp_linkage_memo.pdf"
    reader = PdfReader(pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) == 2
    assert markdown.count("<!-- PAGEBREAK -->") == 1
    assert "TODO" not in markdown
    assert "TODO" not in pdf_text
    assert "TEAM SOLACE" in pdf_text
    assert "exploratory Botswana-specific estimate" in pdf_text
