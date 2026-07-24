"""Validation tests for submission-ready report artifacts."""

from pathlib import Path

from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_feature_engineering_report_is_complete_and_within_four_pages():
    markdown_path = REPO_ROOT / "reports/feature_engineering_report.md"
    pdf_path = REPO_ROOT / "reports/final/feature_engineering_report.pdf"
    markdown = markdown_path.read_text(encoding="utf-8")
    reader = PdfReader(pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert 1 <= len(reader.pages) <= 4
    assert pdf_path.stat().st_size > 100_000
    assert markdown.count("<!-- PAGEBREAK -->") == 3
    assert "Submission status" in pdf_text
    assert "Team review required" not in pdf_text
    assert "DRAFT" not in pdf_text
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


def test_model_comparison_report_is_complete_and_within_five_pages():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    pdf_path = REPO_ROOT / "reports/final/model_comparison_report.pdf"
    reader = PdfReader(pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert 1 <= len(reader.pages) <= 5
    assert pdf_path.stat().st_size > 250_000
    assert markdown.count("<!-- PAGEBREAK -->") == 4
    assert "TODO" not in markdown
    assert "TODO" not in pdf_text
    assert "DRAFT" not in pdf_text
    assert "Team review required" not in pdf_text
    for expected_value in ["4.368", "4.221", "3.35%", "30", "0.529", "0.387"]:
        assert expected_value in markdown
    for evidence_file in [
        "model_comparison.csv",
        "model_fold_comparison.csv",
        "paired_error_analysis.csv",
        "model_selection_decision.json",
    ]:
        assert evidence_file in markdown


def test_model_comparison_records_qualified_final_selection_and_configuration():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    assert "compact LSTM is selected" in markdown
    assert "not a claim that LSTM is statistically superior" in markdown
    assert "does not establish statistical superiority over SARIMA" in markdown
    assert "ADF and KPSS testing produced mixed evidence" in markdown
    assert "Data-snooping protection is preserved" in markdown
    assert "final_2024_forecast_metadata.json" in markdown
    for expected_configuration in [
        "Sequence length | 12",
        "LSTM layers | 1",
        "Hidden units | 16",
        "Dropout | 0.2",
        "Optimiser | Adam",
        "Learning rate | 0.001",
        "Weight decay | 0.0001",
        "Batch size | 16",
        "Maximum epochs | 300",
        "Early-stopping patience | 20",
        "Predefined seed | 2026",
    ]:
        assert expected_configuration in markdown
    for stale_text in [
        "selected for Phase 10 review",
        "No final 2024 forecast has been generated",
        "has not been retrained",
        "Phase 10 gate",
    ]:
        assert stale_text not in markdown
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
