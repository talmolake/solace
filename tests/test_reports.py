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


def test_model_comparison_pre_handoff_draft_is_evidence_based():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    assert "TODO" not in markdown
    for expected_value in ["RMSE 6.021", "RMSE 4.368", "MAE 3.113", "MASE 0.768"]:
        assert expected_value in markdown
    for evidence_file in [
        "evaluation_folds.csv",
        "seasonal_naive_fold_metrics.csv",
        "classical_fold_metrics.csv",
        "classical_summary_metrics.json",
        "classical_hyperparameters.json",
        "classical_backtest_predictions.csv",
    ]:
        assert evidence_file in markdown


def test_model_comparison_keeps_dl_and_final_decision_pending():
    markdown = (REPO_ROOT / "reports/model_comparison_report.md").read_text(
        encoding="utf-8"
    )
    for pending_section in [
        "Final DL architecture",
        "DL hyperparameters",
        "DL training results",
        "DL residual diagnostics",
        "Final winner",
        "Final conclusion",
    ]:
        assert f"**{pending_section}:** Pending" in markdown
    assert "it is not the final project winner" in markdown
