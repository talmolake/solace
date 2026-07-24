"""Documentation and reproducibility guardrails."""

from pathlib import Path

from scripts.verify_reproducibility import verify


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_requested_documentation_exists_without_placeholders():
    paths = [
        "docs/project_overview.md",
        "docs/data_and_feature_journey.md",
        "docs/model_development_log.md",
        "docs/architecture.md",
        "docs/reproducibility.md",
        "docs/figure_manifest.md",
    ]
    for relative_path in paths:
        text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "TODO" not in text
        assert len(text) > 500


def test_reproducibility_manifest_matches_repository():
    passed = verify()
    assert len(passed) >= 30


def test_readme_exposes_completed_final_forecast_and_hcp_linkage():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "does not rebuild the five raw sources" in readme
    assert "python models/classical_model.py" in readme
    assert "python models/deep_learning_model.py" in readme
    assert "python models/compare_models.py" in readme
    assert "python reports/generate_reports.py --report model-comparison" in readme
    assert "python models/generate_best_forecast.py" in readme
    assert "Final model comparison | Complete" in readme
    assert "2024 forecast | Complete and approved" in readme
    assert "Human-capital linkage | Complete and approved" in readme
    assert "Final reports | Complete and submission-ready" in readme
    assert "HCP projection" in readme
    assert "python models/hcp_linkage.py" in readme
    assert "python reports/generate_reports.py --report hcp" in readme
    assert "HCP projection:** complete and approved" in readme
    assert "final_2024_forecast.csv" in readme
    assert "python scripts/verify_reproducibility.py" in readme
    assert "python -m pytest -q -p no:cacheprovider" in readme
    assert "requirements.txt" in readme
    assert "requirements-dl.txt" in readme


def test_every_retained_analytical_figure_has_manifest_lineage():
    manifest = (REPO_ROOT / "docs/figure_manifest.md").read_text(encoding="utf-8")
    retained = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "outputs/figures").rglob("*.png")
    ]
    assert len(retained) == 23
    for relative_path in retained:
        assert relative_path in manifest


def test_mermaid_sources_and_svg_exports_exist():
    architecture = (REPO_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    assert architecture.count("```mermaid") == 2
    for diagram in ["forecast_pipeline", "system_layers"]:
        source = REPO_ROOT / "docs/diagrams" / f"{diagram}.mmd"
        export = REPO_ROOT / "docs/diagrams" / f"{diagram}.svg"
        assert source.read_text(encoding="utf-8").startswith("flowchart")
        assert export.stat().st_size > 1_000
        assert export.read_text(encoding="utf-8").lstrip().startswith("<svg")
