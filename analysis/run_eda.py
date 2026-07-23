"""Execute the preserved EDA notebook non-interactively from the repository root."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile


_RUNTIME_DIRECTORY = tempfile.TemporaryDirectory(prefix="team-solace-jupyter-")
RUNTIME_ROOT = Path(_RUNTIME_DIRECTORY.name)
os.environ.setdefault("IPYTHONDIR", str(RUNTIME_ROOT / "ipython"))
os.environ.setdefault("JUPYTER_CONFIG_DIR", str(RUNTIME_ROOT / "config"))
os.environ.setdefault("JUPYTER_DATA_DIR", str(RUNTIME_ROOT / "data"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(RUNTIME_ROOT / "runtime"))

import nbformat
from nbclient import NotebookClient


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "analysis" / "eda_feature_engineering.ipynb"


def execute_notebook(*, write: bool = False, timeout: int = 600) -> tuple[int, int]:
    """Execute all notebook cells; optionally persist refreshed cell outputs."""
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO_ROOT)}},
        allow_errors=False,
        record_timing=False,
    )
    executed = client.execute()
    code_cells = [
        cell for cell in executed.cells if cell.get("cell_type") == "code"
    ]
    completed_cells = [
        cell for cell in code_cells if cell.get("execution_count") is not None
    ]
    if write:
        nbformat.write(executed, NOTEBOOK_PATH)
    return len(code_cells), len(completed_cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="replace the tracked notebook outputs after a successful execution",
    )
    parser.add_argument("--timeout", type=int, default=600, help="per-cell timeout")
    args = parser.parse_args()
    total, completed = execute_notebook(write=args.write, timeout=args.timeout)
    if completed != total:
        raise RuntimeError(f"Only {completed} of {total} code cells completed")
    mode = "and wrote outputs" if args.write else "without rewriting the notebook"
    print(f"Executed {completed}/{total} EDA code cells {mode}.")


if __name__ == "__main__":
    main()
