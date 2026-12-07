"""Check notebooks and required project files."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
required = [
    "README.md", "pyproject.toml", "docs/rapport.md",
    "slides/presentation.md", "results/figures/training_curves.svg",
    "results/validation_summary.csv",
]
for name in required:
    if not (ROOT / name).is_file():
        raise SystemExit(f"Missing file: {name}")
for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nbformat.validate(nbformat.read(path, as_version=4))
    print(f"OK {path.name}")
print("Project file checks passed")
