"""Tidy the notebooks in course/ before committing: drop widget state and per-cell timing metadata.

Widget state makes notebooks large and can stop GitHub from rendering them. The saved plots and printed output stay.
Run after re-executing a notebook:  uv run python scripts/clean_notebooks.py
"""
from pathlib import Path

import nbformat

root = Path(__file__).resolve().parent.parent
for path in sorted((root / "course").rglob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nb.metadata.pop("widgets", None)
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
    nbformat.validate(nb)
    nbformat.write(nb, path)
    print("cleaned", path.relative_to(root).as_posix())
