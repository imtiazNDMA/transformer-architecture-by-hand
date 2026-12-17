"""Rebuild student/ from course/: drop instructor cells, blank the solutions, clear outputs.

Run from anywhere:  uv run python scripts/make_student.py
"""
import re
import shutil
from pathlib import Path

import nbformat

SOLUTION = re.compile(r"^([ \t]*)### SOLUTION\n.*?### END SOLUTION", re.M | re.S)
root = Path(__file__).resolve().parent.parent
source, target = root / "course", root / "student"

shutil.rmtree(target, ignore_errors=True)              # student/ is generated, so start clean
for path in sorted(source.rglob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nb.cells = [c for c in nb.cells if "instructor" not in c.metadata.get("tags", [])]
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = SOLUTION.sub(r"\1pass  # TODO: your code here", cell.source)
            cell.outputs, cell.execution_count = [], None
            cell.metadata.pop("execution", None)
        assert "SOLUTION" not in cell.source, f"unmatched solution marker in {path.name}"
    nb.metadata.pop("widgets", None)
    out = target / path.relative_to(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    print("wrote", out.relative_to(root).as_posix())

(target / "README.md").write_text(
    "# Student notebooks\n\n"
    "Same notebooks as [`course/`](../course), with the exercises blank and no saved outputs. "
    "Start here if you want to solve the exercises yourself; check your work against `course/` afterwards.\n\n"
    "These files are **generated** by `scripts/make_student.py`. Do not edit them; edit `course/` and regenerate.\n",
    encoding="utf-8",
)
