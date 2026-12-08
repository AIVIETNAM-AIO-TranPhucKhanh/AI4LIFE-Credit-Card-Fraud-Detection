"""Run the public synthetic course notebook with the locked test environment."""

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    path = Path("notebooks/01-synthetic-core.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    with TemporaryDirectory(prefix="ai4life-ci-notebook-") as folder:
        script = Path(folder) / "course.py"
        script.write_text("\n\n".join(cells) + "\n", encoding="utf-8")
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
