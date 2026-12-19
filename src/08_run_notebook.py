"""Step 8: re-run notebooks/analysis.ipynb so its tables, charts and takeaways match the latest results.

The notebook only reads the small result files written by steps 01-07 (it does no heavy work).
When the reports folder is redirected (the synthetic smoke test does this), the executed copy is
saved there instead, so a test run never overwrites the real notebook.
"""

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

from utils import config

NOTEBOOK = config.PROJECT_ROOT / "notebooks" / "analysis.ipynb"


def main() -> None:
    redirected = config.REPORTS_DIR.resolve() != (config.PROJECT_ROOT / "reports").resolve()
    target = config.REPORTS_DIR / "analysis.ipynb" if redirected else NOTEBOOK
    nb = nbformat.read(NOTEBOOK, as_version=4)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(NOTEBOOK.parent)}})
    nbformat.write(nb, target)
    print(f"Executed {NOTEBOOK.name}: {len(nb.cells)} cells -> {target}")


if __name__ == "__main__":
    main()
