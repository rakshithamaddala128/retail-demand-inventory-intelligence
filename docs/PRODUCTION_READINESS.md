# Production readiness

This is an offline analytics project (scripts, notebook and CSV exports). It has no web app,
no users, no database server and no API keys, so the auth, API and database guardrails don't apply.
The checklist below covers the guardrails that do apply.

## Done
- [x] `.gitignore` written before the first commit. It covers `data/`, `*.zip`, `*.parquet`, `.env*`,
  key files and `kaggle.json`. **The M5 data is never committed** (competition rules forbid
  redistributing it).
- [x] No secrets are used by the code. A Kaggle API token, if you use one, stays in
  `~/.kaggle/kaggle.json` outside the repo, and the code never reads it.
- [x] Dependencies pinned in `requirements.txt` (all well-known PyPI packages).
- [x] Linter (`ruff`) configured and clean.
- [x] Unit tests for the core logic: ABC/XYZ, Syntetos-Boylan, WAPE/MAPE, safety stock/reorder
  point, inventory simulation, zero-streak detector. Plus an end-to-end smoke test on synthetic data.
- [x] Zip extraction only takes the three expected files, by exact name, which prevents zip-slip.
- [x] SQL placeholders are filled only with project paths from `config.py`, never with user input.
- [x] CI workflow (`.github/workflows/ci.yml`): lint, tests, `pip-audit` and a gitleaks secret scan.
- [x] Every assumption (lead time, service level, thresholds) lives in `src/utils/config.py` and is
  stated in the README.

- [x] Full pipeline verified on the real data: `python run_all.py` finishes in about 3 minutes.
  28 tests pass and lint is clean.
- [x] The smoke test redirects all outputs to a temp folder and checks that the real notebook is
  not overwritten.

## Analysis decisions that differ from the original brief (documented, deliberate)
- **Intermittency headline uses weekly buckets.** That gives 36.9% of SKUs; daily buckets give
  88.0%, and both are reported. The daily rule flags almost every product, so it isn't useful for
  setting policy.
- **Stock-out lost sales need a second, empirical check on top of Poisson.** That gives $829,635;
  Poisson alone gives $1,372,895, and both are reported. Demand is overdispersed (median
  variance/mean 2.19), so Poisson alone over-flags short gaps.

## Pending / accepted
- [ ] **Local pre-commit secret scanner (gitleaks).** Not installed locally yet; CI runs gitleaks on
  every push. To add it locally: install gitleaks and the `pre-commit` hook.
- [x] Dependabot version updates configured (`.github/dependabot.yml`: pip and GitHub Actions, weekly).
- [x] Reproducible results: aggregated prices and revenue are rounded in SQL and LightGBM runs in
  deterministic mode. Two full runs give identical result files.
- [ ] Protect the `main` branch (GitHub → Settings → Branches). This needs the repo owner's login,
  so it can't be done from the pipeline.
- [ ] Accepted risk: **Windows Smart App Control** blocked some compiled library files (SciPy,
  statsmodels) the first time they loaded, then allowed them. Nothing was bypassed. If a step
  fails with "An Application Control policy has blocked this file", simply rerun it.
- [ ] Note: a Jupyter kernel named "Python (retail-demand .venv)" was registered in the user's
  AppData so VS Code can run the notebook with the project's `.venv`. To remove it:
  `jupyter kernelspec uninstall rdi-venv`.
- [ ] The notebook generator script was a one-off helper and is not in the repo. Edit
  `notebooks/analysis.ipynb` directly from now on.
