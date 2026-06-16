# Proposal: Refactor Heart-Disease Classifier into a Modular Architecture

## Status
- **State:** active
- **Created:** 2026-06-16
- **Author:** @loop-engineering-agents

## Problem Statement
The current `/home/arch/codes/usjt-AI` project is a successful academic A3 assignment, but its code is monolithic and hard to maintain:

- All machine-learning logic is embedded in a single Jupyter notebook (`projeto_comite_classificadores.ipynb`) and duplicated as inline code strings in `gerar_notebook.py`.
- The PDF report (`gerar_relatorio.py`) hard-codes results, text, and formatting in one file.
- The slide HTML is hand-written/static and not generated from a shared data source.
- There is no `src/` package, no tests, no dependency manifest (`requirements.txt`/`pyproject.toml`), no CI, and no separation of concerns.

This makes the project brittle: a change in the pre-processing step must be edited in multiple places, there is no automated way to verify correctness, and the codebase does not demonstrate software-engineering best practices expected in a "well-built architecture".

## Goals
1. **Modularity:** Extract the ML pipeline into reusable, single-responsibility Python packages.
2. **Single source of truth:** Notebook, PDF report, and slides must consume the same pipeline and results instead of duplicating logic.
3. **Testability:** Add unit and integration tests for data loading, pre-processing, model training, and evaluation.
4. **Reproducibility:** Keep a deterministic pipeline (`random_state=42`, pinned dependencies).
5. **Preservation:** Maintain the existing scientific results and the ability to regenerate all final artifacts.

## Non-Goals
- Changing algorithms, hyper-parameters, or the dataset.
- Adding new models beyond the existing five + two ensembles.
- Building a web API, CLI, or production deployment.
- Refactoring the static HTML slide content into a dynamic renderer (we will keep HTML static but generate it from a template/data file).

## Constraints
- Stack: Python 3.10+ only.
- Keep existing dependencies: pandas, numpy, scikit-learn, matplotlib, seaborn, fpdf2, jupyter, nbformat.
- Must run offline after the dataset is downloaded once.
- Must preserve exact academic deliverables: notebook, PDF, HTML slides, README.
- The repository already contains committed artifacts (`.ipynb`, `.pdf`, `.html`) that should not be deleted.

## Risks
| Risk | Impact | Mitigation |
|------|--------|------------|
| Refactor changes reproduced metrics | High | Lock `random_state` in every stochastic step; add regression test that asserts metrics match the current reference table within tolerance. |
| Notebook diff becomes noisy | Medium | Generate notebook from code via `gerar_notebook.py` using `nbformat`; avoid embedding large outputs in version control or keep the executed notebook as a build artifact. |
| New package structure breaks import paths | Medium | Use a `src/` layout with a single package name; add a small smoke test that imports every public module. |
| Engineer over-engineers the solution | Medium | Keep architecture as a modular monolith; no microservices, no ORM, no complex configuration framework. |

## Success Criteria
- [ ] `src/heart_disease/` package exists with modules for data, features, models, evaluation, reporting, and presentation.
- [ ] `gerar_notebook.py` imports from the package and produces an equivalent notebook.
- [ ] `gerar_relatorio.py` imports from the package and produces an equivalent PDF.
- [ ] `abrir_slides.py` continues to serve the regenerated `slides_apresentacao.html`.
- [ ] `requirements.txt` or `pyproject.toml` lists dependencies with pinned versions.
- [ ] `tests/` directory contains passing unit and integration tests.
- [ ] Regenerated artifacts match reference metrics (±0.001 tolerance) and original text content.
