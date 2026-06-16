# Spec Delta: Heart-Disease Classifier Refactor

## Current State
The repository root contains all source code, generators, and final artifacts mixed together:

```
/home/arch/codes/usjt-AI/
├── .git/
├── README.md
├── projeto_comite_classificadores.ipynb   # executed notebook
├── relatorio_comite_classificadores.pdf   # generated PDF
├── slides_apresentacao.html               # static Reveal.js slides
├── gerar_notebook.py                      # notebook generator
├── gerar_relatorio.py                     # PDF generator
└── abrir_slides.py                        # local HTTP server
```

- `gerar_notebook.py` builds the notebook by concatenating Markdown and code strings. The code strings duplicate the ML pipeline.
- `gerar_relatorio.py` hard-codes paragraphs, metrics, and table data.
- `slides_apresentacao.html` is a static HTML file with content duplicated from the report.
- There is no package structure, no tests, and no dependency manifest.

## Changes

### ADDED
- `src/heart_disease/` — main Python package.
  - `__init__.py` — package version and public API marker.
  - `config.py` — constants: URL, column names, random seed, test size, model hyper-parameters.
  - `data.py` — data loading and persistence (`load_heart_disease_data`).
  - `preprocessing.py` — cleaning, missing-value imputation, target binarization, train/test split, scaling.
  - `models.py` — model registry and ensemble builders (Strategy pattern).
  - `evaluation.py` — metric calculation and confusion matrices.
  - `reporting.py` — helpers used by `gerar_relatorio.py` (text blocks, metric table formatting).
  - `presentation.py` — data adaptor used by the slide generator.
  - `pipeline.py` — high-level orchestrator that runs the full experiment and returns results.
- `tests/` — pytest test suite.
  - `test_data.py`, `test_preprocessing.py`, `test_models.py`, `test_evaluation.py`, `test_pipeline.py`.
- `requirements.txt` — pinned runtime dependencies.
- `pyproject.toml` — minimal project metadata and pytest configuration.
- `scripts/` — entry-point scripts (optional home for `gerar_notebook.py`, `gerar_relatorio.py`, `abrir_slides.py`).
- `specs/decisions/001-why-modular-monolith.md` — ADR justifying the modular-monolith approach.

### MODIFIED
- `gerar_notebook.py` → imports from `src.heart_disease.*` and builds notebook cells from functions instead of inline code strings.
- `gerar_relatorio.py` → imports metric table and text helpers from `src.heart_disease.reporting`; reads actual results from `pipeline.run_experiment()`.
- `README.md` → updated installation and execution instructions; explains the new package layout.
- `slides_apresentacao.html` → regenerated from a Jinja2 template fed by `pipeline.run_experiment()` results (content preserved).

### REMOVED
- Nothing is deleted; old artifact files remain available. Only the generator scripts change.

## Migration Notes
1. Install dependencies from `requirements.txt`.
2. Run `python -m pytest` to verify the new package.
3. Run `python gerar_notebook.py` and `python gerar_relatorio.py` to regenerate artifacts.
4. Compare regenerated metrics with the reference table; they must match within `1e-3`.

## Backward Compatibility
- Non-breaking for consumers of final artifacts (PDF, HTML, notebook).
- The repository layout changes; any external scripts that imported from the root will break, but no such consumers exist today.
