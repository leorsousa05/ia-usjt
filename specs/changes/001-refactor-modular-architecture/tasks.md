# Tasks: Refactor Heart-Disease Classifier into a Modular Architecture

## Setup
- [x] Create `src/heart_disease/` package directory structure.
- [x] Create `tests/` directory and `conftest.py` fixtures.
- [x] Create `requirements.txt` and `pyproject.toml`.
- [x] Initialize `.spec.yaml` status as `active`.

## Core Package Implementation
- [x] `src/heart_disease/config.py` — constants and model hyper-parameters.
- [x] `src/heart_disease/data.py` — `load_heart_disease_data()` with error handling.
- [x] `src/heart_disease/preprocessing.py` — clean, impute, split, scale.
- [x] `src/heart_disease/models.py` — model factory and ensemble builder.
- [x] `src/heart_disease/evaluation.py` — metrics and confusion matrices.
- [x] `src/heart_disease/pipeline.py` — `run_experiment()` orchestrator.
- [x] `src/heart_disease/reporting.py` — text and table helpers for PDF/notebook.
- [x] `src/heart_disease/presentation.py` — slide data adaptor.

## Generator Refactoring
- [x] Refactor `gerar_notebook.py` to import from `heart_disease` package.
- [x] Refactor `gerar_relatorio.py` to import from `heart_disease` package.
- [x] Create `gerar_slides.py` to regenerate `slides_apresentacao.html` from a template.
- [x] Update `abrir_slides.py` if file paths change.

## Testing
- [x] Unit test `data.load_heart_disease_data()` shape and column names.
- [x] Unit test `preprocessing.clean_dataset()` missing-value handling and target binarization.
- [x] Unit test `preprocessing.split_and_scale()` stratification and scaling behavior.
- [x] Unit test `models.create_individual_models()` returns all five estimators.
- [x] Unit test `models.create_ensemble()` returns hard and soft voting classifiers.
- [x] Unit test `evaluation.evaluate_predictions()` against known arrays.
- [x] Integration test `pipeline.run_experiment()` matches reference metrics within `1e-3`.
- [x] Smoke test all public modules import without errors.

## Verification
- [x] Run `python -m pytest` — all tests pass.
- [x] Run `python gerar_notebook.py` — notebook is produced and can be executed.
- [x] Run `python gerar_relatorio.py` — PDF is produced.
- [x] Run `python gerar_slides.py` — HTML is produced.
- [x] Compare regenerated metrics to reference table; confirm tolerance.
- [x] Run `python abrir_slides.py` — local server starts and serves slides.

## Documentation
- [x] Update `README.md` with new package layout and commands.
- [x] Add module docstrings to every public function.
- [x] Update `specs/living/` with the merged architecture spec after completion.
- [x] Update `specs/decisions/001-why-modular-monolith.md` if decisions change.

## Completion
- [x] Set `.spec.yaml` status to `completed`.
- [x] Archive change folder to `specs/archive/2026-06-16-001-refactor-modular-architecture/`.
- [x] Update `Journal/loop-engineering-agents.md` under `## Specs / ### Archived`.
