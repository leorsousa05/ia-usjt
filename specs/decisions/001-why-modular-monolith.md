# ADR 001: Modular Monolith for the Heart-Disease Classifier Project

## Status
Accepted

## Context
The project is a single academic assignment that currently combines data loading, preprocessing, modeling, evaluation, report generation, and slide generation in a few flat files. The user asked to "reorganize the code and create a well-built code architecture."

We evaluated three architectural styles:

1. **Keep flat scripts** — minimal change, but does not solve duplication or testability.
2. **Modular monolith** — split into a single package with clear modules; generators remain thin scripts.
3. **Clean Architecture / Hexagonal** — introduce ports, adapters, domain services; adds boilerplate without proportional value for a tiny academic codebase.

## Decision
Adopt a **modular monolith** with a `src/heart_disease/` package.

- Domain modules (`data`, `preprocessing`, `models`, `evaluation`) are independent of presentation.
- `pipeline.py` orchestrates the experiment and returns a typed `ExperimentResult`.
- Notebook, PDF, and HTML generators depend only on `pipeline` and formatting helpers.
- No external interfaces (HTTP, CLI, database) are introduced.

## Consequences

### Positive
- Clear separation of concerns.
- Easy to test each pipeline stage in isolation.
- Single source of truth for metrics and text content.
- Low cognitive overhead; a student can understand the entire structure in minutes.

### Negative
- Less rigid boundaries than Clean Architecture; some cross-module imports exist (e.g., `pipeline` imports all modules).
- Not designed for horizontal scaling or microservice decomposition.

## Alternatives Considered
- **Clean Architecture with use cases and repositories:** rejected as overkill for 303 rows and no persistence layer.
- **Flat script refactor:** rejected because it does not address maintainability or duplication.
