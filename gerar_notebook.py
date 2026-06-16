"""Gerador do notebook do projeto usando o pacote heart_disease."""

import nbformat as nbf

from heart_disease.pipeline import run_experiment
from heart_disease.reporting import build_notebook_cells


def main() -> None:
    result = run_experiment()

    nb = nbf.v4.new_notebook()
    nb.cells = build_notebook_cells(result)

    output_path = "projeto_comite_classificadores.ipynb"
    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Notebook criado com sucesso: {output_path}")


if __name__ == "__main__":
    main()
