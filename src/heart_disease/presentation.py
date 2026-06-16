"""Helpers de apresentação para slides e relatórios do pacote heart_disease.

Este módulo converte uma :class:`~heart_disease.pipeline.ExperimentResult`
num dicionário serializável (JSON-safe) contendo os principais elementos
acadêmicos do experimento: metadados do dataset, features, etapas de
pré-processamento, modelos, métricas e tópicos de discussão.
"""

from typing import Any, Dict, List

from heart_disease.pipeline import ExperimentResult
from heart_disease.reporting import format_metrics_table


def to_slide_context(result: ExperimentResult) -> Dict[str, Any]:
    """Monta um contexto serializável para geração de slides/relatórios.

    O dicionário retornado contém apenas tipos compatíveis com JSON
    (``str``, ``int``, ``float``, ``list``, ``dict``), de modo que possa ser
    consumido por templates Jinja2, bibliotecas de slides HTML/PDF ou
    serializado diretamente.

    Parameters
    ----------
    result:
        Resultado estruturado de um experimento de classificação de doença
        cardíaca.

    Returns
    -------
    Dict[str, Any]
        Dicionário com título, subtítulo, informações do dataset, lista de
        features, etapas de pré-processamento, nomes dos modelos, nomes dos
        comitês, linhas da tabela de métricas e *bullets* de discussão.
    """
    dataset = result.dataset
    df = dataset.df
    split = result.split

    feature_columns = [col for col in df.columns if col != dataset.target_column]
    individual_names = [m.name for m in result.individual_results]
    ensemble_names = [m.name for m in result.ensemble_results]

    metrics_rows = format_metrics_table(result.metrics)

    context: Dict[str, Any] = {
        "title": "A3 – Projeto Prático: Comitê de Classificadores",
        "subtitle": "Universidade São Judas Tadeu – Inteligência Artificial",
        "dataset_info": {
            "name": "Heart Disease UCI (Cleveland)",
            "records": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "features_count": len(feature_columns),
            "target_column": dataset.target_column,
            "train_records": int(split.X_train.shape[0]),
            "test_records": int(split.X_test.shape[0]),
            "test_percentage": round(
                split.X_test.shape[0] / df.shape[0] * 100, 2
            ),
        },
        "features": feature_columns,
        "preprocessing_steps": [
            "Validação das colunas esperadas do dataset Cleveland",
            "Substituição do marcador de ausência '?' por NaN",
            "Coerção de todas as colunas para valores numéricos",
            "Imputação de valores faltantes pela mediana de cada coluna",
            "Binarização do target (0 = sem doença, 1 = com doença)",
            "Divisão estratificada em treino/teste",
            "Padronização das features com StandardScaler",
        ],
        "model_names": individual_names,
        "ensemble_names": ensemble_names,
        "metrics_table": {
            "header": metrics_rows[0],
            "rows": metrics_rows[1:],
        },
        "discussion_bullets": [
            "O comitê de classificadores combina as predições de cinco algoritmos distintos.",
            "A comparação das métricas permite observar se o ensemble supera os modelos individuais.",
            "KNN é simples e interpretável, mas sensível à escala e ao número de vizinhos.",
            "Naive Bayes assume independência entre features e funciona bem com poucos dados.",
            "SVM busca a melhor margem de separação e é robusto em espaços de alta dimensão.",
            "MLP captura relações não lineares, mas exige ajuste cuidadoso de hiperparâmetros.",
            "Árvore de Decisão é altamente interpretável, mas pode sofrer overfitting.",
            "A escolha entre hard voting e soft voting depende da confiabilidade das probabilidades estimadas.",
        ],
    }

    return context
