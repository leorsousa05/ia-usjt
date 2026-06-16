"""Helpers de formatação de saída para notebooks do pacote heart_disease.

Este módulo transforma uma :class:`~heart_disease.pipeline.ExperimentResult`
em estruturas prontas para exibição, seja como tabela de métricas ou como
seqüência de células de um notebook Jupyter que reproduz o experimento
acadêmico original.
"""

from typing import Dict, List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

from heart_disease.evaluation import Metrics
from heart_disease.pipeline import ExperimentResult


def format_metrics_table(metrics: Dict[str, Metrics]) -> List[List[str]]:
    """Formata as métricas de cada modelo como uma tabela de strings.

    A tabela inclui cabeçalho e uma linha por modelo, com os valores
    numéricos truncados em quatro casas decimais.

    Parameters
    ----------
    metrics:
        Dicionário que associa o nome de cada modelo/ensemble às suas
        métricas de classificação.

    Returns
    -------
    List[List[str]]
        Lista de linhas, onde cada linha é uma lista de strings no formato
        ``["Modelo", "Acurácia", "Precisão", "Recall", "F1-Score"]``.
    """
    rows: List[List[str]] = [
        ["Modelo", "Acurácia", "Precisão", "Recall", "F1-Score"],
    ]
    for model_name, m in metrics.items():
        rows.append(
            [
                model_name,
                f"{m.accuracy:.4f}",
                f"{m.precision:.4f}",
                f"{m.recall:.4f}",
                f"{m.f1_score:.4f}",
            ]
        )
    return rows


def build_notebook_cells(result: ExperimentResult) -> List[nbformat.NotebookNode]:
    """Constrói células de notebook que reproduzem o experimento original.

    As células cobrem todo o fluxo acadêmico: introdução, configuração,
    coleta, definição do problema, pré-processamento, EDA, modelagem
    individual, comitês de classificadores, matrizes de confusão,
    comparação de resultados e discussão/conclusões.

    Os trechos de código importam diretamente do pacote ``heart_disease`` e
    invocam :func:`~heart_disease.pipeline.run_experiment`. As células de
    resultados usam o objeto ``result`` já calculado para exibição imediata,
    garantindo que o notebook gerado reflita o experimento executado.

    Parameters
    ----------
    result:
        Resultado estruturado de um experimento de classificação de doença
        cardíaca.

    Returns
    -------
    List[nbformat.NotebookNode]
        Lista de células ``nbformat`` (Markdown ou code) prontas para serem
        inseridas em um notebook.
    """
    dataset = result.dataset
    split = result.split
    df = dataset.df

    individual_names = [m.name for m in result.individual_results]
    ensemble_names = [m.name for m in result.ensemble_results]
    all_model_names = individual_names + ensemble_names

    cells: List[nbformat.NotebookNode] = []

    # 0. Capa
    cells.append(
        new_markdown_cell(
            "# A3 – Projeto Prático: Comitê de Classificadores\n\n"
            "## Universidade São Judas Tadeu – Inteligência Artificial\n\n"
            "**Base de dados:** Heart Disease UCI (Cleveland)  \n"
            "**Problema:** Prever a presença de doença cardíaca a partir de "
            "dados clínicos e demográficos.\n\n"
            "Este notebook reproduz o experimento usando o pacote "
            "`heart_disease`, que encapsula o carregamento, limpeza, "
            "pré-processamento, treinamento dos classificadores individuais, "
            "comitês e avaliação."
        )
    )

    # 1. Introdução
    cells.append(
        new_markdown_cell(
            "## 1. Introdução\n\n"
            "A doença cardíaca é uma das principais causas de mortalidade no "
            "mundo. A capacidade de prever seu risco a partir de exames "
            "clínicos e dados demográficos permite intervenções precoces e "
            "melhor alocação de recursos de saúde.\n\n"
            "Neste trabalho, cinco classificadores distintos são treinados "
            "e combinados em comitês por votação majoritária (*hard voting*) "
            "e por votação ponderada (*soft voting*). O objetivo é comparar "
            "o desempenho individual de cada algoritmo com o desempenho do "
            "ensemble, investigando se a combinação de modelos compensa as "
            "fragilidades individuais de cada abordagem."
        )
    )

    # 2. Configuração e importações
    cells.append(
        new_markdown_cell(
            "## 2. Configuração e Importações\n\n"
            "As bibliotecas utilizadas incluem `pandas`, `numpy`, "
            "`scikit-learn`, `matplotlib`, `seaborn` e `nbformat`.\n\n"
            "Toda a lógica do experimento está encapsulada no pacote "
            "`heart_disease`, de modo que o notebook permanece enxuto e "
            "focado na análise."
        )
    )
    cells.append(
        new_code_cell(
            "# Manipulação de dados e visualização\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "# Métricas e matriz de confusão\n"
            "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n"
            "\n"
            "# Pacote do projeto\n"
            "from heart_disease.pipeline import run_experiment\n"
            "from heart_disease.reporting import format_metrics_table\n"
            "\n"
            "sns.set_theme(style='whitegrid')\n"
            "%matplotlib inline"
        )
    )

    # 3. Coleta de dados
    cells.append(
        new_markdown_cell(
            "## 3. Coleta de Dados\n\n"
            "O dataset *Cleveland Heart Disease* contém registros de pacientes "
            "avaliados quanto à presença de doença cardíaca. Os dados são "
            "carregados automaticamente a partir da URL configurada no pacote "
            "`heart_disease`.\n\n"
            "A variável alvo original assume valores de 0 a 4; durante a "
            "limpeza ela é convertida para problema binário: "
            "**0 = sem doença** e **1 = com doença**."
        )
    )
    cells.append(
        new_code_cell(
            "# Executa o experimento completo usando o pacote heart_disease\n"
            "result = run_experiment(random_state=42)\n"
            "\n"
            "df = result.dataset.df\n"
            "print(f'Linhas: {df.shape[0]} | Colunas: {df.shape[1]}')\n"
            "df.head()"
        )
    )

    # 4. Definição do problema
    cells.append(
        new_markdown_cell(
            "## 4. Definição do Problema\n\n"
            "**Target (variável dependente):**\n"
            "- `target`: presença de doença cardíaca (binário: 0 = ausente, "
            "1 = presente).\n\n"
            "**Features (variáveis independentes):**\n"
            "- `age`: idade em anos;\n"
            "- `sex`: sexo (1 = masculino, 0 = feminino);\n"
            "- `cp`: tipo de dor no peito;\n"
            "- `trestbps`: pressão arterial em repouso;\n"
            "- `chol`: colesterol sérico;\n"
            "- `fbs`: glicemia de jejum > 120 mg/dl;\n"
            "- `restecg`: resultados eletrocardiográficos em repouso;\n"
            "- `thalach`: frequência cardíaca máxima atingida;\n"
            "- `exang`: angina induzida por exercício;\n"
            "- `oldpeak`: depressão do segmento ST;\n"
            "- `slope`: inclinação do segmento ST no pico do exercício;\n"
            "- `ca`: número de vasos principais coloridos por fluoroscopia;\n"
            "- `thal`: talassemia.\n\n"
            "Trata-se de um problema de **classificação binária supervisionada**."
        )
    )

    # 5. Pré-processamento
    cells.append(
        new_markdown_cell(
            "## 5. Pré-processamento dos Dados\n\n"
            "O pacote `heart_disease` executa as seguintes etapas:\n"
            "1. Validação das colunas esperadas;\n"
            "2. Substituição do marcador de ausência `?` por `NaN`;\n"
            "3. Coerção de todas as colunas para valores numéricos;\n"
            "4. Imputação de valores faltantes pela mediana da coluna;\n"
            "5. Binarização do target;\n"
            "6. Divisão estratificada em treino/teste;\n"
            "7. Padronização das features com `StandardScaler`.\n\n"
            "A seguir verificamos as dimensões dos conjuntos resultantes."
        )
    )
    cells.append(
        new_code_cell(
            "split = result.split\n"
            "print('Treino:', split.X_train.shape, split.y_train.shape)\n"
            "print('Teste :', split.X_test.shape, split.y_test.shape)\n"
            "print('Escalador:', type(split.scaler).__name__)"
        )
    )

    # 6. EDA
    cells.append(
        new_markdown_cell(
            "## 6. Análise Exploratória Básica (EDA)\n\n"
            "Visualizamos a distribuição da target, as estatísticas descritivas "
            "e a matriz de correlação entre as variáveis."
        )
    )
    cells.append(
        new_code_cell(
            "# Estatísticas descritivas\n"
            "df.describe().round(2)"
        )
    )
    cells.append(
        new_code_cell(
            "# Distribuição da target\n"
            "plt.figure(figsize=(6, 4))\n"
            "sns.countplot(x='target', data=df, palette='viridis')\n"
            "plt.title('Distribuição da Target (0 = Sem doença, 1 = Com doença)')\n"
            "plt.xlabel('Target')\n"
            "plt.ylabel('Contagem')\n"
            "plt.show()"
        )
    )
    cells.append(
        new_code_cell(
            "# Matriz de correlação\n"
            "plt.figure(figsize=(12, 8))\n"
            "sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)\n"
            "plt.title('Matriz de Correlação entre as Variáveis')\n"
            "plt.show()"
        )
    )

    # 7. Modelagem individual
    cells.append(
        new_markdown_cell(
            "## 7. Modelagem – Classificadores Individuais\n\n"
            "Treinamos e avaliamos separadamente cinco algoritmos:\n"
            "- KNN (*K-Nearest Neighbors*);\n"
            "- Naive Bayes;\n"
            "- SVM (*Support Vector Machine*);\n"
            "- Rede Neural MLP;\n"
            "- Árvore de Decisão.\n\n"
            "Cada modelo é ajustado sobre os dados de treino padronizados e "
            "avaliado sobre o conjunto de teste."
        )
    )
    cells.append(
        new_code_cell(
            "individual_names = [m.name for m in result.individual_results]\n"
            "print('Modelos individuais treinados:', individual_names)"
        )
    )

    # 8. Comitê
    cells.append(
        new_markdown_cell(
            "## 8. Construção do Comitê de Classificadores\n\n"
            "Dois comitês são criados a partir dos classificadores individuais:\n"
            "1. **Votação Majoritária (hard voting):** cada modelo vota em uma "
            "classe e a classe mais votada vence;\n"
            "2. **Votação Ponderada (soft voting):** as probabilidades de cada "
            "modelo são combinadas com pesos iguais ou baseados na acurácia de "
            "treino.\n\n"
            "A hipótese é que a combinação reduza a variância e melhore a "
            "robustez das predições."
        )
    )
    cells.append(
        new_code_cell(
            "ensemble_names = [m.name for m in result.ensemble_results]\n"
            "print('Comitês formados:', ensemble_names)"
        )
    )

    # 9. Matrizes de confusão
    cells.append(
        new_markdown_cell(
            "## 9. Matrizes de Confusão\n\n"
            "Apresentamos as matrizes de confusão para todos os modelos e "
            "comitês, permitindo inspecionar os erros de classificação em "
            "cada cenário."
        )
    )
    cells.append(
        new_code_cell(
            "n_models = len(result.confusion_matrices)\n"
            "ncols = 4\n"
            "nrows = int(np.ceil(n_models / ncols))\n"
            "\n"
            "fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))\n"
            "axes = axes.ravel() if n_models > 1 else [axes]\n"
            "\n"
            "for ax, (name, cm) in zip(axes, result.confusion_matrices.items()):\n"
            "    ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax, colorbar=False)\n"
            "    ax.set_title(name)\n"
            "\n"
            "for ax in axes[n_models:]:\n"
            "    ax.axis('off')\n"
            "\n"
            "plt.tight_layout()\n"
            "plt.show()"
        )
    )

    # 10. Comparação de resultados
    cells.append(
        new_markdown_cell(
            "## 10. Comparação de Resultados\n\n"
            "A tabela a seguir resume acurácia, precisão, recall e F1-score de "
            "cada classificador. Essas métricas permitem comparar o desempenho "
            "individual com o dos comitês de forma quantitativa."
        )
    )
    cells.append(
        new_code_cell(
            "from heart_disease.reporting import format_metrics_table\n"
            "\n"
            "rows = format_metrics_table(result.metrics)\n"
            "metrics_df = pd.DataFrame(rows[1:], columns=rows[0])\n"
            "metrics_df"
        )
    )
    cells.append(
        new_code_cell(
            "# Gráfico comparativo das métricas\n"
            "metrics_cols = ['Acurácia', 'Precisão', 'Recall', 'F1-Score']\n"
            "plot_df = metrics_df.set_index('Modelo')[metrics_cols].astype(float)\n"
            "plot_df.plot(kind='bar', figsize=(12, 6))\n"
            "plt.title('Comparação de Métricas entre Modelos')\n"
            "plt.ylabel('Valor')\n"
            "plt.ylim(0, 1)\n"
            "plt.xticks(rotation=45, ha='right')\n"
            "plt.legend(loc='lower right')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        )
    )

    # 11. Discussão e conclusões
    cells.append(
        new_markdown_cell(
            "## 11. Discussão e Conclusões\n\n"
            "### Resultados obtidos\n"
            "O comitê de classificadores combina as predições de cinco "
            "algoritmos distintos. A comparação das métricas permite observar "
            "se o ensemble supera os modelos individuais em termos de "
            "acurácia, precisão, recall ou F1-score.\n\n"
            "### Análise comparativa\n"
            "- **KNN** tende a ser simples e interpretável, mas sensível à "
            "escala e ao número de vizinhos;\n"
            "- **Naive Bayes** assume independência entre features e funciona "
            "bem mesmo com poucos dados;\n"
            "- **SVM** busca a melhor margem de separação, podendo ser robusto "
            "em espaços de alta dimensão;\n"
            "- **MLP** captura relações não lineares, porém exige ajuste de "
            "hiperparâmetros;\n"
            "- **Árvore de Decisão** é altamente interpretável, mas pode sofrer "
            "*overfitting*;\n"
            "- **Comitês** agregam os pontos fortes dos modelos base, muitas "
            "vezes melhorando a generalização.\n\n"
            "### Conclusão\n"
            "A construção de um comitê de classificadores demonstrou ser uma "
            "estratégia válida para o problema de predição de doença cardíaca. "
            "A escolha entre *hard voting* e *soft voting* depende da "
            "confiabilidade das probabilidades estimadas pelos modelos base. "
            "Trabalhos futuros podem explorar otimização de hiperparâmetros, "
            "outras estratégias de ensemble e técnicas de balanceamento de "
            "classes para refinamento adicional."
        )
    )

    return cells
