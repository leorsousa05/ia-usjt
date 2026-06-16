# A3 – Projeto Prático: Comitê de Classificadores

**Universidade São Judas Tadeu**  
**Disciplina:** Inteligência Artificial  
**Avaliação:** A3 – Projeto Prático  
**Data da apresentação:** 09/06/2026

---

## 📑 Sumário

- [Sobre o projeto](#-sobre-o-projeto)
- [Entregáveis](#-entregáveis)
- [Como executar](#-como-executar)
- [Modelos implementados](#-modelos-implementados)
- [Principais resultados](#-principais-resultados)
- [Notas](#-notas)
- [Perguntas e Respostas](#-perguntas-e-respostas-qa)
- [Aviso](#-aviso)

---

## 📋 Sobre o projeto

Este projeto implementa um pipeline completo de aprendizado supervisionado para predição de doença cardíaca utilizando um comitê de classificadores (ensemble). Foram treinados cinco algoritmos individuais e dois comitês, comparados com métricas de classificação.

**Base de dados:** [Heart Disease UCI (Cleveland)](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci)

---

## 📦 Entregáveis

| Arquivo | Descrição |
|---|---|
| `projeto_comite_classificadores.ipynb` | Notebook Jupyter completo e executado |
| `relatorio_comite_classificadores.pdf` | Relatório em PDF com as 9 seções exigidas |
| `slides_apresentacao.html` | Slides de apresentação (abrir no navegador) |
| `gerar_notebook.py` | Script auxiliar que gera o notebook a partir do pacote |
| `gerar_relatorio.py` | Script auxiliar que gera o relatório PDF a partir do pacote |
| `gerar_slides.py` | Script auxiliar que gera os slides HTML a partir do pacote |
| `prever_paciente.py` | Script de predição individual para um novo paciente |

## 🏗️ Arquitetura

O projeto foi reorganizado em um pacote Python modular (`src/heart_disease/`) para separar responsabilidades e facilitar testes:

```
src/heart_disease/
├── config.py          # constantes e hiper-parâmetros
├── data.py            # carregamento dos dados
├── preprocessing.py   # limpeza, imputação, split e padronização
├── models.py          # fábrica de modelos e ensembles
├── evaluation.py      # métricas e matrizes de confusão
├── pipeline.py        # orquestração do experimento
├── reporting.py       # formatação de tabelas e células do notebook
└── presentation.py    # adaptador de dados para os slides
```

Os scripts `gerar_*.py` consomem `pipeline.run_experiment()` como única fonte de verdade, eliminando a duplicação de código entre notebook, PDF e slides.

---

## 🚀 Como executar

### Requisitos

- Python 3.10+
- pip

### Instalação das dependências

```bash
pip install -r requirements.txt
```

### Executar os testes

```bash
python3 -m pytest
```

### Executar o pipeline completo

```bash
PYTHONPATH=src python3 -c "from heart_disease.pipeline import run_experiment; print(run_experiment().metrics)"
```

### Executar o notebook

```bash
jupyter notebook projeto_comite_classificadores.ipynb
```

Ou convertê-lo para HTML/PDF:

```bash
jupyter nbconvert --to html projeto_comite_classificadores.ipynb
```

### Regenerar os artefatos

```bash
PYTHONPATH=src python3 gerar_notebook.py
PYTHONPATH=src python3 gerar_relatorio.py
PYTHONPATH=src python3 gerar_slides.py
```

### Abrir os slides

> ⚠️ **Não abra o arquivo diretamente pelo disco** (`file://`), pois o navegador bloqueia recursos externos e extensões podem causar erros. Use um servidor local.

#### Opção 1: via terminal

```bash
python3 -m http.server 8000
```

Depois acesse: **http://localhost:8000/slides_apresentacao.html**

#### Opção 2: script automático

```bash
python3 abrir_slides.py
```

Esse comando inicia o servidor e abre o navegador automaticamente.

### Fazer predição para um novo paciente

```bash
python3 prever_paciente.py
```

Esse script treina os modelos, cria os comitês e mostra a predição de cada classificador para dois pacientes de exemplo (um sem doença e um com doença cardíaca). Para testar com outros valores, edite a seção `pacientes_exemplo` no arquivo `prever_paciente.py`.

---

## 🧠 Modelos implementados

- K-Nearest Neighbors (KNN)
- Naive Bayes Gaussiano
- Support Vector Machine (SVM)
- Rede Neural MLP
- Árvore de Decisão
- Comitê Hard Voting (votação majoritária)
- Comitê Soft Voting (votação ponderada)

---

## 📊 Principais resultados

| Modelo | Acurácia | Precisão | Recall | F1-Score |
|---|---|---|---|---|
| KNN | 0,8852 | 0,8000 | 1,0000 | 0,8889 |
| Naive Bayes | 0,8689 | 0,7941 | 0,9643 | 0,8710 |
| SVM | 0,8525 | 0,8065 | 0,8929 | 0,8475 |
| Rede Neural MLP | 0,8525 | 0,7714 | 0,9643 | 0,8571 |
| Árvore de Decisão | 0,7705 | 0,7059 | 0,8571 | 0,7742 |
| Comitê Hard Voting | 0,8361 | 0,7647 | 0,9286 | 0,8387 |
| Comitê Soft Voting | 0,8361 | 0,7500 | 0,9643 | 0,8438 |

---

## 📝 Notas

- O notebook já foi executado e contém todos os outputs (gráficos, tabelas e métricas).
- Caso deseje regenerar o relatório PDF, execute `python3 gerar_relatorio.py`.
- Os dados são baixados automaticamente do UCI ML Repository; conexão com internet é necessária na primeira execução.

---

## ❓ Perguntas e Respostas (Q&A)

Perguntas que um professor poderia fazer sobre o projeto e as respostas correspondentes.

### 1. Qual é o objetivo principal do projeto?
Implementar um pipeline completo de aprendizado supervisionado para prever a presença de doença cardíaca, comparando cinco classificadores individuais com dois comitês de ensemble.

### 2. Qual base de dados foi utilizada e por que?
A base **Heart Disease UCI (Cleveland)** foi escolhida por ser pública, amplamente utilizada academicamente, ter variáveis clínicas interpretáveis e representar um problema de classificação binária bem definido.

### 3. Quais algoritmos individuais foram implementados?
K-Nearest Neighbors (KNN), Naive Bayes Gaussiano, Support Vector Machine (SVM), Rede Neural MLP e Árvore de Decisão.

### 4. O que é um comitê de classificadores?
É um ensemble que combina as predições de múltiplos modelos para produzir uma decisão final mais robusta. Neste projeto foram usadas votação majoritária (hard voting) e votação ponderada (soft voting).

### 5. Como os dados foram pré-processados?
- Valores ausentes (`?`) convertidos para NaN e imputados pela mediana.
- Target original (0 a 4) convertida para binária (0 = sem doença, 1 = com doença).
- Divisão treino/teste 80/20 estratificada.
- Padronização das features com `StandardScaler`.

### 6. Quais métricas foram usadas para avaliar os modelos?
Acurácia, precisão, recall e F1-score.

### 7. Qual modelo teve o melhor desempenho?
O **KNN** obteve a melhor acurácia (0,8852) e F1-score (0,8889) entre os modelos individuais.

### 8. O comitê superou os modelos individuais?
Os comitês não superaram o KNN em acurácia, mas apresentaram maior robustez e equilíbrio entre precisão e recall. O soft voting alcançou o maior recall (0,9643), o que é importante em aplicações de saúde para evitar falsos negativos.

### 9. Quais são as principais limitações do projeto?
- Base de dados pequena (303 amostras).
- Imputação simples pela mediana.
- Ausência de ajuste fino de hiperparâmetros.
- Pesos do soft voting baseados apenas na acurácia de treino.

### 10. Quais melhorias podem ser feitas no futuro?
- Validação cruzada k-fold.
- Busca de hiperparâmetros com GridSearchCV/RandomizedSearchCV.
- Técnicas de balanceamento como SMOTE.
- Inclusão de modelos mais avançados (Random Forest, Gradient Boosting, XGBoost).
- Análise de importância de features (SHAP, feature importance).

---

## ⚠️ Aviso

Este projeto foi desenvolvido para fins acadêmicos. Não deve ser utilizado como ferramenta de diagnóstico médico sem validação clínica adequada.
