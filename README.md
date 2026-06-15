# A3 – Projeto Prático: Comitê de Classificadores

**Universidade São Judas Tadeu**  
**Disciplina:** Inteligência Artificial  
**Avaliação:** A3 – Projeto Prático  
**Data da apresentação:** 09/06/2026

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
| `gerar_notebook.py` | Script auxiliar que gera o notebook |
| `gerar_relatorio.py` | Script auxiliar que gera o relatório PDF |

---

## 🚀 Como executar

### Requisitos

- Python 3.10+
- pip

### Instalação das dependências

```bash
pip install jupyter pandas numpy scikit-learn matplotlib seaborn fpdf2 requests
```

### Executar o notebook

```bash
jupyter notebook projeto_comite_classificadores.ipynb
```

Ou convertê-lo para HTML/PDF:

```bash
jupyter nbconvert --to html projeto_comite_classificadores.ipynb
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

## ⚠️ Aviso

Este projeto foi desenvolvido para fins acadêmicos. Não deve ser utilizado como ferramenta de diagnóstico médico sem validação clínica adequada.
