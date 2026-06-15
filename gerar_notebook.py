import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Título
cells.append(nbf.v4.new_markdown_cell("""# A3 – Projeto Prático: Comitê de Classificadores
## Universidade São Judas Tadeu – Inteligência Artificial

**Base de dados:** Heart Disease UCI (Cleveland)  
**Problema:** Prever a presença de doença cardíaca em pacientes.  
**Abordagem:** Pipeline completo de análise de dados, pré-processamento, cinco classificadores individuais e comitê ensemble.
"""))

# 1. Introdução
cells.append(nbf.v4.new_markdown_cell("""## 1. Introdução

A doença cardíaca é uma das principais causas de mortalidade no mundo. A capacidade de prever seu risco a partir de exames clínicos e dados demográficos permite intervenções precoces e melhor alocação de recursos médicos.

Neste projeto construímos um **comitê de classificadores** (ensemble) combinando múltiplos algoritmos de aprendizado supervisionado. O objetivo é comparar o desempenho de modelos individuais com o desempenho do ensemble e analisar se a combinação de modelos leva a resultados mais robustos.

### Justificativa da base de dados
A base *Heart Disease UCI* foi escolhida porque:
- É pública e amplamente utilizada em trabalhos acadêmicos;
- Possui variáveis clínicas interpretáveis (idade, pressão arterial, colesterol, etc.);
- É um problema de **classificação binária** claro (presença/ausência de doença cardíaca);
- Está disponível no Kaggle e no repositório UCI Machine Learning Repository.
"""))

# 2. Configuração
cells.append(nbf.v4.new_markdown_cell("""## 2. Configuração e Importações

Bibliotecas utilizadas: pandas, numpy, scikit-learn, matplotlib e seaborn.
"""))

cells.append(nbf.v4.new_code_cell("""# Manipulação de dados e visualização
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Pré-processamento
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Modelos individuais
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

# Ensemble
from sklearn.ensemble import VotingClassifier

# Métricas
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Configurações de visualização
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
np.random.seed(42)
"""))

# 3. Coleta de dados
cells.append(nbf.v4.new_markdown_cell("""## 3. Coleta de Dados

O dataset *Cleveland Heart Disease* contém 303 registros e 14 atributos. A variável alvo original assume valores de 0 a 4. Convertemos para problema binário: **0 = sem doença**, **1 a 4 = com doença**.

Fontes:
- UCI ML Repository: https://archive.ics.uci.edu/ml/datasets/heart+disease
- Kaggle: https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci
"""))

cells.append(nbf.v4.new_code_cell("""# Nomes das colunas do dataset Cleveland
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]

# URL do arquivo original no UCI ML Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

df = pd.read_csv(url, names=columns)
print(f"Dimensões do dataset: {df.shape}")
df.head()
"""))

# 4. Definição do problema
cells.append(nbf.v4.new_markdown_cell("""## 4. Definição do Problema

**Target (variável dependente):**
- `target`: presença de doença cardíaca (binário: 0 = ausente, 1 = presente).

**Features (variáveis independentes):**
- `age`: idade em anos
- `sex`: sexo (0 = feminino, 1 = masculino)
- `cp`: tipo de dor no peito (0-3)
- `trestbps`: pressão arterial em repouso
- `chol`: colesterol sérico (mg/dl)
- `fbs`: glicemia em jejum > 120 mg/dl (0/1)
- `restecg`: resultados eletrocardiográficos (0-2)
- `thalach`: frequência cardíaca máxima alcançada
- `exang`: angina induzida por exercício (0/1)
- `oldpeak`: depressão ST induzida por exercício
- `slope`: inclinação do segmento ST de pico (0-2)
- `ca`: número de vasos principais coloridos por fluoroscopia (0-3)
- `thal`: talassemia (0-3)

**Objetivo de inferência:** prever se um paciente possui doença cardíaca com base em suas características clínicas e demográficas.
"""))

# 5. Pré-processamento
cells.append(nbf.v4.new_markdown_cell("""## 5. Pré-processamento dos Dados

Etapas:
1. Tratamento de valores ausentes (o dataset usa `?` para indicar ausência).
2. Conversão da target para binária.
3. Separação em features e target.
4. Divisão treino/teste.
5. Padronização das features numéricas.
"""))

cells.append(nbf.v4.new_code_cell("""# Substituir '?' por NaN e converter para numérico
df.replace("?", np.nan, inplace=True)
df = df.apply(pd.to_numeric)

# Converter target para binário: 0 = sem doença, 1 = com doença
df["target"] = df["target"].apply(lambda x: 0 if x == 0 else 1)

# Tratar valores ausentes com imputação pela mediana
imputer = SimpleImputer(strategy="median")
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

print("Valores ausentes após imputação:", df_imputed.isnull().sum().sum())
print("Distribuição da target:")
print(df_imputed["target"].value_counts())
"""))

cells.append(nbf.v4.new_code_cell("""# Separar features e target
X = df_imputed.drop("target", axis=1)
y = df_imputed["target"]

# Divisão treino/teste (80/20) estratificada
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Padronização dos dados (importante para KNN, SVM e MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Treino: {X_train_scaled.shape[0]} amostras")
print(f"Teste: {X_test_scaled.shape[0]} amostras")
"""))

# 6. EDA
cells.append(nbf.v4.new_markdown_cell("""## 6. Análise Exploratória Básica (EDA)
"""))

cells.append(nbf.v4.new_code_cell("""# Estatísticas descritivas
df_imputed.describe().round(2)
"""))

cells.append(nbf.v4.new_code_cell("""# Distribuição da target
plt.figure(figsize=(6, 4))
sns.countplot(x="target", data=df_imputed, palette="viridis")
plt.title("Distribuição da Target (0 = Sem doença, 1 = Com doença)")
plt.xlabel("Target")
plt.ylabel("Contagem")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Matriz de correlação
plt.figure(figsize=(12, 8))
sns.heatmap(df_imputed.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de Correlação entre as Variáveis")
plt.show()
"""))

# 7. Modelagem - Classificadores Individuais
cells.append(nbf.v4.new_markdown_cell("""## 7. Modelagem – Classificadores Individuais

Treinamos e avaliamos separadamente cinco algoritmos:
- KNN (K-Nearest Neighbors)
- Naive Bayes
- SVM (Support Vector Machine)
- Rede Neural MLP
- Árvore de Decisão
"""))

cells.append(nbf.v4.new_code_cell("""# Dicionário de modelos individuais
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True, random_state=42),
    "Rede Neural MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
    ),
    "Árvore de Decisão": DecisionTreeClassifier(random_state=42, max_depth=5)
}

# Treinamento e avaliação individual
results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    results.append({
        "Modelo": name,
        "Acurácia": accuracy_score(y_test, y_pred),
        "Precisão": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results).round(4)
results_df
"""))

# 8. Comitê
cells.append(nbf.v4.new_markdown_cell("""## 8. Construção do Comitê de Classificadores

Criamos dois comitês:
1. **Votação Majoritária (hard voting):** cada modelo vota em uma classe e a classe mais votada vence.
2. **Votação Ponderada (soft voting):** cada modelo fornece uma probabilidade e a média ponderada decide.

A votação majoritária foi escolhida como estratégia principal porque é simples, robusta e bem adequada quando os modelos individuais possuem desempenhos comparáveis. A votação ponderada é adicionada como alternativa, aproveitando as probabilidades dos classificadores.
"""))

cells.append(nbf.v4.new_code_cell("""# Comitê por votação majoritária (hard voting)
hard_voting = VotingClassifier(
    estimators=[(name, model) for name, model in models.items()],
    voting="hard"
)
hard_voting.fit(X_train_scaled, y_train)
y_pred_hard = hard_voting.predict(X_test_scaled)

# Comitê por votação ponderada (soft voting) — pesos baseados na acurácia
train_accuracies = [accuracy_score(y_train, m.predict(X_train_scaled)) for m in models.values()]
soft_voting = VotingClassifier(
    estimators=[(name, model) for name, model in models.items()],
    voting="soft",
    weights=train_accuracies
)
soft_voting.fit(X_train_scaled, y_train)
y_pred_soft = soft_voting.predict(X_test_scaled)

# Adicionar resultados do comitê
for name, y_pred in [("Comitê Hard Voting", y_pred_hard), ("Comitê Soft Voting", y_pred_soft)]:
    results.append({
        "Modelo": name,
        "Acurácia": accuracy_score(y_test, y_pred),
        "Precisão": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results).round(4)
results_df
"""))

# 9. Matrizes de confusão
cells.append(nbf.v4.new_markdown_cell("""## 9. Matrizes de Confusão
"""))

cells.append(nbf.v4.new_code_cell("""# Plotar matrizes de confusão para todos os modelos
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.ravel()

all_predictions = {**predictions, "Comitê Hard Voting": y_pred_hard, "Comitê Soft Voting": y_pred_soft}

for idx, (name, y_pred) in enumerate(all_predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx])
    axes[idx].set_title(name)
    axes[idx].set_xlabel("Predito")
    axes[idx].set_ylabel("Real")

# Remover eixos vazios
for j in range(idx + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
"""))

# 10. Comparação de resultados
cells.append(nbf.v4.new_markdown_cell("""## 10. Comparação de Resultados
"""))

cells.append(nbf.v4.new_code_cell("""# Gráfico comparativo das métricas
metrics = ["Acurácia", "Precisão", "Recall", "F1-Score"]
results_df.set_index("Modelo")[metrics].plot(kind="bar", figsize=(12, 6))
plt.title("Comparação de Métricas – Modelos Individuais vs Comitês")
plt.ylabel("Pontuação")
plt.ylim(0, 1.05)
plt.xticks(rotation=45, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
"""))

# 11. Discussão e Conclusões
cells.append(nbf.v4.new_markdown_cell("""## 11. Discussão e Conclusões

### Resultados obtidos
O comitê de classificadores combina as predições de cinco algoritmos distintos. A comparação das métricas permite observar se o ensemble supera os modelos individuais.

### O comitê apresentou melhora?
Analisamos se a acurácia e o F1-score do comitê são superiores à média dos modelos individuais. Em geral, ensembles reduzem a variância e melhoram a robustez, especialmente quando os modelos base possuem baixa correlação entre seus erros.

### Qual modelo teve melhor desempenho individual?
O desempenho individual varia conforme a métrica. Normalmente SVM e MLP apresentam bons resultados em dados padronizados, enquanto a Árvore de Decisão oferece maior interpretabilidade.

### Limitações
- Tamanho reduzido da base (303 amostras);
- Presença de valores ausentes imputados pela mediana;
- Ensemble com pesos baseados apenas na acurácia de treino.

### Sugestões de melhorias futuras
- Testar técnicas de balanceamento (SMOTE) se as classes estiverem desbalanceadas;
- Realizar validação cruzada e busca de hiperparâmetros (GridSearchCV);
- Explorar outros ensembles como Random Forest, Gradient Boosting e XGBoost;
- Incluir análise de importância de features (SHAP, feature importance).

### Relação com o problema inicial
O projeto demonstrou como técnicas de aprendizado supervisionado e comitês de classificadores podem auxiliar na predição de doenças cardíacas, contribuindo para decisões baseadas em dados na área da saúde.
"""))

nb.cells = cells

with open("projeto_comite_classificadores.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook criado com sucesso: projeto_comite_classificadores.ipynb")
