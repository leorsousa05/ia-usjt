"""
prever_paciente.py

Script independente para treinar os modelos do projeto e fazer predição
para UM paciente específico. Útil para demonstrar o resultado final
para o professor.

Como usar:
    python3 prever_paciente.py

O script baixa os dados do UCI, treina os classificadores, e mostra a
predição de cada modelo individual e dos comitês para o paciente de exemplo.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. COLETA E PRÉ-PROCESSAMENTO (mesmo pipeline do notebook)
# ---------------------------------------------------------------------------

columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

df = pd.read_csv(url, names=columns)
df.replace("?", np.nan, inplace=True)
df = df.apply(pd.to_numeric)

# Target binária: 0 = sem doença, 1 = com doença
df["target"] = df["target"].apply(lambda x: 0 if x == 0 else 1)

X = df.drop("target", axis=1)
y = df["target"]

# Imputação de valores ausentes pela mediana (apenas nas features)
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Divisão treino/teste estratificada
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42, stratify=y
)

# Padronização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 2. MODELOS INDIVIDUAIS
# ---------------------------------------------------------------------------

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True, random_state=42),
    "Rede Neural MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
    ),
    "Árvore de Decisão": DecisionTreeClassifier(random_state=42, max_depth=5)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)

# ---------------------------------------------------------------------------
# 3. COMITÊS (ENSEMBLES)
# ---------------------------------------------------------------------------

hard_voting = VotingClassifier(
    estimators=[(name, model) for name, model in models.items()],
    voting="hard"
)
hard_voting.fit(X_train_scaled, y_train)

train_accuracies = [accuracy_score(y_train, m.predict(X_train_scaled)) for m in models.values()]
soft_voting = VotingClassifier(
    estimators=[(name, model) for name, model in models.items()],
    voting="soft",
    weights=train_accuracies
)
soft_voting.fit(X_train_scaled, y_train)

# ---------------------------------------------------------------------------
# 4. PACIENTES DE EXEMPLO PARA PREDIÇÃO
# ---------------------------------------------------------------------------
# Altere os valores abaixo para testar outros pacientes.
# Colunas:
# age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal

pacientes_exemplo = pd.DataFrame([
    {
        "nome": "Paciente A (sem doença)",
        "age": 41,
        "sex": 0,
        "cp": 1,
        "trestbps": 130,
        "chol": 204,
        "fbs": 0,
        "restecg": 0,
        "thalach": 172,
        "exang": 0,
        "oldpeak": 1.4,
        "slope": 2,
        "ca": 0,
        "thal": 2
    },
    {
        "nome": "Paciente B (com doença)",
        "age": 62,
        "sex": 1,
        "cp": 2,
        "trestbps": 120,
        "chol": 281,
        "fbs": 0,
        "restecg": 2,
        "thalach": 103,
        "exang": 0,
        "oldpeak": 1.4,
        "slope": 2,
        "ca": 1,
        "thal": 7
    }
])

# ---------------------------------------------------------------------------
# 5. FUNÇÕES DE FORMATAÇÃO DO OUTPUT
# ---------------------------------------------------------------------------

FIELD_LABELS = {
    "age": ("Idade", "anos"),
    "sex": ("Sexo", "0=Feminino, 1=Masculino"),
    "cp": ("Dor no peito (cp)", "0=Típica, 1=Atípica, 2=Não anginosa, 3=Assintomática"),
    "trestbps": ("Pressão arterial", "mmHg"),
    "chol": ("Colesterol", "mg/dl"),
    "fbs": ("Glicemia jejum >120", "0=Não, 1=Sim"),
    "restecg": ("ECG em repouso", "0-2"),
    "thalach": ("Freq. cardíaca máx.", "bpm"),
    "exang": ("Angina por exercício", "0=Não, 1=Sim"),
    "oldpeak": ("Depressão ST", "mm"),
    "slope": ("Inclinação ST", "0-2"),
    "ca": ("Vasos coloridos", "0-3"),
    "thal": ("Talassemia", "0-3"),
}


def box(title, width=70):
    """Imprime um título em uma caixa."""
    title = f" {title} "
    if len(title) > width - 2:
        width = len(title) + 2
    print("╔" + "═" * (width - 2) + "╗")
    print("║" + title.center(width - 2) + "║")
    print("╚" + "═" * (width - 2) + "╝")


def print_patient_data(paciente):
    """Imprime os dados do paciente em formato de tabela com legenda."""
    print("\n📋 DADOS DO PACIENTE\n")
    dados = []
    legendas = []
    for col in paciente.drop("nome").index:
        label, unit = FIELD_LABELS.get(col, (col, ""))
        value = paciente[col]
        if isinstance(value, float) and value == int(value):
            value = int(value)
        dados.append((label, str(value)))
        if unit:
            legendas.append(f"• {label}: {unit}")

    max_label = max(len(l) for l, _ in dados)
    max_value = max(len(v) for _, v in dados)

    print("┌" + "─" * (max_label + 2) + "┬" + "─" * (max_value + 2) + "┐")
    for label, value in dados:
        print(f"│ {label:<{max_label}} │ {value:>{max_value}} │")
    print("└" + "─" * (max_label + 2) + "┴" + "─" * (max_value + 2) + "┘")

    if legendas:
        print("\nLegenda:")
        for leg in legendas:
            print(f"  {leg}")


def print_results_table(title, resultados, width=70):
    """Imprime uma tabela de resultados."""
    print(f"\n{title}\n")
    headers = ["Modelo", "Predição", "Sem doença", "Com doença"]
    col_widths = [22, 22, 12, 12]

    def hline(left="┌", mid="┬", right="┐"):
        parts = ["─" * (w + 2) for w in col_widths]
        print(left + mid.join(parts) + right)

    def row(values, sep="│"):
        cells = [f" {str(v):<{col_widths[i]}} " for i, v in enumerate(values)]
        print(sep + sep.join(cells) + sep)

    hline()
    row(headers)
    print("├" + "┼".join("─" * (w + 2) for w in col_widths) + "┤")
    for r in resultados:
        row(r)
    hline("└", "┴", "┘")


def predict_and_format(paciente_scaled):
    """Executa as predições e retorna os resultados formatados."""
    individual = []
    votos = []

    for name, model in models.items():
        pred = model.predict(paciente_scaled)[0]
        votos.append(pred)
        prob_sem, prob_com = 0.0, 0.0
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(paciente_scaled)[0]
            prob_sem, prob_com = prob[0], prob[1]
        pred_text = "✅ Sem doença" if pred == 0 else "⚠️  Com doença"
        individual.append([name, pred_text, f"{prob_sem:.3f}", f"{prob_com:.3f}"])

    ensembles = []
    for nome_ensemble, modelo in [("Comitê Hard Voting", hard_voting), ("Comitê Soft Voting", soft_voting)]:
        pred = modelo.predict(paciente_scaled)[0]
        votos.append(pred)
        pred_text = "✅ Sem doença" if pred == 0 else "⚠️  Com doença"
        if hasattr(modelo, "predict_proba"):
            prob = modelo.predict_proba(paciente_scaled)[0]
            ensembles.append([nome_ensemble, pred_text, f"{prob[0]:.3f}", f"{prob[1]:.3f}"])
        else:
            ensembles.append([nome_ensemble, pred_text, "—", "—"])

    return individual, ensembles, votos


def print_consensus(votos):
    """Imprime o resumo de consenso entre os modelos."""
    doenca = sum(votos)
    total = len(votos)
    saude = total - doenca

    print("\n📈 RESUMO DO CONSENSO\n")
    if doenca == 0:
        print(f"   ✅ Todos os modelos ({total}/{total}) indicam: Sem doença cardíaca")
    elif doenca == total:
        print(f"   ⚠️  Todos os modelos ({total}/{total}) indicam: Com doença cardíaca")
    else:
        print(f"   ⚠️  Divergência: {doenca}/{total} indicam doença e {saude}/{total} indicam saúde")
    print()


# ---------------------------------------------------------------------------
# 6. PREDIÇÃO INDIVIDUAL E DOS COMITÊS PARA CADA PACIENTE
# ---------------------------------------------------------------------------

for _, paciente in pacientes_exemplo.iterrows():
    nome = paciente["nome"]
    features = paciente.drop("nome").values.reshape(1, -1)

    # Usamos o mesmo imputer e scaler treinados nos dados originais
    paciente_imputed = imputer.transform(features)
    paciente_scaled = scaler.transform(paciente_imputed)

    individual, ensembles, votos = predict_and_format(paciente_scaled)

    box(f"🩺 PREDIÇÃO: {nome}")
    print_patient_data(paciente)
    print_results_table("📊 MODELOS INDIVIDUAIS", individual)
    print_results_table("🤝 COMITÊS (ENSEMBLES)", ensembles)
    print_consensus(votos)

print("═" * 70)
print("Observação: estas predições são apenas demonstrações acadêmicas.")
print("Não devem ser usadas como diagnóstico médico.")
print("═" * 70)
