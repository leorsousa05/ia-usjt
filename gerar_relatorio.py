"""Gerador do relatório PDF do projeto usando o pacote heart_disease."""

from fpdf import FPDF

from heart_disease.pipeline import run_experiment
from heart_disease.reporting import format_metrics_table

FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_ITALIC = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"


class PDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("DejaVu", "", FONT_REGULAR, uni=True)
        self.add_font("DejaVu", "B", FONT_BOLD, uni=True)
        self.add_font("DejaVu", "I", FONT_ITALIC, uni=True)

    def header(self):
        self.set_font("DejaVu", "B", 10)
        self.set_text_color(80, 80, 80)
        self.cell(
            0,
            10,
            "Universidade São Judas Tadeu – Inteligência Artificial – A3",
            align="R",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Página {self.page_no()}", align="C")

    def chapter_title(self, title):
        self.set_font("DejaVu", "B", 14)
        self.set_text_color(0, 51, 102)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def chapter_body(self, body):
        self.set_font("DejaVu", "", 11)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 6, body)
        self.ln(4)

    def add_metrics_table(self, data):
        self.set_font("DejaVu", "B", 10)
        col_widths = [55, 30, 30, 30, 30]
        headers = ["Modelo", "Acurácia", "Precisão", "Recall", "F1-Score"]
        for w, h in zip(col_widths, headers):
            self.cell(w, 8, h, border=1, align="C")
        self.ln()

        self.set_font("DejaVu", "", 9)
        for row in data:
            for w, val in zip(col_widths, row):
                self.cell(w, 7, str(val), border=1, align="C")
            self.ln()
        self.ln(5)


def main() -> None:
    result = run_experiment()
    table_data = format_metrics_table(result.metrics)

    # Identifica o melhor modelo individual para a discussão
    individual = {
        name: metrics
        for name, metrics in result.metrics.items()
        if not name.startswith("Comitê")
    }
    best_name = max(individual, key=lambda n: individual[n].accuracy)
    best_accuracy = individual[best_name].accuracy

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Capa
    pdf.set_font("DejaVu", "B", 20)
    pdf.set_text_color(0, 51, 102)
    pdf.ln(60)
    pdf.cell(
        0, 15, "Comitê de Classificadores", new_x="LMARGIN", new_y="NEXT", align="C"
    )
    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(
        0, 12, "Predição de Doença Cardíaca", new_x="LMARGIN", new_y="NEXT", align="C"
    )
    pdf.ln(10)
    pdf.set_font("DejaVu", "", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, "Disciplina: Inteligência Artificial", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.cell(0, 10, "Avaliação A3 – Projeto Prático", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.cell(0, 10, "Universidade São Judas Tadeu", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(20)
    pdf.set_font("DejaVu", "I", 10)
    pdf.cell(0, 8, "Data: 09/06/2026", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.add_page()
    pdf.chapter_title("Sumário")
    pdf.chapter_body(
        "1. Introdução\n"
        "2. Descrição da Base de Dados\n"
        "3. Definição do Problema (Target)\n"
        "4. Pré-processamento\n"
        "5. Modelagem\n"
        "6. Construção do Comitê\n"
        "7. Resultados e Métricas\n"
        "8. Discussão\n"
        "9. Conclusão"
    )

    pdf.add_page()
    pdf.chapter_title("1. Introdução")
    pdf.chapter_body(
        "A doença cardíaca é uma das principais causas de mortalidade no mundo. A capacidade de prever "
        "seu risco a partir de exames clínicos e dados demográficos permite intervenções precoces e uma "
        "melhor alocação de recursos médicos. Este projeto aplica conceitos de aprendizado supervisionado "
        "por meio da construção de um comitê de classificadores (ensemble), utilizando diferentes algoritmos "
        "de classificação.\n\n"
        "O objetivo central é comparar o desempenho de modelos individuais com o desempenho do ensemble e "
        "analisar se a combinação de múltiplos modelos leva a resultados mais robustos na predição de "
        "doença cardíaca. Além disso, o projeto busca desenvolver competências em modelagem preditiva, "
        "integração de algoritmos, análise crítica de resultados e trabalho em equipe."
    )

    pdf.add_page()
    pdf.chapter_title("2. Descrição da Base de Dados")
    pdf.chapter_body(
        "A base utilizada foi a Heart Disease UCI (Cleveland), pública e amplamente utilizada em trabalhos "
        "acadêmicos. Ela possui 303 registros e 14 atributos, incluindo informações demográficas, clínicas e "
        "resultados de exames. A base está disponível no Kaggle (Heart Disease Cleveland UCI) e no repositório "
        "UCI Machine Learning Repository.\n\n"
        "A escolha se justifica por três motivos principais: (i) relevância clínica do problema de predição "
        "de doença cardíaca; (ii) qualidade e acessibilidade dos dados; e (iii) tratar-se de um problema de "
        "classificação binária bem definido, adequado para o treinamento e comparação de múltiplos algoritmos."
    )

    pdf.add_page()
    pdf.chapter_title("3. Definição do Problema (Target)")
    pdf.chapter_body(
        "Target (variável dependente): presença de doença cardíaca, convertida para binário, onde 0 representa "
        "ausência de doença e 1 representa presença de doença.\n\n"
        "Features (variáveis independentes) utilizadas na predição:\n"
        "- age: idade em anos\n"
        "- sex: sexo (0 = feminino, 1 = masculino)\n"
        "- cp: tipo de dor no peito (0 a 3)\n"
        "- trestbps: pressão arterial em repouso\n"
        "- chol: colesterol sérico em mg/dl\n"
        "- fbs: glicemia em jejum maior que 120 mg/dl (0/1)\n"
        "- restecg: resultados eletrocardiográficos (0 a 2)\n"
        "- thalach: frequência cardíaca máxima alcançada\n"
        "- exang: angina induzida por exercício (0/1)\n"
        "- oldpeak: depressão ST induzida por exercício\n"
        "- slope: inclinação do segmento ST de pico (0 a 2)\n"
        "- ca: número de vasos principais coloridos por fluoroscopia (0 a 3)\n"
        "- thal: talassemia (0 a 3)\n\n"
        "Objetivo de inferência: prever se um paciente possui doença cardíaca com base em suas características "
        "clínicas e demográficas."
    )

    pdf.add_page()
    pdf.chapter_title("4. Pré-processamento")
    pdf.chapter_body(
        "As etapas de pré-processamento realizadas foram:\n\n"
        "Tratamento de valores ausentes: o dataset utiliza o símbolo '?' para indicar ausência. Esses valores "
        "foram convertidos para NaN e imputados pela mediana de cada coluna, garantindo que nenhuma amostra "
        "fosse descartada.\n\n"
        "Conversão da target: os valores originais de 0 a 4 foram convertidos para binário (0 = sem doença, "
        "1 = com doença), transformando o problema em classificação binária.\n\n"
        "Divisão treino/teste: 80% dos dados foram separados para treino e 20% para teste, com estratificação "
        "para manter a proporção das classes em ambos os conjuntos.\n\n"
        "Padronização: as features numéricas foram padronizadas com StandardScaler, removendo a média e "
        "escalonando pela variância. Essa etapa é essencial para modelos sensíveis à escala, como KNN, SVM e "
        "Rede Neural.\n\n"
        "Análise exploratória básica (EDA): foram geradas estatísticas descritivas, gráfico de distribuição da "
        "target e matriz de correlação entre as variáveis."
    )

    pdf.add_page()
    pdf.chapter_title("5. Modelagem")
    pdf.chapter_body(
        "Foram treinados e avaliados individualmente cinco algoritmos de classificação, todos implementados "
        "com a biblioteca scikit-learn:\n\n"
        "- K-Nearest Neighbors (KNN) com k=5: classifica uma amostra com base nos k vizinhos mais próximos no "
        "espaço de features.\n\n"
        "- Naive Bayes Gaussiano: modelo probabilístico baseado no teorema de Bayes com suposição de "
        "independência entre as features.\n\n"
        "- Support Vector Machine (SVM) com kernel RBF: encontra um hiperplano de separação ótimo entre as classes.\n\n"
        "- Rede Neural MLP (Multi-Layer Perceptron) com duas camadas ocultas (64 e 32 neurônios): modelo de "
        "rede neural feedforward capaz de capturar relações não lineares.\n\n"
        "- Árvore de Decisão com profundidade máxima 5: modelo baseado em regras de divisão sequenciais, de "
        "fácil interpretação.\n\n"
        "Cada modelo foi treinado com os dados padronizados de treino e avaliado no conjunto de teste."
    )

    pdf.add_page()
    pdf.chapter_title("6. Construção do Comitê")
    pdf.chapter_body(
        "Foram construídos dois comitês de classificadores utilizando a classe VotingClassifier do scikit-learn:\n\n"
        "Votação Majoritária (hard voting): cada modelo base vota em uma classe e a classe com maior número "
        "de votos é escolhida como predição final. Essa estratégia é simples, interpretável e robusta quando os "
        "modelos base possuem desempenho comparável.\n\n"
        "Votação Ponderada (soft voting): cada modelo base fornece uma probabilidade de pertencimento a cada "
        "classe. As probabilidades são combinadas através de uma média ponderada, onde os pesos são as acurácias "
        "de treino de cada modelo. A classe com maior probabilidade final é selecionada.\n\n"
        "A votação majoritária foi escolhida como estratégia principal por ser simples, robusta e bem adequada "
        "quando os modelos individuais possuem desempenhos comparáveis. A votação ponderada foi adicionada "
        "como alternativa para explorar as probabilidades dos classificadores e reduzir o impacto de modelos "
        "com menor confiança."
    )

    pdf.add_page()
    pdf.chapter_title("7. Resultados e Métricas")
    pdf.chapter_body(
        "As métricas de avaliação utilizadas foram acurácia, precisão, recall e F1-score. Acurácia mede a "
        "proporção de predições corretas. Precisão indica a confiabilidade das predições positivas. Recall mede "
        "a capacidade de identificar corretamente os casos positivos. F1-score é a média harmônica entre "
        "precisão e recall. A tabela a seguir apresenta os resultados obtidos para cada modelo individual e "
        "para os comitês."
    )
    pdf.add_metrics_table(table_data)
    pdf.chapter_body(
        "As matrizes de confusão geradas no notebook permitem visualizar os acertos e erros de cada modelo, "
        "incluindo falsos positivos e falsos negativos, que são especialmente importantes em aplicações de saúde."
    )

    pdf.add_page()
    pdf.chapter_title("8. Discussão")
    pdf.chapter_body(
        f"O melhor desempenho individual foi do {best_name}, com acurácia de {best_accuracy:.4f}. "
        "A Árvore de Decisão tende a apresentar o menor desempenho entre os individuais, embora "
        "seja o modelo mais interpretável.\n\n"
        "Os comitês (hard e soft voting) equilibram precisão e recall. Em problemas de saúde, o recall elevado "
        "é particularmente relevante, pois minimiza falsos negativos (pacientes doentes classificados como saudáveis). "
        "O ensemble soft voting, ao aproveitar as probabilidades dos classificadores, consegue reduzir a variância "
        "e aumentar a estabilidade das predições.\n\n"
        "As matrizes de confusão mostram que os modelos têm boa capacidade de identificar pacientes com doença, "
        "embora alguns falsos positivos ainda ocorram. O ensemble consegue aproveitar os pontos fortes de múltiplos "
        "classificadores, resultando em maior robustez."
    )

    pdf.add_page()
    pdf.chapter_title("9. Conclusão")
    pdf.chapter_body(
        "O projeto demonstrou a aplicação prática de aprendizado supervisionado e comitês de classificadores "
        "na predição de doença cardíaca. Cinco algoritmos distintos foram implementados, avaliados e combinados "
        "em ensembles por votação majoritária e ponderada, seguindo um pipeline completo de análise de dados.\n\n"
        "Limitações identificadas incluem o tamanho reduzido da base (303 amostras), a imputação simples de "
        "valores ausentes pela mediana e a ausência de ajuste fino de hiperparâmetros.\n\n"
        "Como melhorias futuras, sugere-se o uso de validação cruzada k-fold, busca de hiperparâmetros com "
        "GridSearchCV ou RandomizedSearchCV, técnicas de balanceamento de classes como SMOTE, e a inclusão de "
        "modelos mais avançados como Random Forest, Gradient Boosting e XGBoost.\n\n"
        "Os resultados reforçam o potencial da Inteligência Artificial como ferramenta de apoio à decisão médica, "
        "possibilitando diagnósticos mais rápidos e assertivos, sempre com a supervisão de profissionais de saúde."
    )

    output_path = "relatorio_comite_classificadores.pdf"
    pdf.output(output_path)
    print(f"Relatório PDF gerado: {output_path}")


if __name__ == "__main__":
    main()
