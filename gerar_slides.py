"""Gerador dos slides HTML usando Jinja2 e o pacote heart_disease."""

from jinja2 import Template

from heart_disease.pipeline import run_experiment
from heart_disease.presentation import to_slide_context


SLIDE_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>A3 IA - Comitê de Classificadores</title>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/reveal.min.css">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/theme/white.min.css">
    <style>
        :root { --r-background-color: #f7f9fc; }
        .reveal h1, .reveal h2, .reveal h3 { color: #003366; }
        .reveal section img { border: none; box-shadow: none; }
        .reveal table { font-size: 0.55em; width: 100%; }
        .reveal table th { background: #003366; color: #fff; }
        .reveal table td, .reveal table th { padding: 8px; border: 1px solid #ccc; text-align: center; }
        .small { font-size: 0.7em; }
    </style>
</head>
<body>
<div class="reveal">
<div class="slides">

<section>
    <h1>Comitê de Classificadores</h1>
    <h3>Predição de Doença Cardíaca</h3>
    <p><strong>Universidade São Judas Tadeu</strong><br>Disciplina: Inteligência Artificial<br>Avaliação A3 – Projeto Prático</p>
    <p class="small">Apresentação: 09/06/2026</p>
</section>

<section>
    <h2>1. Introdução</h2>
    <ul>
        <li>Doença cardíaca é uma das principais causas de mortalidade mundial.</li>
        <li>Predição precoce permite intervenções médicas mais rápidas.</li>
        <li>Objetivo: construir e avaliar um <strong>comitê de classificadores</strong> para predição.</li>
        <li>Comparar modelos individuais com ensembles.</li>
    </ul>
</section>

<section>
    <h2>2. Base de Dados</h2>
    <ul>
        <li><strong>{{ ctx.dataset_info.name }}</strong></li>
        <li>{{ ctx.dataset_info.records }} registros e {{ ctx.dataset_info.columns }} atributos</li>
        <li>Disponível no Kaggle e UCI ML Repository</li>
        <li>Problema de <strong>classificação binária</strong></li>
        <li>Justificativa: dados clínicos interpretáveis e amplamente utilizados academicamente</li>
    </ul>
</section>

<section>
    <h2>3. Definição do Problema</h2>
    <p><strong>Target:</strong> presença de doença cardíaca</p>
    <ul>
        <li>0 = sem doença</li>
        <li>1 = com doença</li>
    </ul>
    <p><strong>Features:</strong> {{ ctx.features | join(", ") }}.</p>
</section>

<section>
    <h2>4. Pré-processamento</h2>
    <ul>
    {%- for step in ctx.preprocessing_steps %}
        <li>{{ step }}</li>
    {%- endfor %}
    </ul>
</section>

<section>
    <h2>5. Modelos Individuais</h2>
    <ul>
    {%- for name in ctx.model_names %}
        <li>{{ name }}</li>
    {%- endfor %}
    </ul>
    <p class="small">Todos treinados com dados padronizados e avaliados separadamente.</p>
</section>

<section>
    <h2>6. Comitê de Classificadores</h2>
    <ul>
        <li><strong>Hard Voting:</strong> votação majoritária entre classes.</li>
        <li><strong>Soft Voting:</strong> média ponderada das probabilidades (pesos = acurácia de treino).</li>
        <li>Estratégia justificada pela robustez e pelo equilíbrio entre modelos.</li>
    </ul>
</section>

<section>
    <h2>7. Resultados</h2>
    <table>
        <tr>
        {%- for col in ctx.metrics_table.header %}
            <th>{% if col == "F1-Score" %}F1{% else %}{{ col }}{% endif %}</th>
        {%- endfor %}
        </tr>
        {%- for row in ctx.metrics_table.rows %}
        <tr>
            {%- for val in row %}
            <td>{{ val }}</td>
            {%- endfor %}
        </tr>
        {%- endfor %}
    </table>
</section>

<section>
    <h2>8. Discussão</h2>
    <ul>
    {%- for bullet in ctx.discussion_bullets %}
        <li>{{ bullet }}</li>
    {%- endfor %}
    </ul>
</section>

<section>
    <h2>9. Conclusão</h2>
    <ul>
        <li>Pipeline completo de IA construído e validado.</li>
        <li>Cinco classificadores individuais e dois comitês implementados.</li>
        <li>Resultados demonstram potencial de apoio à decisão médica.</li>
        <li>Melhorias futuras: validação cruzada, ajuste de hiperparâmetros, técnicas de balanceamento e modelos avançados.</li>
    </ul>
</section>

<section>
    <h2>Obrigado!</h2>
    <p>Dúvidas?</p>
    <p class="small">Notebook, relatório e código disponíveis na entrega.</p>
</section>

</div>
</div>
<script src="https://cdn.jsdelivr.net/npm/reveal.js@4.6.1/dist/reveal.min.js"></script>
<script>
    Reveal.initialize({
        hash: true,
        slideNumber: 'c/t',
        transition: 'slide'
    });
</script>
</body>
</html>
"""


def main() -> None:
    result = run_experiment()
    ctx = to_slide_context(result)

    template = Template(SLIDE_TEMPLATE)
    html = template.render(ctx=ctx)

    output_path = "slides_apresentacao.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Slides HTML gerados: {output_path}")


if __name__ == "__main__":
    main()
