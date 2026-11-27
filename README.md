# Detecção de fraude em transações de cartão de crédito

Projeto do desafio *Detecção de Anomalias em Transações em Python* (bootcamp Bradesco, DIO). O notebook [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb) vai da exploração dos dados à explicação do modelo, com todas as saídas salvas (tabelas, curvas e gráficos do SHAP).

## O problema

A base tem 284.807 transações de cartão de crédito de dois dias, e apenas 492 são fraude (0,17%). Com um desbalanceamento assim, a acurácia engana: um modelo que responde "não é fraude" para tudo acerta 99,83% das transações e encontra zero fraudes (recall igual a 0). Por isso a avaliação foca na classe de fraude:

- **recall**: das fraudes reais, quantas o modelo encontrou;
- **precisão**: das transações marcadas como fraude, quantas eram fraude de verdade;
- **F1**: equilíbrio entre as duas.

## Preparação dos dados

- Leitura direta do link público da base (o arquivo não está no repositório, porque passa de 100 MB).
- Sem valores ausentes.
- Criação de `LogAmount` com `np.log1p(Amount)`, porque o valor é muito assimétrico. `Time` e `Amount` bruto ficaram de fora; os modelos usam `V1` a `V28` mais `LogAmount`.
- Separação 75% treino e 25% teste com `stratify`, mantendo 0,17% de fraude nos dois lados (369 fraudes no treino, 123 no teste).
- `StandardScaler` ajustado só no treino, para não vazar informação do teste.

## Comparação dos modelos (limiar 0,5, classe de fraude)

| Modelo | Recall | Precisão | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| Regressão logística (`class_weight='balanced'`) | 0,886 | 0,060 | 0,112 | 0,971 | 0,702 |
| Random Forest (`class_weight='balanced'`) | 0,805 | 0,900 | 0,850 | 0,963 | 0,841 |
| XGBoost (`scale_pos_weight`) | 0,821 | 0,878 | 0,849 | 0,982 | 0,855 |

A regressão logística tem o maior recall, mas marca muitas transações normais como fraude: a precisão fica em 6%, o que na prática geraria um volume enorme de alarmes falsos. Random Forest e XGBoost têm recall um pouco menor e precisão altíssima, com F1 perto de 0,85. O XGBoost é o melhor em ROC AUC e na área da curva de precisão e recall, a métrica mais honesta para uma classe tão rara.

## Limiar de decisão

Variei o limiar do XGBoost de 0,1 a 0,9:

| Limiar | Recall | Precisão | F1 | Fraudes pegas | Alarmes falsos |
|---|---|---|---|---|---|
| 0,1 | 0,846 | 0,759 | 0,800 | 104 | 33 |
| 0,3 | 0,821 | 0,842 | 0,831 | 101 | 19 |
| 0,5 | 0,821 | 0,878 | 0,849 | 101 | 14 |
| 0,7 | 0,805 | 0,900 | 0,850 | 99 | 11 |
| 0,9 | 0,789 | 0,924 | 0,851 | 97 | 8 |

Baixar o limiar de 0,5 para 0,3, como sugere o roteiro, **não ajudou** neste caso: o recall ficou igual (101 fraudes encontradas) e a precisão caiu, com 5 alarmes falsos a mais. Só em 0,1 o recall sobe (104 fraudes), ao custo de 33 alarmes falsos. Como regra de escolha usei: maior F1 entre os limiares com recall de pelo menos 0,80. O resultado foi **0,7**, que mantém recall de 0,805 com precisão de 0,90. Se o negócio preferir não deixar fraude passar, mesmo gastando mais análise manual, o limiar de 0,1 é a alternativa.

No Pipeline com `GridSearchCV` (padronização + regressão logística, escolhendo pelo recall), o melhor recall na validação cruzada foi 0,913 e a regularização `C` quase não mudou o resultado.

## O que o SHAP mostrou

A importância das variáveis do XGBoost e o SHAP concordam em que **V14** é de longe a mais relevante (cerca de 37% da importância no XGBoost). Na importância do XGBoost vêm depois V10 (19%) e V4 (9%); no SHAP a ordem é V14, V4, V12 e V10. Pelo gráfico de pontos, valores muito baixos de V14 e V10 empurram a previsão para fraude, e valores altos de V4 também. As variáveis V1 a V28 passaram por PCA, então não têm significado direto de negócio, mas indicam em quais direções do espaço de dados a fraude se separa. `LogAmount` tem peso pequeno (1,5%). O gráfico de cascata (waterfall) no fim do notebook explica uma transação de fraude individual, que o modelo marca com probabilidade de 0,9996.

## O que mudei em relação à aula da Expert

- Troquei o limiar fixo de 0,3 por uma **varredura completa** e uma regra de escolha explícita, e registrei que 0,3 não trouxe ganho aqui.
- Levei o **Random Forest para o Pipeline** com comparação de limiar (0,5 contra 0,3).
- Testei **undersampling e oversampling** por reamostragem simples, aplicados só no treino. Com regressão logística o recall ficou igual ao do `class_weight` (0,886) e a precisão continuou baixa (cerca de 0,06), então a técnica de balanceamento fez pouca diferença nesse modelo.
- Acrescentei a **linha de base "tudo normal"** para mostrar que 99,83% de acurácia não vale nada, e as matrizes de confusão de cada modelo.
- Usei SHAP também em amostra com todas as fraudes do teste mais 1.500 transações normais, para o gráfico ser rápido de gerar e mostrar bem a classe rara.

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```

O notebook baixa a base sozinho pelo link:
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
