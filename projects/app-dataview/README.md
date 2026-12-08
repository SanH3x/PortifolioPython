# Churn Spotify: Dashboard Dinâmico

Dashboard interativo (Streamlit + Plotly) para explorar um modelo de classificação de churn de usuários do Spotify. Os gráficos são gerados a partir do pipeline treinado salvo em `modelchurn.pkl`.

## O que o dashboard mostra

| Aba | Conteúdo |
|---|---|
| **Importância das variáveis** | Importância extraída do modelo, por variável original ou por coluna transformada (one-hot) |
| **População** | Métricas gerais, histograma da probabilidade de churn com o limiar ajustável, taxa de churn por segmento, distribuição de variáveis numéricas e matriz de confusão (se o CSV tiver a coluna `churn`) |
| **Simulador de usuário** | Sliders para montar um usuário, medidor com a probabilidade de churn e curva de sensibilidade variando uma feature |

## Modelo

O `modelchurn.pkl` é um `Pipeline` do scikit-learn:

- **Pré-processamento:** `ColumnTransformer`
  - numéricas: `SimpleImputer(median)` + `StandardScaler`
  - categóricas: `SimpleImputer(constant)` + `OneHotEncoder`
- **Classificador:** `GradientBoostingClassifier(n_estimators=200, random_state=42)`
- **Classes:** `0` (fica) e `1` (churn)

### Features de entrada

| Tipo | Colunas |
|---|---|
| Numéricas | `user_id`, `age`, `listening_time`, `songs_played_per_day`, `skip_rate`, `ads_listened_per_week`, `offline_listening` |
| Categóricas | `gender` (Female, Male, Other), `country` (AU, CA, DE, FR, IN, PK, UK, US), `subscription_type` (Family, Free, Premium, Student), `device_type` (Desktop, Mobile, Web) |

## Instalação

```bash
pip install streamlit plotly pandas scikit-learn==1.6.1
```

> **Importante:** o `.pkl` foi salvo com scikit-learn **1.6.1**. Em versões mais novas o carregamento pode falhar (ex.: `_RemainderColsList`) ou gerar resultados inválidos.

## Como rodar

Com `modelchurn.pkl` e `churn_dashboard.py` na mesma pasta:

```bash
streamlit run churn_dashboard.py
```

## Fonte dos dados

O `.pkl` guarda só o modelo, **não o dataset**. Há dois modos:

1. **Sem CSV (padrão):** o app gera uma população sintética, com faixas numéricas reconstruídas do `StandardScaler` e categorias do `OneHotEncoder` do próprio modelo. Serve para demonstração; as taxas de churn dessa população **não representam dados reais**.
2. **Com CSV real:** envie um arquivo pela barra lateral. Ele precisa conter as 11 colunas de entrada acima. Se tiver também uma coluna `churn` (0/1), a matriz de confusão é exibida.

A importância das variáveis e o simulador refletem o modelo em qualquer um dos modos.

## Estrutura

```
.
├── modelchurn.pkl       # pipeline treinado
├── churn_dashboard.py   # app Streamlit
└── README.md
```

## Limitações conhecidas

- **`user_id` como feature:** o modelo atribui a ele a maior importância (~29%), o que indica vazamento ou sobreajuste. Recomenda-se retreinar sem essa coluna.
- O dashboard não retreina nem avalia o modelo; só consome o pipeline já treinado.
- O comportamento do app foi validado por testes automatizados de execução, não por inspeção visual no navegador.
