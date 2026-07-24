# 🎧 Classificação de Churn — Usuários Spotify

Modelo de classificação para prever **churn** (cancelamento) de usuários do Spotify a partir de dados de comportamento de uso, comparando diferentes algoritmos de Machine Learning com pipeline de pré-processamento e `GridSearchCV`.

## 📂 Arquivos

| Arquivo | Descrição |
|---|---|
| `classificationmodel_spotifydados.py` | Pipeline completo: pré-processamento (`OneHotEncoder`, `StandardScaler`, `OrdinalEncoder`), treino/comparação de modelos (`RandomForest`, `GradientBoosting`, `LogisticRegression`) com `GridSearchCV`, e avaliação (acurácia, precisão, recall, F1, ROC-AUC, matriz de confusão). |
| `dados/spotify_churn_dataset.csv` | Dataset com atributos como idade, país, tipo de assinatura, tempo de escuta, taxa de skip, dispositivo e se o usuário cancelou (`is_churned`). |
| `resultados/best_model.pkl` | Melhor modelo treinado, salvo via `pickle` para reuso sem re-treinar. |

## ⚙️ Como executar

```bash
pip install pandas numpy scikit-learn matplotlib
python classificationmodel_spotifydados.py
```

## 📊 Resultado

O script imprime as métricas de avaliação (acurácia, precisão, recall, F1-score, ROC-AUC e matriz de confusão) do melhor modelo encontrado e o salva em `resultados/best_model.pkl`.

### Como carregar o modelo salvo

```python
import pickle

with open("resultados/best_model.pkl", "rb") as f:
    modelo = pickle.load(f)

# modelo.predict(novos_dados)
```
