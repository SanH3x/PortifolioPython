# Classificação de churn — Spotify

Pipeline reproduzível que compara regressão logística, Random Forest e Gradient Boosting. O pré-processamento é encapsulado em `Pipeline`/`ColumnTransformer`, evitando vazamento de dados e tornando o modelo salvo reutilizável.

```bash
python -m spotify_churn.pipeline \
  --input projects/spotify-churn/data/spotify_churn_dataset.csv \
  --output-dir projects/spotify-churn/results
```

São gerados `best_model.pkl`, `metrics.json`, `classification_report.txt` e `confusion_matrix.png`. A coluna `is_churned` é o alvo; `user_id` é descartado por ser identificador.
