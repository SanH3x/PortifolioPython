"""Pipeline reproduzível para previsão de churn de usuários."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
TARGET = "is_churned"


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = frame.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    # sparse_output foi renomeado entre versões do scikit-learn.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)])
    return ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)])


def create_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_SEED),
    }


def train_and_evaluate(data: pd.DataFrame) -> tuple[Pipeline, dict[str, dict[str, float]]]:
    if TARGET not in data.columns:
        raise ValueError(f"A coluna alvo obrigatória '{TARGET}' não foi encontrada.")
    X = data.drop(columns=[TARGET, "user_id"], errors="ignore")
    y = data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    results: dict[str, dict[str, float]] = {}
    trained: dict[str, Pipeline] = {}
    for name, classifier in create_models().items():
        model = Pipeline([("preprocessor", build_preprocessor(X_train)), ("classifier", classifier)])
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "recall": float(recall_score(y_test, prediction, zero_division=0)),
            "f1": float(f1_score(y_test, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probability)),
        }
        trained[name] = model
    best_name = max(results, key=lambda name: (results[name]["f1"], results[name]["roc_auc"]))
    best = trained[best_name]
    best._portfolio_test_data = (X_test, y_test)  # metadado local para os artefatos de avaliação
    best._portfolio_best_name = best_name
    return best, results


def save_artifacts(model: Pipeline, results: dict[str, dict[str, float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "best_model.pkl").open("wb") as file:
        pickle.dump(model, file)
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    X_test, y_test = model._portfolio_test_data
    prediction = model.predict(X_test)
    report = classification_report(y_test, prediction, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    matrix = confusion_matrix(y_test, prediction)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(title=f"Matriz de confusão — {model._portfolio_best_name}", xlabel="Predito", ylabel="Real")
    ax.set_xticks(range(len(matrix)), labels=sorted(np.unique(y_test)))
    ax.set_yticks(range(len(matrix)), labels=sorted(np.unique(y_test)))
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, matrix[row, column], ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV do dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    model, results = train_and_evaluate(data)
    save_artifacts(model, results, args.output_dir)
    best_name = model._portfolio_best_name
    print(f"Melhor modelo: {best_name}")
    print(pd.DataFrame(results).T.sort_values("f1", ascending=False).to_string())
    print(f"Artefatos salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
