"""Limpeza, estatísticas e visualização dos preços coletados."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_brazilian_price(value: object) -> float | None:
    """Converte preços brasileiros (ex.: ``R$ 1.299,90``) para ``float``."""
    if pd.isna(value):
        return None
    normalized = str(value).replace("R$", "").replace(".", "").replace(",", ".").strip()
    try:
        return float(normalized)
    except ValueError:
        return None


def load_prices(path: Path) -> pd.DataFrame:
    """Carrega e valida o CSV de preços."""
    frame = pd.read_csv(path)
    required = {"Produto", "Preço"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(sorted(missing))}")
    frame = frame.assign(Preço=frame["Preço"].map(parse_brazilian_price)).dropna(subset=["Preço"])
    if frame.empty:
        raise ValueError("Nenhum preço válido foi encontrado no arquivo.")
    return frame


def summarize_prices(frame: pd.DataFrame) -> dict[str, float | int]:
    """Retorna métricas principais do conjunto de preços."""
    prices = frame["Preço"]
    return {
        "preco_medio": float(prices.mean()),
        "mediana": float(prices.median()),
        "preco_minimo": float(prices.min()),
        "preco_maximo": float(prices.max()),
        "desvio_padrao": float(prices.std()),
        "quantidade_produtos": int(frame["Produto"].count()),
    }


def save_histogram(frame: pd.DataFrame, output: Path) -> None:
    """Salva o histograma em arquivo, sem exigir interface gráfica."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(frame["Preço"], bins=15, color="#007acc", edgecolor="black")
    ax.set(title="Distribuição de preços — Kabum", xlabel="Preço (R$)", ylabel="Frequência")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
