"""Analisador de sentimento VADER com modo interativo."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from . import classify


def get_analyzer() -> SentimentIntensityAnalyzer:
    """Garante o recurso do NLTK e cria o analisador."""
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def append_report(path: Path, text: str, sentiment: str, scores: dict[str, float]) -> None:
    """Acrescenta uma análise ao relatório sem sobrescrever resultados anteriores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as report:
        report.write(f"Texto: {text}\nSentimento: {sentiment}\nPontuações: {scores}\n")
        report.write("-" * 50 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="Relatório de saída")
    args = parser.parse_args()
    report = args.output or Path("results") / f"relatorio_sentimento_{datetime.now():%Y-%m-%d_%H-%M-%S}.txt"
    analyzer = get_analyzer()
    print("=== Analisador de Sentimento ===\nDigite 'sair' para encerrar.\n")
    while True:
        text = input("Digite um texto: ").strip()
        if text.lower() == "sair":
            print(f"\nRelatório salvo em: {report}")
            break
        scores = analyzer.polarity_scores(text)
        sentiment = classify(scores["compound"])
        print(f"Sentimento: {sentiment} | Pontuações: {scores}")
        append_report(report, text, sentiment, scores)


if __name__ == "__main__":
    main()
