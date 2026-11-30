"""Gera estatísticas e histograma para o CSV coletado."""
from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import load_prices, save_histogram, summarize_prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV de produtos")
    parser.add_argument("--plot", type=Path, help="Caminho do PNG do histograma")
    args = parser.parse_args()
    frame = load_prices(args.input)
    summary = summarize_prices(frame)
    for key, value in summary.items():
        if key == "quantidade_produtos":
            print(f"{key}: {value}")
        else:
            print(f"{key}: R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
    cheapest = frame.loc[frame["Preço"].idxmin()]
    most_expensive = frame.loc[frame["Preço"].idxmax()]
    print(f"\nMais barato: {cheapest['Produto']} — R$ {cheapest['Preço']:.2f}")
    print(f"Mais caro: {most_expensive['Produto']} — R$ {most_expensive['Preço']:.2f}")
    if args.plot:
        save_histogram(frame, args.plot)
        print(f"Histograma salvo em {args.plot}")


if __name__ == "__main__":
    main()
