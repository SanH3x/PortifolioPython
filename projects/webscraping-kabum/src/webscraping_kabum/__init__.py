"""Coleta e análise de preços de placas de vídeo."""
from .analysis import load_prices, parse_brazilian_price, summarize_prices

__all__ = ["load_prices", "parse_brazilian_price", "summarize_prices"]
