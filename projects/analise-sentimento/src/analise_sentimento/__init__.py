"""Ferramentas para classificação de sentimento com VADER."""


def classify(compound: float) -> str:
    """Classifica a polaridade sem carregar dependências de NLP."""
    if compound >= 0.05:
        return "Positivo"
    if compound <= -0.05:
        return "Negativo"
    return "Neutro"


__all__ = ["classify"]
