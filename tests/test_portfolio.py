from analise_sentimento import classify
from webscraping_kabum import parse_brazilian_price


def test_parse_brazilian_price():
    assert parse_brazilian_price("R$ 1.299,90") == 1299.90
    assert parse_brazilian_price("inválido") is None


def test_classify_sentiment():
    assert classify(0.8) == "Positivo"
    assert classify(-0.8) == "Negativo"
    assert classify(0.0) == "Neutro"
