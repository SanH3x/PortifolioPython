# Análise de sentimento

Aplicação interativa de terminal baseada no léxico VADER do NLTK. Cada texto recebe uma classificação (positivo, negativo ou neutro) e suas pontuações são registradas em um relatório.

```bash
python -m analise_sentimento.cli \
  --output projects/analise-sentimento/results/minha_execucao.txt
```

Na primeira execução, o NLTK baixa automaticamente o recurso `vader_lexicon` caso ele ainda não esteja instalado.
