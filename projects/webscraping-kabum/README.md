# Web scraping de preços — Kabum

Coleta produtos com Selenium e analisa preços brasileiros com Pandas e Matplotlib.

## Estrutura

- `src/webscraping_kabum/scraper.py`: coleta e grava CSV.
- `src/webscraping_kabum/report.py`: estatísticas e histograma.
- `data/`: dados de entrada e CSV coletado.
- `results/`: gráficos e artefatos derivados.

## Execução

A partir da raiz do repositório:

```bash
python -m webscraping_kabum.scraper --output projects/webscraping-kabum/data/precos_kabum.csv
python -m webscraping_kabum.report projects/webscraping-kabum/data/precos_kabum.csv \
  --plot projects/webscraping-kabum/results/distribuicao_precos.png
```

O Selenium usa o Chrome em modo headless. É necessário ter Chrome/Chromium e um driver compatível disponíveis no ambiente. Respeite os termos de uso e limites do site antes de realizar novas coletas.
