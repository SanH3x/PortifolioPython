# 🕷️ Web Scraping — Preços de Placas de Vídeo (Kabum)

Coleta e análise de preços de placas de vídeo anunciadas no site da [Kabum](https://www.kabum.com.br), usando Selenium para navegação automatizada e Pandas/Matplotlib para análise dos dados coletados.

## 📂 Arquivos

| Arquivo | Descrição |
|---|---|
| `webscrap_Kabum.py` | Script principal: acessa a página de placas de vídeo em modo headless, extrai nome e preço de cada produto e salva em CSV. |
| `stats_webscrap_Kabum.py` | Lê o CSV gerado, limpa os valores de preço (remove `R$`, converte vírgula para ponto) e gera estatísticas/gráficos. |
| `dados/precos_kabum.csv` | Resultado da coleta: nome e preço de cada placa de vídeo listada. |

## ⚙️ Como executar

```bash
pip install selenium pandas matplotlib
python webscrap_Kabum.py          # gera dados/precos_kabum.csv
python stats_webscrap_Kabum.py    # lê o CSV e gera as estatísticas
```

> É necessário ter o **Google Chrome** e o **ChromeDriver** instalados e compatíveis com a versão do navegador.

## 📊 Resultado

O script de estatísticas limpa a coluna de preços (ex.: `"R$ 1.449,99"` → `1449.99`) e permite analisar distribuição de preços, médias e outliers das placas de vídeo anunciadas.
