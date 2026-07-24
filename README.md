# 🐍 Portfólio Python — Heitor Santos Vicente

Portfólio de projetos em Python desenvolvidos para praticar e demonstrar competências técnicas em ciência de dados: web scraping, processamento de linguagem natural, machine learning e manipulação de dados.

Cada projeto está isolado em sua própria pasta, contendo script(s), dados de entrada, resultados gerados e um README próprio explicando objetivo, funcionamento e instruções de execução.

## 📌 Índice

- [Projetos](#-projetos)
- [Instalação](#️-instalação)
- [Sobre mim](#-sobre-mim)
- [Licença](#-licença)

## 📁 Projetos

### 01 — Web Scraping Kabum
**Objetivo:** praticar coleta automatizada de dados (web scraping) em um site de e-commerce real e transformar os dados brutos coletados em estatísticas utilizáveis.
**O que faz:** navega até a listagem de placas de vídeo da Kabum em modo headless via Selenium, extrai nome e preço de cada produto, salva em CSV e depois limpa/analisa esses preços (remoção de símbolos monetários, conversão para número, estatísticas e gráficos).

### 02 — Análise de Sentimento
**Objetivo:** aplicar processamento de linguagem natural (NLP) para classificar automaticamente o sentimento de um texto e manter um histórico auditável das análises feitas.
**O que faz:** roda um analisador interativo no terminal usando o léxico VADER (NLTK); o usuário digita textos livremente e o script classifica cada um como Positivo, Negativo ou Neutro, registrando tudo em um relatório `.txt` com data e hora.

### 03 — Classificação Spotify Churn
**Objetivo:** construir um pipeline completo de Machine Learning supervisionado — do pré-processamento à avaliação — para resolver um problema real de negócio: prever quais usuários têm maior chance de cancelar a assinatura.
**O que faz:** pré-processa dados de comportamento de uso (codificação de categorias, padronização de escalas), treina e compara diferentes classificadores (Random Forest, Gradient Boosting, Regressão Logística) com `GridSearchCV`, avalia com múltiplas métricas e salva o melhor modelo.


## ⚙️ Instalação

```bash
git clone https://github.com/SanH3x/PortifolioPython.git
cd PortifolioPython
pip install -r requirements.txt
```

Cada pasta de projeto tem seu próprio README com instruções específicas de execução.

## 🙋 Sobre mim

Sou Heitor Santos Vicente, cientista de dados iniciante, desenvolvendo este portfólio para praticar programação e as competências técnicas necessárias na área de dados.

## 📄 Licença

Este projeto está sob a licença MIT — sinta-se livre para usar como referência.