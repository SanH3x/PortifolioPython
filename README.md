# Portfólio Python — Heitor Vicente

Portfólio de projetos de ciência de dados com foco em coleta de dados, NLP e machine learning. A versão atual prioriza separação de responsabilidades, execução reproduzível, caminhos relativos e artefatos versionáveis.

## Arquitetura

```text
projects/{webscraping-kabum,analise-sentimento,spotify-churn}/
├── data/       # dados de entrada
├── results/    # saídas derivadas
└── src/<pacote>/
tests/          # testes unitários
pyproject.toml  # configuração e dependências
```

Cada projeto possui um pacote Python próprio, CLI com `argparse` e README específico.

## Instalação

```bash
git clone https://github.com/SanH3x/PortifolioPython.git
cd PortifolioPython
python -m pip install -r requirements.txt
```

Defina os pacotes locais no `PYTHONPATH` a partir da raiz:

```bash
export PYTHONPATH="$PWD/projects/webscraping-kabum/src:$PWD/projects/analise-sentimento/src:$PWD/projects/spotify-churn/src"
```

No Windows PowerShell, use `$env:PYTHONPATH = "$PWD/projects/webscraping-kabum/src;$PWD/projects/analise-sentimento/src;$PWD/projects/spotify-churn/src"`.

## Execução

Consulte o README de cada projeto. Exemplos:

```bash
python -m webscraping_kabum.report projects/webscraping-kabum/data/precos_kabum.csv
python -m analise_sentimento.cli --output projects/analise-sentimento/results/minha_execucao.txt
python -m spotify_churn.pipeline --input projects/spotify-churn/data/spotify_churn_dataset.csv --output-dir projects/spotify-churn/results
```

## Qualidade

```bash
pytest
ruff check .
python -m compileall projects tests
```

Os caminhos absolutos do computador original, `sleep` fixo, `except` genérico e execução automática ao importar foram removidos. O pipeline de churn agora gera métricas JSON, relatório, matriz de confusão e modelo serializado.

## 🙋 Sobre mim

Sou Heitor Vicente, cientista de dados em continua capacitação e aprendizado, desenvolvendo este portfólio para praticar programação e competências técnicas na área de dados.

## 📄 Licença

Este projeto está sob a licença MIT — sinta-se livre para usar como referência.
