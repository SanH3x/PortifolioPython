# 💬 Análise de Sentimento de Texto

Analisador de sentimento interativo via terminal, usando o **VADER** (NLTK) para classificar textos em Positivo, Negativo ou Neutro, com registro automático dos resultados em relatório.

## 📂 Arquivos

| Arquivo | Descrição |
|---|---|
| `sentimentos_analise.py` | Script interativo: o usuário digita um texto, o script calcula o sentimento e as pontuações (`neg`, `neu`, `pos`, `compound`) e salva tudo em um relatório `.txt`. |
| `resultados/relatorio_sentimento_*.txt` | Exemplo de relatório gerado, com data e hora no nome do arquivo para não sobrescrever execuções anteriores. |

## ⚙️ Como executar

```bash
pip install nltk
python sentimentos_analise.py
```

O script baixa automaticamente o léxico `vader_lexicon` do NLTK na primeira execução. Digite os textos que deseja analisar e `sair` para encerrar.

## 📊 Formato do resultado

Cada entrada do relatório contém:

```
Texto: <texto analisado>
Sentimento: Positivo / Negativo / Neutro
Pontuações: {'neg': ..., 'neu': ..., 'pos': ..., 'compound': ...}
--------------------------------------------------
```

Um novo arquivo de relatório é criado a cada execução, nomeado como `relatorio_sentimento_AAAA-MM-DD_HH-MM-SS.txt`.
