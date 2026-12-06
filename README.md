# Narrae

Validação de coerência de narrativas geradas por LLMs com uma rede multicamada
(causal, relacional e epistêmica). Código e material do experimento do TCC
*Narrae: validação de coerência narrativa por redes multicamada na geração com
modelos de linguagem* (Ciência da Computação, Unimar), de Davi Reina Pereira
Brito, com orientação do Prof. Matheus Santi dos Santos.

A geração é *delta-first*: a cada evento o modelo produz um delta estruturado
(a mudança de estado), invariantes determinísticos o verificam sobre o grafo, e
só então a prosa é escrita. Em violação, o delta volta ao modelo com uma
mensagem de retry (até 3 tentativas, depois um evento mínimo de *fallback*).
Nenhum LLM atua como verificador no laço de geração.

## O que há no repositório

| Caminho | Conteúdo |
| --- | --- |
| `src/` | A arquitetura: grafo, esquemas, invariantes, validador, contexto, laço de geração, condições C1 e C2, juiz |
| `scripts/` | Geração do corpus, juiz, planilhas, leitura das anotações e análise |
| `tests/` | Testes da arquitetura e dos scripts (`pytest`) |
| `corpus/premissas.json` | As 40 premissas |
| `corpus/sorteio.json` | Sorteios com semente fixa: ordem do subconjunto humano e premissas do modelo secundário |
| `corpus/google_gemini-3.8-flash/`, `corpus/deepseek_deepseek-v4.1-flash/` | Narrativas geradas (160 e 32), com o `manifest.json` de cada rodada |
| `corpus/logs/` | Log JSONL de todas as chamadas da geração, por narrativa (inclui as tentativas recusadas) |
| `corpus/juiz/` | Três rodadas do juiz por narrativa (`a`, `b`, `c`) e o voto de maioria (`voto`), por modelo gerador |
| `corpus/auditoria/` | O que o validador fez durante a geração, lido dos logs |
| `corpus/piloto/`, `corpus/calibracao_piloto.json` | Conjunto de desenvolvimento (16 narrativas) e gabarito usados para calibrar o juiz; não são dado do experimento |
| `corpus/chave.json` | Chave código da planilha → narrativa (cegamento) |
| `corpus/analise/analise.md` | Relatório da análise da anotação |
| `anotacao/` | As três planilhas dos avaliadores, **em branco** |
| `docs/PRE_REGISTRO.md` | Hipóteses, condições, medidas e análises, registradas antes da leitura do corpus |
| `docs/GUIA_AVALIADOR.md` | Guia entregue aos avaliadores humanos |

## Condições e nomes nos arquivos

| No artigo | Nos arquivos e no código | O que é |
| --- | --- | --- |
| C1 | `c1i` | Linha de base, geração incremental, sem camadas |
| CU | `c1o` | Chamada única: a narrativa inteira numa chamada |
| C2 | `c2` | Camadas causal e relacional |
| C3 | `c3` | Narrae completo, três camadas |

As narrativas se chamam `<premissa>-<variante>`, por exemplo `c07-c3`.

## Instalação

Python 3.11 ou superior (o experimento rodou em 3.13).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,eval]"
pytest
ruff check .
```

O extra `eval` traz `scipy`, `statsmodels`, `krippendorff` e `openpyxl`, usados
pela análise e pelas planilhas. As versões do experimento foram NetworkX 3.7,
Pydantic 2.13, SciPy 1.18, statsmodels 0.15 e krippendorff 0.9. Não há arquivo
de travamento de dependências.

## Reproduzir

Tudo o que foi gerado já está em `corpus/`; os passos abaixo refazem cada etapa.
Gerar e julgar exigem uma chave do OpenRouter em `OPENROUTER_API_KEY` (copie
`.env.example` para `.env`) e dão resultados diferentes dos publicados: a
temperatura é a do provedor, que não é fixa.

```bash
# 1. Sorteios (determinístico, semente 20261106)
python scripts/sorteio_corpus.py corpus/premissas.json > corpus/sorteio.json

# 2. Corpus: 40 premissas x 4 variantes, 10 eventos (modelo principal e secundário)
python scripts/run_corpus.py
NARRAE_MODEL=deepseek/deepseek-v4.1-flash python scripts/run_corpus.py --secondary

# 3. Auditoria do validador, a partir das narrativas e dos logs publicados
python scripts/audit_corpus.py corpus/google_gemini-3.8-flash \
    corpus/logs/google_gemini-3.8-flash --out corpus/auditoria/google_gemini-3.8-flash.md

# 4. Juiz: três rodadas independentes e voto de maioria
export NARRAE_MODEL=openai/gpt-6.1-terra
for r in a b c; do python scripts/run_judge.py corpus/google_gemini-3.8-flash --out runs/$r; done
python scripts/vote_judge.py runs/a runs/b runs/c --out runs/voto

# 5. Planilhas dos avaliadores: mesmo conteúdo de anotacao/; a chave sai em
#    anotacao/chave.json, igual a corpus/chave.json
python scripts/build_sheets.py corpus/google_gemini-3.8-flash --out anotacao/

# 6. Análise (precisa das planilhas preenchidas; ver abaixo)
python scripts/analyze.py <pasta-das-planilhas-preenchidas> --out corpus/analise/
```

O passo 3 reproduz `corpus/auditoria/` exatamente. A calibração do juiz contra o
gabarito do piloto é `scripts/compare_judge.py`.

## O que não está aqui

- **As planilhas preenchidas pelos avaliadores não são publicadas.** Por isso o
  passo 6 não roda a partir deste repositório; o resultado dele está em
  `corpus/analise/analise.md`. Sem planilhas, `analyze.py` recusa rodar, de
  propósito: o juiz por condição não se olha antes dos dados humanos. Para
  testar o pipeline, `--shuffle SEED` embaralha as condições dentro de cada
  premissa.
- **Os `manifest.json` citam um commit (`8e8c1a8`) do repositório privado onde o
  código foi desenvolvido**, que não é este. O código aqui é o mesmo, sem o
  material de desenvolvimento.
