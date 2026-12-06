# Piloto: conjunto de desenvolvimento

16 narrativas do piloto, usadas só para calibrar o protocolo de anotação e o
prompt do juiz (`corpus/calibracao_piloto.json`). Não são dado do corpus.

- p01 e p02: Gemini (`google/gemini-3.8-flash`), rodada v2, quatro variantes.
- p02-deepseek: DeepSeek (`deepseek/deepseek-v4.1-flash`), quatro variantes.
- p03: da comparação entre modelos, não do Gemini: C1o no Qwen, C1i no Haiku,
  C2 e C3 no DeepSeek-1017 (o campo `model` de cada arquivo diz qual).

Cada arquivo tem o nome do `narrative_id` que traz dentro.
