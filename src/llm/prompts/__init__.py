"""
Prompts versionados do LLM fixo do experimento.

Um módulo por prompt, refletindo os três pontos de chamada distintos:
inicialização (bootstrap), delta por evento e prosa por evento. `_shared.py`
guarda o texto comum ao bootstrap e ao delta (guia dos eixos relacionais).

Tudo o que os prompts pedem além do que o validador verifica é mitigação, não
verificação; os testes (`tests/test_prompts.py`) conferem só a estrutura dos
templates.
"""