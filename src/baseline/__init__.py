"""
Condição C1: linha de base sem camadas.

O modelo decide e escreve: sem bootstrap, delta, estado, validação nem retry
semântico. Os prompts estão em `src/llm/prompts/baseline.py`; o registro é o
`BaselineRecord` (`src/runlog`). Dois modos, `oneshot` e `incremental` (ver o
módulo de prompts). No artigo, `oneshot` corresponde a CU (exploratória) e
`incremental` a C1; nos ids de arquivo, `c1o` e `c1i`.

Invariantes protegidos:
    1. o mesmo ESTILO de C2/C3 (os trechos vêm do `PROSE_PROMPT`, teste);
    2. exatamente `n_events` parágrafos no registro, nos dois modos: a unidade
       que a anotação compara com C2/C3;
    3. nenhuma chamada fora do log: toda chamada passa pelo `client` dentro de
       um `scope(phase="baseline")`.

Retry: entrega com o orçamento e a espera do loop (`_deliver`), esgotada →
`NarrativeAborted(seq, "baseline", False, ...)`. No oneshot, a contagem de
parágrafos errada é defeito de FORMATO: linha `format_error`, gasta uma de
`BASELINE_ATTEMPTS` e, esgotadas, aborta; C1 não tem fallback (o fallback é um
evento do grafo, e C1 não tem grafo). O incremental não tem formato a conferir:
cada resposta é a prosa de um evento, gravada verbatim, como em C2/C3.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from src.llm import NarraeLLMError, call_llm, resolve_model
from src.llm.prompts.baseline import INCREMENTAL_PROMPT, ONESHOT_PROMPT
from src.llm.prompts.prosa import render_previous
from src.loop import CONTINUITY_WINDOW, NarrativeAborted, _deliver
from src.runlog import BaselineMode, BaselineRecord, JsonlCallLog

BASELINE_ATTEMPTS = 3
"""
Tentativas do oneshot quando a contagem de parágrafos não bate (mesmo número das
tentativas semânticas do delta).
"""

_BLANK_LINE = re.compile(r"\n[ \t]*\n")


class ParagraphCountError(ValueError):
    """Resposta do oneshot com número de parágrafos diferente do pedido."""


def split_paragraphs(text: str, expected: int) -> tuple[str, ...]:
    """
    Divide a resposta do oneshot em parágrafos por linha em branco (o separador que
    o prompt pede); linhas dentro de um parágrafo (falas com travessão) ficam
    juntas. Cada parágrafo sai sem espaço nas pontas: a única normalização,
    semanticamente nula. Contagem diferente de `expected` → `ParagraphCountError`.
    """
    paragraphs = tuple(p.strip() for p in _BLANK_LINE.split(text.strip()) if p.strip())
    if len(paragraphs) != expected:
        raise ParagraphCountError(
            f"esperados {expected} parágrafos, vieram {len(paragraphs)}"
        )
    return paragraphs


def _oneshot(premise, n_events, log, client, sleep) -> tuple[str, ...]:
    prompt = ONESHOT_PROMPT.format(premise=premise, n_events=n_events)
    failure: BaseException | None = None
    for attempt in range(1, BASELINE_ATTEMPTS + 1):
        with log.scope(phase="baseline", attempt=attempt):
            try:
                text = _deliver(lambda: call_llm(prompt, client=client), sleep)
            except NarraeLLMError as exc:
                raise NarrativeAborted(0, "baseline", False, exc) from exc
            try:
                return split_paragraphs(text, n_events)
            except ParagraphCountError as exc:
                log.format_error(exc)
                failure = exc
    assert failure is not None
    raise NarrativeAborted(0, "baseline", False, failure) from failure


def _incremental(premise, n_events, log, client, sleep) -> tuple[str, ...]:
    history: list[str] = []
    for seq in range(1, n_events + 1):
        window = history[-CONTINUITY_WINDOW:]
        prompt = INCREMENTAL_PROMPT.format(premise=premise, previous=render_previous(window))
        with log.scope(phase="baseline", event_seq=seq):
            try:
                history.append(_deliver(lambda p=prompt: call_llm(p, client=client), sleep))
            except NarraeLLMError as exc:
                raise NarrativeAborted(seq, "baseline", False, exc) from exc
    return tuple(history)


def run_baseline(
    premise: str,
    *,
    n_events: int,
    mode: BaselineMode,
    narrative_id: str,
    genre: str,
    detail: str,
    log: JsonlCallLog,
    client,
    sleep: Callable[[float], None] = time.sleep,
) -> BaselineRecord:
    """
    Uma narrativa de C1. Devolve o `BaselineRecord`; gravá-lo (`write_baseline`) é
    do chamador, como em `run_narrative`.
    """
    if n_events < 1:
        raise ValueError(f"n_events precisa ser >= 1, veio {n_events}")
    if mode == "oneshot":
        paragraphs = _oneshot(premise, n_events, log, client, sleep)
    elif mode == "incremental":
        paragraphs = _incremental(premise, n_events, log, client, sleep)
    else:
        raise ValueError(f"modo de C1 desconhecido: {mode!r}")
    return BaselineRecord(
        narrative_id=narrative_id,
        mode=mode,
        model=resolve_model(None),
        premise=premise,
        genre=genre,
        detail=detail,
        paragraphs=paragraphs,
    )
