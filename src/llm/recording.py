"""Cliente gravador: mede uso e latência por chamada ao LLM sem mudar o contrato
de `call_llm`.

`call_llm` devolve só texto/modelo validado, então tokens e latência não saem
dele. `RecordingClient` embrulha o cliente injetável e observa cada
`chat.completions.create`, com a mesma superfície duck-typed que `call_llm`
consome.

Invariante protegido: o gravador é TRANSPARENTE. Devolve o mesmo objeto de
resposta, ou relança a mesma exceção, que o cliente interno; `call_llm` e
`src/loop` não mudam. Guarda SINAIS CRUS, não a classificação de falha: decidir
que resposta sem `tool_call` ou com prosa vazia é `NarraeLLMError` é de
`call_llm`, e duplicar isso criaria duas fontes de verdade. A taxa de falha por
tipo é derivada depois, dos `CallRecord`, por `cost_report`.

Latência: para cada 429 aparecer como `transport_error`, o cliente deve ser
construído com `max_retries=0`, responsabilidade de quem o constrói.

Persistência: `on_call`, opcional, recebe cada chamada como `CallObservation`
(o `CallRecord` + request e resposta ou exceção inteiros); é por ali que o
`JsonlCallLog` (`src/runlog`) grava. Erro do `on_call` PROPAGA (no caminho de
erro, com a exceção do provider como `__context__`): chamada que aconteceu e
não ficou no log invalida a rodada. É a única exceção à transparência.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CallRecord:
    """Sinais crus de UMA chamada a `chat.completions.create`.

    Campos de conteúdo só são observáveis quando há `choices`. Sem
    `choices` (`has_choices=False`), `finish_reason` é `None`,
    `has_tool_call` é `False` e `content_empty` é `True`: `has_choices`
    desambigua esse caso de uma prosa realmente vazia.

    `started_s` é a leitura do `clock` no início da chamada: um offset
    relativo (origem arbitrária), útil só para ordenar chamadas e medir o
    intervalo entre elas. Não é horário de parede.

    `structured` diz se o REQUEST pediu saída estruturada (tem `tools`),
    lido dos kwargs de `create`. É o que separa a chamada de delta da de
    prosa sem depender da posição: um delta que falha não gera a chamada de
    prosa do mesmo evento, então paridade ímpar/par quebraria.

    `transport_error` é o NOME DO TIPO da exceção levantada pelo cliente
    interno (ex.: `"RateLimitError"`), qualquer que seja. Quando há erro,
    não há resposta, então os demais campos de conteúdo ficam nos valores
    de "sem choices" e os tokens em `None`.
    """

    started_s: float
    structured: bool
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    has_choices: bool
    has_tool_call: bool
    content_empty: bool
    transport_error: str | None


@dataclass(frozen=True)
class CallObservation:
    """
    Tudo o que o gravador viu de UMA chamada: os sinais crus, o request (os kwargs
    de `create`, como enviados) e a resposta ou a exceção (um dos dois é `None`).
    Entregue a `on_call`.
    """

    record: CallRecord
    request: Mapping[str, Any]
    response: Any | None
    error: BaseException | None


def _build_record(
    started_s: float, structured: bool, latency_s: float, response: Any
) -> CallRecord:
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)

    choices = getattr(response, "choices", None) or []
    if not choices:
        return CallRecord(
            started_s=started_s,
            structured=structured,
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=None,
            has_choices=False,
            has_tool_call=False,
            content_empty=True,
            transport_error=None,
        )

    choice = choices[0]
    message = choice.message
    content = getattr(message, "content", None)
    return CallRecord(
        started_s=started_s,
        structured=structured,
        latency_s=latency_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=getattr(choice, "finish_reason", None),
        has_choices=True,
        has_tool_call=bool(getattr(message, "tool_calls", None)),
        content_empty=content is None or not content.strip(),
        transport_error=None,
    )


class _RecordingCompletions:
    def __init__(
        self,
        inner: Any,
        records: list[CallRecord],
        clock: Callable[[], float],
        on_call: Callable[[CallObservation], None] | None,
    ) -> None:
        self._inner = inner
        self._records = records
        self._clock = clock
        self._on_call = on_call

    def create(self, **kwargs: Any) -> Any:
        structured = "tools" in kwargs
        start = self._clock()
        try:
            response = self._inner.chat.completions.create(**kwargs)
        except Exception as exc:
            record = CallRecord(
                started_s=start,
                structured=structured,
                latency_s=self._clock() - start,
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason=None,
                has_choices=False,
                has_tool_call=False,
                content_empty=True,
                transport_error=type(exc).__name__,
            )
            self._records.append(record)
            if self._on_call is not None:
                self._on_call(CallObservation(record, kwargs, None, exc))
            raise
        record = _build_record(start, structured, self._clock() - start, response)
        self._records.append(record)
        if self._on_call is not None:
            self._on_call(CallObservation(record, kwargs, response, None))
        return response


class _RecordingChat:
    def __init__(self, completions: _RecordingCompletions) -> None:
        self.completions = completions


class RecordingClient:
    """
    Embrulha um cliente `openai`-like e grava um `CallRecord` por chamada em
    `records`.

    Expõe só `.chat.completions.create(**kwargs)`, a mesma superfície que
    `call_llm` consome. `clock` é injetável para tornar a latência determinística
    em teste. `on_call` recebe cada chamada já gravada.
    """

    def __init__(
        self,
        inner: Any,
        *,
        clock: Callable[[], float] = time.perf_counter,
        on_call: Callable[[CallObservation], None] | None = None,
    ) -> None:
        self.records: list[CallRecord] = []
        self.chat = _RecordingChat(
            _RecordingCompletions(inner, self.records, clock, on_call)
        )