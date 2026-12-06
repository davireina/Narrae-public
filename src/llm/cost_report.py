"""
Classificação de falha de entrega: função pura sobre `CallRecord`.

Sem rede, sem `call_llm`, sem `src/loop`: recebe o registro cru do
`RecordingClient` e diz se a chamada entregou o que o protocolo prometia.

Dois tipos de falha, que NÃO se misturam:

    - FALHA DE ENTREGA (este módulo): o provider não devolveu o que o protocolo
      prometia. Espelha exatamente o que `call_llm` converte em
      `NarraeLLMError`: transporte (429/5xx/timeout), `choices=[]`, ausência de
      `tool_call` no modo estruturado, prosa vazia no modo texto. É o que o
      retry de entrega absorve.
    - DEFEITO DE FORMATO e REJEIÇÃO SEMÂNTICA: `JSONDecodeError` /
      `ValidationError` (args fora do schema) e `DeltaRejected` (invariante
      violado) acontecem DEPOIS da resposta e não são visíveis ao gravador.
      Quem os conta é o log do loop, por evento.

`classify_call` olha só os sinais crus: não reimplementa o parsing de
`call_llm`. Se `call_llm` mudar o que considera falha, esta função precisa
acompanhar (os testes de `test_cost_report.py` fixam a correspondência).
"""

from __future__ import annotations

from .recording import CallRecord


def classify_call(record: CallRecord) -> str | None:
    """Tipo de falha de entrega da chamada, ou `None` se entregou.

    Tipos: `transport:<ExceptionName>`, `no_choices`, `no_tool_call`
    (só estruturado), `empty_prose` (só texto).
    """
    if record.transport_error is not None:
        return f"transport:{record.transport_error}"
    if not record.has_choices:
        return "no_choices"
    if record.structured:
        return None if record.has_tool_call else "no_tool_call"
    return "empty_prose" if record.content_empty else None
