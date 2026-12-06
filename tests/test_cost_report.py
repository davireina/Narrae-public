"""
Testes de src/llm/cost_report — classificação de falha de entrega. Função pura
sobre `CallRecord`, sem rede.
"""

import pytest

from src.llm.cost_report import classify_call
from src.llm.recording import CallRecord


def _rec(
    *,
    structured: bool = True,
    started_s: float = 0.0,
    latency_s: float = 10.0,
    prompt_tokens: int | None = 800,
    completion_tokens: int | None = 200,
    finish_reason: str | None = "stop",
    has_choices: bool = True,
    has_tool_call: bool | None = None,
    content_empty: bool | None = None,
    transport_error: str | None = None,
) -> CallRecord:
    """Registro de uma chamada que ENTREGOU, salvo o que o teste sobrescrever."""
    if has_tool_call is None:
        has_tool_call = structured
    if content_empty is None:
        content_empty = structured  # tool_call sem texto / prosa com texto
    return CallRecord(
        started_s=started_s,
        structured=structured,
        latency_s=latency_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        has_choices=has_choices,
        has_tool_call=has_tool_call,
        content_empty=content_empty,
        transport_error=transport_error,
    )


# --- classify_call: espelha o que call_llm trata como NarraeLLMError -------


def test_delivered_structured_call_is_not_a_failure():
    assert classify_call(_rec(structured=True)) is None


def test_delivered_prose_call_is_not_a_failure():
    assert classify_call(_rec(structured=False)) is None


def test_transport_error_is_classified_with_exception_name():
    record = _rec(transport_error="RateLimitError", has_choices=False)
    assert classify_call(record) == "transport:RateLimitError"


def test_transport_error_wins_over_other_signals():
    record = _rec(transport_error="ConnectError", has_choices=False, content_empty=True)
    assert classify_call(record) == "transport:ConnectError"


@pytest.mark.parametrize("structured", [True, False])
def test_empty_choices_is_a_failure_in_both_phases(structured):
    record = _rec(structured=structured, has_choices=False, has_tool_call=False)
    assert classify_call(record) == "no_choices"


def test_structured_without_tool_call_is_a_failure():
    assert classify_call(_rec(structured=True, has_tool_call=False)) == "no_tool_call"


def test_structured_ignores_content_emptiness():
    """`call_llm` em modo estruturado só exige `tool_call`; texto vazio
    ao lado dele é o normal, não falha."""
    assert classify_call(_rec(structured=True, has_tool_call=True, content_empty=True)) is None


def test_prose_with_empty_content_is_a_failure():
    record = _rec(structured=False, content_empty=True)
    assert classify_call(record) == "empty_prose"


def test_prose_ignores_tool_call_presence():
    """`call_llm` em modo texto só exige conteúdo; não olha `tool_calls`."""
    record = _rec(structured=False, has_tool_call=True, content_empty=False)
    assert classify_call(record) is None
