"""
Testes de src/llm/recording — cliente gravador, sem rede real.

Mesmo padrão de dublê duck-typed de `test_llm.py` (só
`.chat.completions.create(**kwargs)`), acrescido de `usage`. O relógio é
injetado para a latência ser determinística.
"""

import json

import httpx
import pytest
from pydantic import BaseModel

from src.llm import _STRUCTURED_OUTPUT_TOOL_NAME, MODEL_ENV, NarraeLLMError, call_llm
from src.llm.recording import CallRecord, RecordingClient


@pytest.fixture(autouse=True)
def _model_in_env(monkeypatch):
    """`call_llm` lê o modelo de `NARRAE_MODEL` (sem default)."""
    monkeypatch.setenv(MODEL_ENV, "fornecedor/modelo-de-teste")


class _FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeFunction:
    def __init__(self, arguments: str):
        self.name = _STRUCTURED_OUTPUT_TOOL_NAME
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, function: _FakeFunction):
        self.function = function
        self.id = "call_1"


class _FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message: _FakeMessage, finish_reason: str = "stop"):
        self.message = message
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, choices: list, usage: _FakeUsage | None = None):
        self.choices = choices
        self.usage = usage


class _FakeCompletions:
    def __init__(self, result=None, error: Exception | None = None):
        self._result = result
        self._error = error
        self.last_call: dict | None = None

    def create(self, **kwargs):
        self.last_call = kwargs
        if self._error is not None:
            raise self._error
        return self._result


class _FakeChat:
    def __init__(self, completions: _FakeCompletions):
        self.completions = completions


class _FakeClient:
    def __init__(self, result=None, error: Exception | None = None):
        self.chat = _FakeChat(_FakeCompletions(result=result, error=error))


class _StepClock:
    """Relógio que avança `step` a cada leitura: cada chamada ao gravador
    lê duas vezes (início e fim), então a latência medida é sempre `step`."""

    def __init__(self, step: float = 2.5):
        self._t = 0.0
        self._step = step

    def __call__(self) -> float:
        self._t += self._step
        return self._t


class Foo(BaseModel):
    x: int
    name: str


def _text_response(content, usage=None, finish_reason="stop") -> _FakeResponse:
    return _FakeResponse(
        choices=[_FakeChoice(_FakeMessage(content=content), finish_reason)], usage=usage
    )


def _tool_call_response(arguments: dict, usage=None) -> _FakeResponse:
    message = _FakeMessage(tool_calls=[_FakeToolCall(_FakeFunction(json.dumps(arguments)))])
    return _FakeResponse(choices=[_FakeChoice(message, "tool_calls")], usage=usage)


def _recording(inner: _FakeClient) -> RecordingClient:
    return RecordingClient(inner, clock=_StepClock())


# --- transparência --------------------------------------------------------


def test_returns_same_response_object_and_forwards_kwargs():
    response = _text_response("era uma vez", usage=_FakeUsage(10, 5))
    inner = _FakeClient(result=response)
    client = _recording(inner)

    got = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "p"}])

    assert got is response
    assert inner.chat.completions.last_call == {
        "model": "m",
        "messages": [{"role": "user", "content": "p"}],
    }


def test_reraises_same_exception_instance():
    error = httpx.ConnectError("connection refused")
    client = _recording(_FakeClient(error=error))

    with pytest.raises(httpx.ConnectError) as excinfo:
        client.chat.completions.create(model="m")

    assert excinfo.value is error


# --- campos do registro ---------------------------------------------------


def test_records_text_response_with_usage_and_latency():
    client = _recording(_FakeClient(result=_text_response("prosa", usage=_FakeUsage(120, 300))))

    client.chat.completions.create(model="m")

    assert client.records == [
        CallRecord(
            started_s=2.5,
            structured=False,
            latency_s=2.5,
            prompt_tokens=120,
            completion_tokens=300,
            finish_reason="stop",
            has_choices=True,
            has_tool_call=False,
            content_empty=False,
            transport_error=None,
        )
    ]


def test_records_tool_call_response():
    response = _tool_call_response({"x": 1, "name": "a"}, usage=_FakeUsage(900, 30))
    client = _recording(_FakeClient(result=response))

    client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.has_tool_call is True
    assert record.finish_reason == "tool_calls"
    assert record.content_empty is True  # tool_call sem texto
    assert (record.prompt_tokens, record.completion_tokens) == (900, 30)


def test_missing_usage_records_none_not_error():
    client = _recording(_FakeClient(result=_text_response("prosa", usage=None)))

    client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.prompt_tokens is None
    assert record.completion_tokens is None
    assert record.has_choices is True


def test_empty_choices_recorded_distinct_from_empty_content():
    """`choices=[]` (já observado ao vivo) e prosa vazia são falhas
    diferentes; `has_choices` é o que as distingue no registro."""
    client = _recording(_FakeClient(result=_FakeResponse(choices=[], usage=_FakeUsage(50, 0))))

    client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.has_choices is False
    assert record.finish_reason is None
    assert record.has_tool_call is False
    assert record.content_empty is True
    assert record.prompt_tokens == 50


@pytest.mark.parametrize("content", [None, "", "   ", "\n\t "])
def test_empty_content_is_flagged(content):
    client = _recording(_FakeClient(result=_text_response(content)))

    client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.has_choices is True
    assert record.content_empty is True
    assert record.has_tool_call is False


def test_empty_tool_calls_list_is_not_a_tool_call():
    message = _FakeMessage(content="texto", tool_calls=[])
    response = _FakeResponse(choices=[_FakeChoice(message)])
    client = _recording(_FakeClient(result=response))

    client.chat.completions.create(model="m")

    assert client.records[0].has_tool_call is False


def test_degenerate_prose_is_not_classified_by_the_recorder():
    """Prosa degenerada (`content` nulo mas com tokens gastos, já
    observada ao vivo) é registrada como crua; classificar é de `call_llm` e `cost_report`."""
    client = _recording(_FakeClient(result=_text_response(None, usage=_FakeUsage(100, 33))))

    client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.content_empty is True
    assert record.completion_tokens == 33
    assert record.transport_error is None


# --- falha de transporte --------------------------------------------------


def test_transport_error_is_recorded_with_type_name_then_reraised():
    client = _recording(_FakeClient(error=httpx.ConnectError("boom")))

    with pytest.raises(httpx.ConnectError):
        client.chat.completions.create(model="m")

    (record,) = client.records
    assert record.transport_error == "ConnectError"
    assert record.started_s == 2.5
    assert record.latency_s == 2.5
    assert record.has_choices is False
    assert record.prompt_tokens is None
    assert record.completion_tokens is None


def test_unrelated_exception_is_recorded_and_reraised_too():
    """O gravador não decide o que é 'transporte': registra o tipo de
    qualquer exceção e relança. Quem normaliza é `call_llm`."""
    client = _recording(_FakeClient(error=TypeError("bug")))

    with pytest.raises(TypeError):
        client.chat.completions.create(model="m")

    assert client.records[0].transport_error == "TypeError"


# --- acumulação -----------------------------------------------------------


def test_records_accumulate_in_call_order():
    inner = _FakeClient(result=_text_response("a", usage=_FakeUsage(1, 1)))
    client = _recording(inner)

    client.chat.completions.create(model="m")
    inner.chat.completions._result = _FakeResponse(choices=[])
    client.chat.completions.create(model="m")

    assert [r.has_choices for r in client.records] == [True, False]


def test_structured_flag_follows_presence_of_tools_in_request():
    client = _recording(_FakeClient(result=_text_response("a")))

    client.chat.completions.create(model="m", tools=[{"type": "function"}])
    client.chat.completions.create(model="m")

    assert [r.structured for r in client.records] == [True, False]


def test_structured_flag_is_recorded_on_transport_error_too():
    client = _recording(_FakeClient(error=httpx.ConnectError("boom")))

    with pytest.raises(httpx.ConnectError):
        client.chat.completions.create(model="m", tools=[{"type": "function"}])

    assert client.records[0].structured is True


def test_started_s_orders_calls_and_gives_interval_between_them():
    """Com o relógio de passo 2.5 (duas leituras por chamada), as chamadas
    começam em 2.5 e 7.5: o intervalo entre inícios é 5.0, que é o que
    permite ver o espaçamento entre as chamadas."""
    client = _recording(_FakeClient(result=_text_response("a")))

    client.chat.completions.create(model="m")
    client.chat.completions.create(model="m")

    first, second = client.records
    assert (first.started_s, second.started_s) == (2.5, 7.5)
    assert second.started_s - first.started_s == 5.0


# --- integração com call_llm ----------------------------------------------


def test_call_llm_result_is_unchanged_by_the_recorder():
    inner = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}, _FakeUsage(900, 30)))
    client = _recording(inner)

    result = call_llm("p", response_schema=Foo, client=client)

    assert result == Foo(x=1, name="a")
    assert len(client.records) == 1


def test_call_llm_failure_still_raises_and_leaves_raw_signals():
    """Resposta sem `tool_call`: `call_llm` levanta `NarraeLLMError`; o
    gravador, que só observa, registra os sinais crus dessa falha."""
    message = _FakeMessage(content="não chamei a function", tool_calls=None)
    client = _recording(_FakeClient(result=_FakeResponse(choices=[_FakeChoice(message)])))

    with pytest.raises(NarraeLLMError):
        call_llm("p", response_schema=Foo, client=client)

    (record,) = client.records
    assert record.has_choices is True
    assert record.has_tool_call is False
    assert record.transport_error is None