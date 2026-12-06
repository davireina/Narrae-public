"""
Testes de src/llm — chamada isolada ao provider, sem rede real.

Um dublê mínimo por duck typing substitui `openai.OpenAI`: expõe só
`.chat.completions.create(**kwargs)`, com as mesmas formas de retorno
(`response.choices[0].message.{content,tool_calls}`, `finish_reason`) que
`call_llm` lê. Nenhum teste aqui toca o provider de verdade.

O provider é o OpenRouter, com o modelo padrão `DEFAULT_MODEL`
(gemini-3.8-flash; override por `NARRAE_MODEL`). Os testes que fixam o modelo
usam um fictício no ambiente.
"""

import json
from typing import Annotated

import httpx
import pytest
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, Field, ValidationError

from src.llm import (
    _STRUCTURED_OUTPUT_TOOL_NAME,
    API_KEY_ENV,
    BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_REASONING,
    DEFAULT_SERVICE_TIER,
    MODEL_ENV,
    REASONING_ENV,
    SERVICE_TIER_ENV,
    STRUCTURED_EXTRA_BODY,
    NarraeConfigError,
    NarraeLLMError,
    call_llm,
    request_options,
    resolve_model,
    tool_schema,
)
from src.schemas import Bootstrap, Delta

MODEL = "fornecedor/modelo-de-teste"


@pytest.fixture(autouse=True)
def _model_in_env(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, MODEL)
    # um .env local com tier/reasoning não pode mudar o que estes testes pedem
    monkeypatch.delenv(SERVICE_TIER_ENV, raising=False)
    monkeypatch.delenv(REASONING_ENV, raising=False)


class _FakeFunction:
    def __init__(self, arguments: str, name: str = _STRUCTURED_OUTPUT_TOOL_NAME):
        self.name = name
        self.arguments = arguments  # string JSON, como a API devolve


class _FakeToolCall:
    def __init__(self, function: _FakeFunction, id: str = "call_1"):
        self.function = function
        self.id = id


class _FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message: _FakeMessage, finish_reason: str = "stop"):
        self.message = message
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, choices: list):
        self.choices = choices


class _FakeCompletions:
    """Grava os kwargs da última chamada e devolve (ou levanta) o que o
    teste configurar."""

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


class _FakeOpenAIAPIError(OpenAIAPIError):
    """`openai.APIError` real exige `request`/`body` no construtor (e a
    assinatura varia entre versões do SDK). Subclasse que bypassa o
    `__init__` real continua sendo `isinstance(..., openai.APIError)`, que
    é tudo que o `except` de `call_llm` verifica."""

    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)


class Foo(BaseModel):
    x: int
    name: str


def _text_response(content, finish_reason: str = "stop") -> _FakeResponse:
    return _FakeResponse(choices=[_FakeChoice(_FakeMessage(content=content), finish_reason)])


def _tool_call_response(arguments: dict | str) -> _FakeResponse:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    message = _FakeMessage(tool_calls=[_FakeToolCall(_FakeFunction(raw))])
    return _FakeResponse(choices=[_FakeChoice(message, "tool_calls")])


# --- modo texto (prosa) -------------------------------------------------


def test_call_llm_text_mode_returns_raw_text():
    client = _FakeClient(result=_text_response("era uma vez"))

    result = call_llm("prompt de prosa", client=client)

    assert result == "era uma vez"
    last_call = client.chat.completions.last_call
    assert last_call["model"] == MODEL
    assert last_call["messages"] == [{"role": "user", "content": "prompt de prosa"}]
    assert "tools" not in last_call
    assert "tool_choice" not in last_call


def test_call_llm_text_mode_raises_on_none_content():
    client = _FakeClient(result=_text_response(None))

    with pytest.raises(NarraeLLMError):
        call_llm("prompt de prosa", client=client)


@pytest.mark.parametrize("empty", ["", "   ", "\n\t "])
def test_call_llm_text_mode_raises_on_empty_content(empty):
    """Já se observou o provider devolver `content` vazio com
    `finish_reason="stop"` na amostra de texto. String vazia não é prosa —
    sem este guard ela passaria como evento sem texto."""
    client = _FakeClient(result=_text_response(empty))

    with pytest.raises(NarraeLLMError, match="finish_reason='stop'"):
        call_llm("prompt de prosa", client=client)


def test_call_llm_raises_when_no_choices():
    client = _FakeClient(result=_FakeResponse(choices=[]))

    with pytest.raises(NarraeLLMError):
        call_llm("prompt de prosa", client=client)


# --- modo estruturado (delta) -------------------------------------------


def test_call_llm_structured_mode_returns_validated_model():
    client = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}))

    result = call_llm("prompt de delta", response_schema=Foo, client=client)

    assert result == Foo(x=1, name="a")


def test_call_llm_structured_mode_forces_named_tool_with_pydantic_schema():
    client = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}))

    call_llm("prompt de delta", response_schema=Foo, client=client)

    last_call = client.chat.completions.last_call
    tool = last_call["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == _STRUCTURED_OUTPUT_TOOL_NAME
    assert tool["function"]["parameters"] == tool_schema(Foo)
    # nomeado (forçado), não "auto" nem "required"
    assert last_call["tool_choice"] == {
        "type": "function",
        "function": {"name": _STRUCTURED_OUTPUT_TOOL_NAME},
    }


def test_call_llm_structured_mode_raises_when_model_answers_in_free_text():
    """O forçamento é do protocolo, não garantia de entrega: já se
    observou resposta curta sem tool_call mesmo com `required`."""
    message = _FakeMessage(content="não chamei a function", tool_calls=None)
    client = _FakeClient(result=_FakeResponse(choices=[_FakeChoice(message)]))

    with pytest.raises(NarraeLLMError, match="tool_call"):
        call_llm("prompt de delta", response_schema=Foo, client=client)


def test_call_llm_structured_mode_raises_when_tool_calls_is_empty_list():
    message = _FakeMessage(tool_calls=[])
    client = _FakeClient(result=_FakeResponse(choices=[_FakeChoice(message)]))

    with pytest.raises(NarraeLLMError):
        call_llm("prompt de delta", response_schema=Foo, client=client)


def test_call_llm_structured_mode_rejects_args_that_violate_schema():
    client = _FakeClient(result=_tool_call_response({"x": "não é um int", "name": "a"}))

    with pytest.raises(ValidationError):  # não é erro de transporte
        call_llm("prompt de delta", response_schema=Foo, client=client)


def test_call_llm_structured_mode_does_not_wrap_malformed_json_args():
    """JSON quebrado é defeito de formato do modelo, como violar o schema:
    propaga como está (quem trata é o retry), não vira transporte."""
    client = _FakeClient(result=_tool_call_response('{"x": 1, "name": '))

    with pytest.raises(json.JSONDecodeError):
        call_llm("prompt de delta", response_schema=Foo, client=client)


# --- erros de transporte -------------------------------------------------


def test_call_llm_wraps_openai_api_error():
    client = _FakeClient(error=_FakeOpenAIAPIError("rate limited"))

    with pytest.raises(NarraeLLMError):
        call_llm("prompt", client=client)


def test_call_llm_wraps_httpx_error():
    client = _FakeClient(error=httpx.ConnectError("connection refused"))

    with pytest.raises(NarraeLLMError):
        call_llm("prompt", client=client)


def test_call_llm_does_not_wrap_unrelated_exceptions():
    """Um bug de chamada (ex.: TypeError) não deve virar NarraeLLMError —
    só falha de transporte é normalizada; o resto propaga como está."""
    client = _FakeClient(error=TypeError("bug de programação, não de rede"))

    with pytest.raises(TypeError):
        call_llm("prompt", client=client)


# --- cliente default -----------------------------------------------------


def test_call_llm_builds_default_client_from_env(monkeypatch):
    """Sem `client`, `call_llm` constrói o `OpenAI` apontado para o OpenRouter
    com a chave de `OPENROUTER_API_KEY`"""
    captured = {}

    class _RecordingOpenAI(_FakeClient):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(result=_text_response("era uma vez"))

    monkeypatch.setenv(API_KEY_ENV, "sk-or-chave-de-teste")
    monkeypatch.setattr("src.llm.OpenAI", _RecordingOpenAI)

    result = call_llm("prompt de prosa")

    assert result == "era uma vez"
    assert captured["api_key"] == "sk-or-chave-de-teste"
    assert captured["base_url"] == BASE_URL == "https://openrouter.ai/api/v1"


def test_call_llm_default_client_requires_api_key(monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    with pytest.raises(KeyError, match="OPENROUTER_API_KEY"):
        call_llm("prompt de prosa")


# --- modelo e roteamento (OpenRouter) -----------------------------


def test_model_comes_from_env_when_not_explicit():
    assert resolve_model() == MODEL
    assert resolve_model("outro/modelo") == "outro/modelo"  # explícito vence


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_model_falls_back_to_the_experiment_model(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(MODEL_ENV, raising=False)
    else:
        monkeypatch.setenv(MODEL_ENV, value)
    assert resolve_model() == DEFAULT_MODEL == "google/gemini-3.8-flash"
    client = _FakeClient(result=_text_response("x"))
    call_llm("prompt", client=client)
    assert client.chat.completions.last_call["model"] == DEFAULT_MODEL


def test_explicit_model_overrides_env():
    client = _FakeClient(result=_text_response("x"))
    call_llm("prompt", client=client, model="outro/modelo")
    assert client.chat.completions.last_call["model"] == "outro/modelo"


def test_structured_call_requires_providers_that_honor_all_parameters():
    client = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}))

    call_llm("prompt", response_schema=Foo, client=client)

    extra = client.chat.completions.last_call["extra_body"]
    assert extra["provider"] == STRUCTURED_EXTRA_BODY["provider"] == {"require_parameters": True}


def test_text_call_sends_no_routing_constraint():
    client = _FakeClient(result=_text_response("x"))
    call_llm("prompt", client=client)
    assert "provider" not in client.chat.completions.last_call["extra_body"]


# --- service_tier e reasoning opcionais (custo/latência) ---------------------


def test_request_options_default_is_the_experiment_configuration():
    assert (DEFAULT_SERVICE_TIER, DEFAULT_REASONING) == ("flex", "low")
    assert request_options() == {"service_tier": "flex", "reasoning": {"effort": "low"}}


def test_request_options_maps_tier_and_reasoning():
    assert request_options("flex", "low") == {
        "service_tier": "flex",
        "reasoning": {"effort": "low"},
    }
    # o que não é passado cai no padrão do experimento
    assert request_options(reasoning="off") == {
        "service_tier": "flex",
        "reasoning": {"enabled": False},
    }


def test_request_options_env_and_explicit_precedence(monkeypatch):
    monkeypatch.setenv(SERVICE_TIER_ENV, "priority")
    monkeypatch.setenv(REASONING_ENV, "high")
    assert request_options() == {"service_tier": "priority", "reasoning": {"effort": "high"}}
    assert request_options("flex", "off") == {
        "service_tier": "flex",
        "reasoning": {"enabled": False},
    }


@pytest.mark.parametrize(
    ("tier", "level"), [("flx", None), (None, "ultra"), ("fast", None)]
)
def test_request_options_rejects_unknown_values(tier, level):
    with pytest.raises(NarraeConfigError):
        request_options(tier, level)


def test_structured_call_merges_options_with_routing_constraint():
    client = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}))
    call_llm("prompt", response_schema=Foo, client=client, service_tier="flex", reasoning="low")
    extra = client.chat.completions.last_call["extra_body"]
    assert extra == {
        "provider": {"require_parameters": True},
        "service_tier": "flex",
        "reasoning": {"effort": "low"},
    }
    assert STRUCTURED_EXTRA_BODY == {"provider": {"require_parameters": True}}  # não mutado


def test_text_call_sends_options_without_routing_constraint():
    client = _FakeClient(result=_text_response("x"))
    call_llm("prompt", client=client)
    assert client.chat.completions.last_call["extra_body"] == {
        "service_tier": "flex",
        "reasoning": {"effort": "low"},
    }


def test_explicit_option_overrides_default_for_comparisons():
    client = _FakeClient(result=_text_response("x"))
    call_llm("prompt", client=client, service_tier="default", reasoning="high")
    assert client.chat.completions.last_call["extra_body"] == {
        "service_tier": "default",
        "reasoning": {"effort": "high"},
    }


def test_invalid_option_sends_nothing():
    client = _FakeClient(result=_text_response("x"))
    with pytest.raises(NarraeConfigError):
        call_llm("prompt", client=client, service_tier="flx")
    assert client.chat.completions.last_call is None


# --- tool_schema: parâmetros da ferramenta sem texto de desenvolvedor --


def _annotations(node, inside_names=False):
    """Todas as anotações `description` de um schema, ignorando NOMES de
    propriedade e valores de dado (mesma leitura de `tool_schema`)."""
    found = []
    if isinstance(node, list):
        for item in node:
            found += _annotations(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if inside_names:
                found += _annotations(value)
            elif key == "description":
                found.append(value)
            elif key in ("default", "const", "enum", "examples"):
                continue
            else:
                found += _annotations(value, inside_names=key in ("properties", "$defs"))
    return found


def _shape(node, inside_names=False):
    """O schema sem as anotações, por um caminho independente do de
    `tool_schema`: o que precisa sobrar igual."""
    if isinstance(node, list):
        return [_shape(item) for item in node]
    if not isinstance(node, dict):
        return node
    if inside_names:
        return {name: _shape(sub) for name, sub in node.items()}
    return {
        key: (value if key in ("default", "const", "enum", "examples")
              else _shape(value, inside_names=key in ("properties", "$defs")))
        for key, value in node.items()
        if key != "description"
    }


@pytest.mark.parametrize("model", [Delta, Bootstrap], ids=lambda m: m.__name__)
def test_tool_schema_drops_every_description_annotation(model):
    assert _annotations(model.model_json_schema())  # havia docstring a remover
    assert _annotations(tool_schema(model)) == []


@pytest.mark.parametrize("model", [Delta, Bootstrap], ids=lambda m: m.__name__)
def test_tool_schema_keeps_the_shape(model):
    # tipos, required, enums, $defs/$ref e defaults intactos
    assert tool_schema(model) == _shape(model.model_json_schema())


def test_tool_schema_no_longer_tells_the_model_what_is_unchecked():
    # motivo do teste: a docstring de `RelationalChange` dizia ao modelo que
    # `basis_facts` vazio não é verificado
    original = json.dumps(Delta.model_json_schema(), ensure_ascii=False)
    sent = json.dumps(tool_schema(Delta), ensure_ascii=False)
    assert "não é verificada" in original and "invariante" in original
    assert "não é verificada" not in sent and "invariante" not in sent


class _Tricky(BaseModel):
    description: str  # campo CHAMADO description: é nome, não anotação
    note: str = Field(default="x", description="texto para desenvolvedor")
    meta: dict = Field(default_factory=lambda: {"description": "dado"})
    extra: dict = {"description": "default é dado"}
    tags: list[Annotated[str, Field(description="anotação aninhada em items")]] = []


def test_tool_schema_keeps_a_property_named_description_and_data_defaults():
    schema = tool_schema(_Tricky)

    assert "description" in schema["properties"]
    assert "description" in schema["required"]
    assert "description" not in schema["properties"]["note"]
    assert schema["properties"]["extra"]["default"] == {"description": "default é dado"}
    assert "description" not in schema["properties"]["tags"]["items"]


def test_tool_schema_is_pure():
    first = tool_schema(Delta)
    first["properties"].clear()
    assert tool_schema(Delta)["properties"]
    assert _annotations(Delta.model_json_schema())  # o Pydantic não foi tocado


class _Documented(BaseModel):
    """Docstring escrita para desenvolvedor: não pode chegar ao modelo."""

    x: int = Field(description="também não")


def test_call_llm_sends_the_tool_schema_without_annotations():
    client = _FakeClient(result=_tool_call_response({"x": 1}))

    call_llm("prompt", response_schema=_Documented, client=client)

    sent = client.chat.completions.last_call["tools"][0]["function"]["parameters"]
    assert _annotations(_Documented.model_json_schema())
    assert _annotations(sent) == []
