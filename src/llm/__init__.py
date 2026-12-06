"""Interface de function calling com o LLM fixo do experimento.

O LLM nunca recebe o grafo cru: a entrada é um contexto renderizado
(`EnrichedContext` ou o estado do delta) e a saída estruturada é sempre um
Delta (schema Pydantic) via tool schema. Chamada isolada ao provider, sem loop
nem logging estruturado, sem conhecer `graph`/`invariants`/`registry`/`validator`.

Provider: OpenRouter, via cliente `openai` apontado para `BASE_URL`, chave em
`OPENROUTER_API_KEY`. Modelo (`DEFAULT_MODEL`), tier `flex` e raciocínio `low`
valem para TODAS as condições; `resolve_model` e `request_options` aceitam
override por kwarg ou ambiente (`NARRAE_MODEL`, `NARRAE_SERVICE_TIER`,
`NARRAE_REASONING`), e o kwarg vence. `reasoning=off` não existe para este
modelo (o endpoint responde 400). Tokens de raciocínio contam como saída.

Estruturação: uma tool de um único parâmetro é derivada do JSON Schema do
modelo Pydantic e `tool_choice` NOMEADO força a chamada; os argumentos são
validados contra o modelo fora do processo do LLM. O forçamento é do
PROTOCOLO, não garantia de entrega: resposta sem `tool_call` e prosa vazia viram
`NarraeLLMError`, caminho previsto e tratado pelo retry.

`tool_schema` remove toda anotação `description` do JSON Schema: são
docstrings para quem lê o código e diriam ao modelo, por exemplo, que
`basis_facts` vazio "não é verificada". O prompt (`src/llm/prompts`) é a ÚNICA
fonte de instrução; o schema só dá a forma.

Erros: transporte (esgotados os retries do cliente) e resposta sem texto ou sem
`tool_call` -> `NarraeLLMError`; argumentos que não são JSON ou violam o schema
propagam como estão (defeito de formato, tratado pelo loop).
"""

from __future__ import annotations

import json
import os
from typing import TypeVar

import httpx
from openai import APIError, OpenAI
from pydantic import BaseModel

BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
MODEL_ENV = "NARRAE_MODEL"
DEFAULT_MODEL = "google/gemini-3.8-flash"
"""
Modelo do experimento (fixo em todas as condições). `NARRAE_MODEL` ou o kwarg
`model` só trocam o modelo para comparar, nunca no experimento.
"""

SERVICE_TIER_ENV = "NARRAE_SERVICE_TIER"
REASONING_ENV = "NARRAE_REASONING"
DEFAULT_SERVICE_TIER = "flex"
DEFAULT_REASONING = "low"
SERVICE_TIERS = frozenset({"default", "flex", "priority"})
REASONING_LEVELS = frozenset({"off", "minimal", "low", "medium", "high"})

STRUCTURED_EXTRA_BODY = {"provider": {"require_parameters": True}}
"""Só provedores que honram todos os parâmetros do pedido (OpenRouter,
provider routing): sem isso um provedor poderia ignorar o `tool_choice`."""
TIMEOUT_SECONDS = 120.0  # chamadas levam poucos segundos; não esperar o default de 600s

_STRUCTURED_OUTPUT_TOOL_NAME = "emit_structured_output"

T = TypeVar("T", bound=BaseModel)


_SCHEMA_DATA_KEYS = frozenset({"default", "const", "enum", "examples"})
"""Chaves cujo valor é DADO, não subschema: copiadas sem tocar (um default
que contenha a chave "description" é dado do usuário)."""

_SCHEMA_NAME_MAPS = frozenset({"properties", "$defs", "definitions", "patternProperties"})
"""Chaves cujo valor mapeia NOMES a subschemas: o nome nunca é anotação (um
campo chamado `description` continua no schema)."""


def _strip_descriptions(node: object) -> object:
    if isinstance(node, list):
        return [_strip_descriptions(item) for item in node]
    if not isinstance(node, dict):
        return node
    stripped: dict = {}
    for key, value in node.items():
        if key == "description":
            continue
        if key in _SCHEMA_DATA_KEYS:
            stripped[key] = value
        elif key in _SCHEMA_NAME_MAPS and isinstance(value, dict):
            stripped[key] = {name: _strip_descriptions(sub) for name, sub in value.items()}
        else:
            stripped[key] = _strip_descriptions(value)
    return stripped


def tool_schema(model: type[BaseModel]) -> dict:
    """
    JSON Schema de `model` para os parâmetros da ferramenta, sem nenhuma anotação
    `description`. Mesma estrutura de `model_json_schema()` (tipos, `required`,
    enums, `$defs`/`$ref`, defaults), só sem o texto escrito para desenvolvedores.
    Puro: monta dicionários novos.
    """
    return _strip_descriptions(model.model_json_schema())


class NarraeConfigError(RuntimeError):
    """
    Configuração do provider ausente (modelo não escolhido). Erro de quem roda, não
    do provider: nunca entra no retry.
    """


def resolve_model(model: str | None = None) -> str:
    """Modelo explícito, senão `NARRAE_MODEL`, senão `DEFAULT_MODEL`. Lido na
    hora da chamada (não na importação), para trocar de modelo entre rodadas
    sem reimportar. Vazio ou só espaços conta como ausente."""
    return (model or os.environ.get(MODEL_ENV, "")).strip() or DEFAULT_MODEL


def request_options(
    service_tier: str | None = None, reasoning: str | None = None
) -> dict:
    """Parâmetros de custo/latência para o corpo do pedido (OpenRouter).

    Explícito vence ambiente, que vence `DEFAULT_SERVICE_TIER` /
    `DEFAULT_REASONING`; vazio conta como ausente. `off` vira
    `reasoning: {"enabled": false}`; os demais níveis, `{"effort": nível}`.
    Valor desconhecido é `NarraeConfigError` (erro de digitação não pode
    virar um pedido silenciosamente diferente do que se quis testar).
    """
    tier = (
        (service_tier or os.environ.get(SERVICE_TIER_ENV, "")).strip().lower()
        or DEFAULT_SERVICE_TIER
    )
    level = (
        (reasoning or os.environ.get(REASONING_ENV, "")).strip().lower() or DEFAULT_REASONING
    )
    options: dict = {}
    if tier:
        if tier not in SERVICE_TIERS:
            raise NarraeConfigError(
                f"service_tier inválido {tier!r}: use um de {sorted(SERVICE_TIERS)}"
            )
        options["service_tier"] = tier
    if level:
        if level not in REASONING_LEVELS:
            raise NarraeConfigError(
                f"reasoning inválido {level!r}: use um de {sorted(REASONING_LEVELS)}"
            )
        options["reasoning"] = {"enabled": False} if level == "off" else {"effort": level}
    return options


class NarraeLLMError(Exception):
    """
    Falha ao obter do LLM o que foi pedido: erro de transporte normalizado a partir
    do SDK (rede, timeout, rate limit, 5xx/4xx), ou resposta sem o conteúdo
    esperado (prosa vazia, ou sem `tool_call` quando um response_schema foi
    pedido).

    Não implica política de retry: o retry semântico sobre violação de invariante (3
    tentativas + fallback) é do loop de geração, uma categoria de erro distinta
    desta.
    """


def call_llm(
    prompt: str,
    response_schema: type[T] | None = None,
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    service_tier: str | None = None,
    reasoning: str | None = None,
) -> str | T:
    """Chama o LLM fixo do experimento com um prompt já renderizado.

    Sem `response_schema`: devolve o texto bruto da resposta (uso: geração
    de prosa em texto livre). Texto vazio ou só espaços é erro, não prosa.

    Com `response_schema` (um modelo Pydantic): força a saída via function
    calling (`tool_choice` nomeado) e devolve uma instância validada de
    `response_schema` (uso: geração do delta estruturado).

    `client` é injetável — no uso real, um `openai.OpenAI` apontado para o
    OpenRouter (construído por default a partir de `OPENROUTER_API_KEY`); em
    teste, um dublê duck-typed que não faz chamada de rede.

    `service_tier` e `reasoning` ajustam custo e latência (padrão: flex e
    low); ver `request_options`.

    Levanta `NarraeLLMError` em falha de transporte ou resposta sem o
    conteúdo esperado.
    """
    model = resolve_model(model)
    options = request_options(service_tier, reasoning)
    if client is None:
        client = OpenAI(
            api_key=os.environ[API_KEY_ENV], base_url=BASE_URL, timeout=TIMEOUT_SECONDS
        )

    kwargs: dict = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if response_schema is not None:
        description = f"Emite uma instância estruturada de {response_schema.__name__}."
        kwargs["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": _STRUCTURED_OUTPUT_TOOL_NAME,
                    "description": description,
                    "parameters": tool_schema(response_schema),
                },
            }
        ]
        kwargs["tool_choice"] = {
            "type": "function",
            "function": {"name": _STRUCTURED_OUTPUT_TOOL_NAME},
        }
        kwargs["extra_body"] = dict(STRUCTURED_EXTRA_BODY)
    if options:
        kwargs["extra_body"] = {**kwargs.get("extra_body", {}), **options}

    try:
        response = client.chat.completions.create(**kwargs)
    except (APIError, httpx.HTTPError) as exc:
        raise NarraeLLMError(f"Falha de transporte ao chamar {model}: {exc}") from exc

    choices = response.choices or []
    if not choices:
        raise NarraeLLMError(f"Resposta de {model} sem choices utilizáveis.")
    choice = choices[0]
    message = choice.message

    if response_schema is None:
        text = message.content
        if text is None or not text.strip():
            raise NarraeLLMError(
                f"Resposta de {model} sem texto (esperado em modo prosa); "
                f"finish_reason={choice.finish_reason!r}."
            )
        return text

    if not message.tool_calls:
        raise NarraeLLMError(
            f"Resposta de {model} não contém o tool_call esperado "
            f"('{_STRUCTURED_OUTPUT_TOOL_NAME}'); finish_reason={choice.finish_reason!r}."
        )
    args = json.loads(message.tool_calls[0].function.arguments)
    return response_schema.model_validate(args)