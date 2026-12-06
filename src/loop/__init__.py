"""Loop delta-first. Por evento, o laço da narrativa (`run_narrative`) chama o LLM
para o delta, valida e comita (`validate_and_commit`, com retry informado e
fallback: ver `_attempt_delta`) e só então gera a prosa (`generate_prosa`),
condicionada ao delta já comitado.

O delta é o `Delta` de `src/schemas`, convertido em ops por `delta_to_ops`
(`src/conversion`), com a propagação de conhecimento. A aresta causal ao evento
anterior é um `CausalLink`. Ensinar o LLM a preencher o `Delta` (ids, rótulos
locais, `witnesses`, `facts_*`) é do prompt versionado.

Inicialização: `run_bootstrap` monta o estado de partida pelo mesmo caminho dos
deltas (`bootstrap_to_ops` -> `dry_run_validate` -> `commit`) e é o único ponto
em que entidades nascem, no registry e no grafo, juntas. Prompts:
`BOOTSTRAP_PROMPT`, `DELTA_PROMPT` (montado por `compose_delta_prompt` sobre o
grafo corrente) e `PROSE_PROMPT`.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple
from uuid import UUID

from openai import OpenAI
from pydantic import ValidationError

from src.context import EnrichedContext, compose_world_state, enrich_context
from src.conversion import bootstrap_to_ops, delta_to_ops
from src.fallback import fallback_delta
from src.feedback import dangling_references, reference_feedback, retry_feedback
from src.graph import LayerType, NarraeGraph
from src.invariants import INVARIANTS, InvariantCheck, invariants_for
from src.llm import (
    API_KEY_ENV,
    BASE_URL,
    TIMEOUT_SECONDS,
    NarraeLLMError,
    call_llm,
    resolve_model,
)
from src.llm.prompts.bootstrap import BOOTSTRAP_PROMPT
from src.llm.prompts.c2 import BOOTSTRAP_PROMPT_C2, DELTA_PROMPT_C2, PROSE_PROMPT_C2
from src.llm.prompts.delta import DELTA_PROMPT
from src.llm.prompts.prosa import PROSE_PROMPT, render_previous
from src.llm.recording import RecordingClient
from src.registry import EntityRegistry
from src.runlog import Condition, JsonlCallLog, NarrativeEvent, NarrativeRecord, build_record
from src.schemas import (
    BOOTSTRAP_EVENT_LABEL,
    EVENT_LABEL,
    Bootstrap,
    BootstrapC2,
    Delta,
    DeltaC2,
)
from src.validator import DryRunResult, commit, dry_run_validate


class DeltaRejected(Exception):
    """
    Levantada por `commit_delta` quando `dry_run_validate` rejeita o delta, por
    violação de invariante ou por `ConstructionError`. Carrega o `DryRunResult`
    inteiro, não só uma mensagem: quem trata o erro (a política de retry) precisa da
    lista completa de violações, não de um sim/não.
    """

    def __init__(self, result: DryRunResult) -> None:
        self.result = result
        detail = result.construction_error or result.violations
        super().__init__(f"delta rejeitado: {detail}")


CONTINUITY_WINDOW = 3
"""
Janela de continuidade: quantas prosas anteriores a prosa de um
evento vê. Única fonte do N; quem corta é `generate_prosa`, então o chamador
passa o histórico inteiro, em ordem de GERAÇÃO (a que o leitor lê; flashback
incluso). É continuidade de cena, não fonte de estado: o estado continua vindo
só do `EnrichedContext`.
"""


def compose_delta_prompt(
    graph: NarraeGraph,
    registry: EntityRegistry,
    genesis_event: UUID,
    premise: str,
    *,
    template: str = DELTA_PROMPT,
    facts: bool = True,
) -> str:
    """
    Prompt do gerador de delta para o grafo corrente: `DELTA_PROMPT` com a premissa
    e o bloco de `compose_world_state(...).to_delta_prompt()`. Um lugar só para essa
    montagem, usado pelo laço e pelos scripts.

    `genesis_event` vem de `refs["e0"]` do bootstrap. Instrução extra (cenário
    forçado, feedback de violação) é concatenada pelo chamador ao resultado, nunca
    formatada no template. Erros de composição do estado (`ContextError`)
    propagam.

    `template`/`facts`: o prompt e a seção de fatos da condição (`CONDITIONS`); o
    padrão é o de C3.
    """
    state = compose_world_state(graph, registry, genesis_event)
    return template.format(premise=premise, state=state.to_delta_prompt(facts=facts))


def commit_delta(graph: NarraeGraph, delta: Delta) -> UUID:
    """
    Converte `delta` em ops (`delta_to_ops`), valida com `dry_run_validate` e, se
    aceito, comita no grafo real com `commit` (`src/validator`). Devolve o UUID do
    evento criado.

    Rejeitado -> levanta `DeltaRejected(result)`. Sem retry, sem fallback: a
    política de reagir a isso é de `_attempt_delta`.
    """
    ops = delta_to_ops(delta)
    result = dry_run_validate(graph, ops)
    if not result.accepted:
        raise DeltaRejected(result)

    refs = commit(graph, ops)
    return refs[EVENT_LABEL]


def generate_prosa(
    context: EnrichedContext,
    previous: Sequence[str] = (),
    *,
    client=None,
    template: str = PROSE_PROMPT,
) -> str:
    """
    Gera a prosa do evento já comitado, condicionada ao `EnrichedContext` (nunca ao
    delta cru) e às últimas prosas.

    Recebe só o contexto, de propósito: nenhum caminho de código entrega o `Delta`
    à prosa, então UUIDs e nomes de campo de schema não têm por onde chegar ao LLM.
    É o invariante do `EnrichedContext` (livre de ids por construção) imposto
    também na fronteira com o modelo. Instrução: `PROSE_PROMPT`.

    `previous` é o histórico de prosas em ordem de geração; só as últimas
    `CONTINUITY_WINDOW` chegam ao modelo, verbatim (nenhuma limpeza). Fica FORA do
    `EnrichedContext` (que é função do grafo e do delta): texto do LLM não é
    estado, e a regra 6 do prompt diz que o contexto vale.

    `template`: o prompt de prosa da condição; o padrão é o de C3.
    """
    window = list(previous)[-CONTINUITY_WINDOW:]
    prompt = template.format(
        previous=render_previous(window), context=context.to_prose_prompt()
    )
    return call_llm(prompt, client=client)


# -- Inicialização ----------------------------------------------------------


class BootstrapRejected(Exception):
    """
    O estado de partida violou um invariante ou uma guarda de construção. Carrega o
    `DryRunResult`, como `DeltaRejected`. Separada dela porque o tratamento difere:
    não há evento a descartar nem grafo anterior a preservar. Sem estado de partida
    válido, a narrativa não começa (os invariantes são globais, e uma violação de
    partida rejeitaria todo delta seguinte).
    """

    def __init__(self, result: DryRunResult) -> None:
        self.result = result
        detail = result.construction_error or result.violations
        super().__init__(f"bootstrap rejeitado: {detail}")


class BootstrapState(NamedTuple):
    """
    Mundo narrativo pronto para o primeiro evento.

    Invariante: o conjunto de ids do `registry` é exatamente o conjunto de
    `EntityNode` do `graph`. Vale por construção (`run_bootstrap` é o único chamador
    de `register` no sistema e a conversão dos deltas não cria entidade) e não
    entra em `INVARIANTS`, que por desenho não conhecem o registry.
    """

    graph: NarraeGraph
    registry: EntityRegistry
    refs: dict[str, UUID]
    """rótulo -> UUID real: `e0`, cada fato inicial, `agent:<id>`."""


def run_bootstrap(
    bootstrap: Bootstrap, invariants: Sequence[InvariantCheck] = INVARIANTS
) -> BootstrapState:
    """
    Fase de inicialização: registra o elenco (identidade canônica antes das
    camadas) e inicializa as camadas com o estado de partida, validado uma vez antes
    do primeiro evento.

    O registry nasce AQUI e só sai se o bootstrap for aceito. Rejeitado ->
    `BootstrapRejected`, e registry e grafo são descartados juntos: não há caminho
    em que um exista sem o outro, o que impede a dessincronização que só apareceria
    como `ContextError` depois do commit.
    """
    registry = EntityRegistry()
    for entity in bootstrap.entities:
        registry.register(entity.name, entity.entity_type)

    graph = NarraeGraph()
    ops = bootstrap_to_ops(bootstrap, registry)
    result = dry_run_validate(graph, ops, invariants)
    if not result.accepted:
        raise BootstrapRejected(result)

    refs = commit(graph, ops)
    return BootstrapState(graph=graph, registry=registry, refs=refs)


# -- Condições experimentais ----------------------------------------------


@dataclass(frozen=True)
class ConditionSetup:
    """
    O que uma condição do laço muda. C2 e C3 diferem só nisto: as camadas
    presentes, e daí os invariantes (`invariants_for`), o schema e o prompt de cada
    geração e a seção de fatos do estado. Retry, fallback, entrega, janela e
    gravação são o mesmo código nas duas.

    `to_bootstrap`/`to_delta` projetam a saída do schema da condição no
    `Bootstrap`/`Delta` de C3 (identidade em C3; listas epistêmicas vazias em C2), e
    daí o caminho é um só.
    """

    layers: frozenset[LayerType]
    bootstrap_schema: type
    bootstrap_prompt: str
    to_bootstrap: Callable[[object], Bootstrap]
    delta_schema: type
    delta_prompt: str
    to_delta: Callable[[object], Delta]
    state_facts: bool
    prose_prompt: str

    @property
    def invariants(self) -> tuple[InvariantCheck, ...]:
        return invariants_for(self.layers)


def _same(value):
    return value


CONDITIONS: dict[str, ConditionSetup] = {
    "C2": ConditionSetup(
        layers=frozenset({LayerType.CAUSAL, LayerType.RELATIONAL}),
        bootstrap_schema=BootstrapC2,
        bootstrap_prompt=BOOTSTRAP_PROMPT_C2,
        to_bootstrap=BootstrapC2.to_bootstrap,
        delta_schema=DeltaC2,
        delta_prompt=DELTA_PROMPT_C2,
        to_delta=DeltaC2.to_delta,
        state_facts=False,
        prose_prompt=PROSE_PROMPT_C2,
    ),
    "C3": ConditionSetup(
        layers=frozenset(LayerType),
        bootstrap_schema=Bootstrap,
        bootstrap_prompt=BOOTSTRAP_PROMPT,
        to_bootstrap=_same,
        delta_schema=Delta,
        delta_prompt=DELTA_PROMPT,
        to_delta=_same,
        state_facts=True,
        prose_prompt=PROSE_PROMPT,
    ),
}
"""
Condições com laço. C1 não está aqui: não tem grafo, validador nem laço de
eventos (`run_baseline`, `src/baseline`).
"""


# -- Narrativa inteira ----------------------------------------------------

_FORMAT_ERRORS = (json.JSONDecodeError, ValidationError)
"""
Defeito de formato da saída estruturada (`call_llm` deixa propagar): gasta uma
tentativa semântica. A falha de entrega é `NarraeLLMError`.
"""

DELTA_ATTEMPTS = 3
"""
Tentativas semânticas por evento (até três, no total): delta recusado pelo
validador, defeito de formato ou entidade fora do elenco gastam uma. Esgotadas,
o evento vira o fallback (`src/fallback`).
"""

DELIVERY_ATTEMPTS = 3
"""
Chamadas por tentativa quando o provider falha (`NarraeLLMError`: 429, sem
`tool_call`, prosa vazia). Orçamento próprio, fora das tentativas semânticas:
falha de provider não diz nada sobre os invariantes, e a taxa de fallback
precisa dizer. Esgotadas, a narrativa aborta (nunca fallback).
"""

DELIVERY_BACKOFF_S = (5.0, 20.0)
"""
Espera antes da 2ª e da 3ª chamada de entrega (`max_retries=0` no cliente: o
backoff é nosso e fica no log como chamadas a mais).
"""


def _deliver(call: Callable[[], object], sleep: Callable[[float], None]):
    """Repete `call` enquanto o provider falhar (`NarraeLLMError`), até
    `DELIVERY_ATTEMPTS`, com `DELIVERY_BACKOFF_S` entre as chamadas. Mesma
    chamada, mesmo prompt; esgotado, propaga a última falha. Formato e tudo
    o mais propagam na hora: não são entrega."""
    for i in range(DELIVERY_ATTEMPTS):
        try:
            return call()
        except NarraeLLMError:
            if i == DELIVERY_ATTEMPTS - 1:
                raise
            sleep(DELIVERY_BACKOFF_S[i])
    raise AssertionError("inalcançável")


class NarrativeAborted(Exception):
    """
    A narrativa parou numa falha que o retry não absorve. Não há registro parcial:
    `NarrativeRecord` exige prosa para todo evento do grafo, e o log JSONL já guarda
    tudo o que aconteceu.

    `seq` é a posição na ordem de geração (0 = bootstrap). `committed` diz se o
    evento `seq` já está no grafo.

    Só sobe por entrega esgotada (bootstrap, delta ou prosa) ou bootstrap que
    esgota as tentativas. Falha semântica do delta nunca aborta (vira fallback);
    defeito do sistema (`FeedbackError`, `FallbackError`, `ContextError`,
    `CallLogError`) sobe cru, sem virar `NarrativeAborted`.
    """

    def __init__(self, seq: int, stage: str, committed: bool, cause: BaseException) -> None:
        self.seq = seq
        self.stage = stage
        self.committed = committed
        self.cause = cause
        super().__init__(
            f"narrativa interrompida no evento {seq} ({stage}, "
            f"{'comitado' if committed else 'não comitado'}): "
            f"{type(cause).__name__}: {cause}"
        )


def recording_client(log: JsonlCallLog) -> RecordingClient:
    """
    Cliente das rodadas: OpenRouter com `max_retries=0` (os retries internos do SDK
    seriam invisíveis ao log), embrulhado no `RecordingClient` que entrega cada
    chamada a `log.on_call`. Invariante: nenhuma chamada fora do log.
    """
    inner = OpenAI(
        api_key=os.environ[API_KEY_ENV],
        base_url=BASE_URL,
        timeout=TIMEOUT_SECONDS,
        max_retries=0,
    )
    return RecordingClient(inner, on_call=log.on_call)


def validate_and_commit(
    graph: NarraeGraph,
    delta: Delta,
    log: JsonlCallLog,
    invariants: Sequence[InvariantCheck] = INVARIANTS,
) -> UUID:
    """
    `commit_delta` com o veredito no log: grava `delta_outcome` (aceito ou
    rejeitado) e só então comita ou levanta `DeltaRejected`. Chamar dentro do
    `scope(phase="delta", ...)` do evento.
    """
    ops = delta_to_ops(delta)
    result = dry_run_validate(graph, ops, invariants)
    log.delta_outcome(result)
    if not result.accepted:
        raise DeltaRejected(result)
    return commit(graph, ops)[EVENT_LABEL]


BOOTSTRAP_ATTEMPTS = 3
"""
Tentativas do estado de partida (formato ou recusa do validador), sem
mensagem: `retry_feedback` fala de um evento sobre um mundo, e aqui não há
mundo. Esgotadas, a narrativa aborta: não há fallback sem estado de partida.
"""


def _start(
    premise: str,
    log: JsonlCallLog,
    client,
    sleep: Callable[[float], None],
    setup: ConditionSetup = CONDITIONS["C3"],
) -> BootstrapState:
    """
    Fase de inicialização com retry: até `BOOTSTRAP_ATTEMPTS`, cada uma no escopo
    `bootstrap` com o seu `attempt`; formato → `format_error`, recusa →
    `bootstrap_outcome` negativo; aceito → `bootstrap_outcome` positivo. Entrega
    esgotada ou tentativas esgotadas → `NarrativeAborted(0, "bootstrap", False,
    <última falha>)`.
    """
    prompt = setup.bootstrap_prompt.format(premise=premise)
    failure: BaseException | None = None
    for attempt in range(1, BOOTSTRAP_ATTEMPTS + 1):
        with log.scope(phase="bootstrap", attempt=attempt):
            try:
                raw = _deliver(
                    lambda: call_llm(prompt, response_schema=setup.bootstrap_schema, client=client),
                    sleep,
                )
            except _FORMAT_ERRORS as exc:
                log.format_error(exc)
                failure = exc
                continue
            except NarraeLLMError as exc:
                raise NarrativeAborted(0, "bootstrap", False, exc) from exc
            try:
                world = run_bootstrap(setup.to_bootstrap(raw), setup.invariants)
            except BootstrapRejected as exc:
                log.bootstrap_outcome(exc.result)
                failure = exc
                continue
            log.bootstrap_outcome(DryRunResult(accepted=True, violations=[]))
            return world
    assert failure is not None
    raise NarrativeAborted(0, "bootstrap", False, failure) from failure


def _attempt_delta(
    world: BootstrapState,
    premise: str,
    seq: int,
    log: JsonlCallLog,
    client,
    sleep: Callable[[float], None],
    setup: ConditionSetup = CONDITIONS["C3"],
) -> tuple[UUID, Delta]:
    """
    Geração, validação e commit do delta, com o retry semântico: até
    `DELTA_ATTEMPTS` tentativas e, esgotadas, o fallback. Devolve (evento
    comitado, delta comitado).

    Cada tentativa, no escopo `delta` com o seu `attempt`:
        - formato (`_FORMAT_ERRORS`) → linha `format_error`, a próxima vai SEM
          mensagem (não há mundo a corrigir; falar de formato nomearia o
          mecanismo);
        - entidade fora do elenco em `location_id`/`witnesses` → `reference_error`
          e `reference_feedback` (fechado ANTES do commit, então a prosa nunca
          estoura por ele);
        - recusa do validador → `delta_outcome` e `retry_feedback` com o grafo
          ANTERIOR ao evento (o dry-run não o muta) e o número da tentativa
          recusada.
    A mensagem vale só para a tentativa seguinte e é CONCATENADA ao
    `compose_delta_prompt`. Aceito → comita e devolve.

    Esgotadas: escopo `attempt = DELTA_ATTEMPTS + 1`, linha `fallback` (com a
    categoria da ÚLTIMA falha) e o delta mínimo-seguro pelo mesmo
    `validate_and_commit`; rejeitado, é defeito nosso e sobe.

    Não absorve: entrega esgotada → `NarrativeAborted(seq, "delta", False)`;
    `ContextError` de `compose_delta_prompt` e `FeedbackError` sobem crus (defeito
    do sistema não gasta tentativa do modelo).
    """
    graph, registry = world.graph, world.registry
    genesis = world.refs[BOOTSTRAP_EVENT_LABEL]
    feedback, cause = "", None
    for attempt in range(1, DELTA_ATTEMPTS + 1):
        with log.scope(phase="delta", event_seq=seq, attempt=attempt):
            prompt = compose_delta_prompt(
                graph,
                registry,
                genesis,
                premise,
                template=setup.delta_prompt,
                facts=setup.state_facts,
            )
            prompt += feedback
            try:
                raw = _deliver(
                    lambda p=prompt: call_llm(
                        p, response_schema=setup.delta_schema, client=client
                    ),
                    sleep,
                )
            except _FORMAT_ERRORS as exc:
                log.format_error(exc)
                feedback, cause = "", "format"
                continue
            except NarraeLLMError as exc:
                raise NarrativeAborted(seq, "delta", False, exc) from exc
            delta = setup.to_delta(raw)

            dangling = dangling_references(delta, registry)
            if dangling:
                log.reference_error(dangling)
                feedback = "\n\n" + reference_feedback(delta, graph, registry, attempt)
                cause = "reference"
                continue

            ops = delta_to_ops(delta)
            result = dry_run_validate(graph, ops, setup.invariants)
            log.delta_outcome(result)
            if result.accepted:
                return commit(graph, ops)[EVENT_LABEL], delta
            feedback = "\n\n" + retry_feedback(
                result, delta, graph, registry, genesis, attempt
            )
            cause = "rejected"

    with log.scope(phase="delta", event_seq=seq, attempt=DELTA_ATTEMPTS + 1):
        log.fallback(attempts=DELTA_ATTEMPTS, cause=cause)
        delta = fallback_delta(graph, registry)
        return validate_and_commit(graph, delta, log, setup.invariants), delta


def _run_one_event(
    world: BootstrapState,
    premise: str,
    seq: int,
    history: Sequence[str],
    log: JsonlCallLog,
    client,
    sleep: Callable[[float], None] = time.sleep,
    setup: ConditionSetup = CONDITIONS["C3"],
) -> NarrativeEvent:
    """
    Um evento do laço: delta (com retry e fallback, `_attempt_delta`) -> contexto
    -> prosa. Devolve o `NarrativeEvent` (id + prosa); quem acrescenta a prosa ao
    histórico é `run_narrative`.

    A fronteira entre os escopos `delta` e `prose` é a fronteira do commit: depois
    dele o delta NUNCA se repete (evento duplicado). A prosa só tem retry de
    entrega (a única falha da prosa é o provider, já que texto livre não tem
    formato); esgotado → `NarrativeAborted(seq, "prose", True)`, sem registro
    parcial, então `NarrativeEvent.prose` continua obrigatório e a janela só tem
    texto gravado. `ContextError` do `enrich_context` é defeito do sistema (as
    referências soltas são barradas antes do commit) e sobe cru, como
    `CallLogError`.
    """
    event_id, delta = _attempt_delta(world, premise, seq, log, client, sleep, setup)
    # daqui em diante o evento ESTÁ no grafo
    with log.scope(phase="prose", event_seq=seq):
        context = enrich_context(world.graph, event_id, delta, world.registry)
        try:
            prose = _deliver(
                lambda: generate_prosa(
                    context, history, client=client, template=setup.prose_prompt
                ),
                sleep,
            )
        except NarraeLLMError as exc:
            raise NarrativeAborted(seq, "prose", True, exc) from exc
    return NarrativeEvent(event_id=event_id, prose=prose)


def run_narrative(
    premise: str,
    *,
    n_events: int,
    narrative_id: str,
    genre: str,
    detail: str,
    log: JsonlCallLog,
    client,
    condition: Condition = "C3",
    sleep: Callable[[float], None] = time.sleep,
) -> NarrativeRecord:
    """
    Fase de inicialização + `n_events` eventos. Devolve o `NarrativeRecord`;
    gravá-lo (`write_narrative`) é do chamador.

    Invariantes de instrumento: toda chamada passa por `client`
    (`recording_client(log)`) dentro de um `scope`; evento nunca duplicado; a ordem
    de geração, `NarrativeRecord.events` e o histórico da janela são a mesma lista.
    Retry e fallback do delta em `_attempt_delta`; `sleep` é o backoff de entrega,
    injetável no teste.

    `condition`: C2 ou C3, pela tabela `CONDITIONS`: mesmo laço, com o schema, o
    prompt, o estado e os invariantes da condição. C1 não tem laço (`ValueError`
    apontando para `run_baseline`).
    """
    if condition not in CONDITIONS:
        raise ValueError(
            f"condição {condition} não tem laço de eventos: C1 é `run_baseline`"
        )
    setup = CONDITIONS[condition]
    if n_events < 1:
        raise ValueError(f"n_events precisa ser >= 1, veio {n_events}")

    world = _start(premise, log, client, sleep, setup)
    events: list[NarrativeEvent] = []
    for seq in range(1, n_events + 1):
        event = _run_one_event(
            world, premise, seq, [e.prose for e in events], log, client, sleep, setup
        )
        events.append(event)

    return build_record(
        narrative_id=narrative_id,
        condition=condition,
        model=resolve_model(None),
        premise=premise,
        genre=genre,
        detail=detail,
        graph=world.graph,
        registry=world.registry,
        genesis_event=world.refs[BOOTSTRAP_EVENT_LABEL],
        events=events,
    )
