"""Gravação das rodadas do experimento: registro da narrativa e log das chamadas.

Registro da narrativa: um arquivo JSON por narrativa, com o grafo final, o que é
preciso para lê-lo sem o processo que o gerou e a prosa (o que a anotação humana
e o LLM-juiz leem).

- `entities`: o registry em ORDEM DE REGISTRO; o 1º CHARACTER é o ator da gênese.
- `genesis_event`: o `e0` do bootstrap, que nada no grafo distingue de outro.
- `graph`: `NarraeGraph.to_node_link()`.
- `events`: cada evento não-gênese em ORDEM DE GERAÇÃO, com a prosa (o grafo só
  guarda a ordem da história, `time_index`).
- `narrative_id`, `condition`, `model`, `premise`, `genre`, `detail`:
  identificam a rodada e as variáveis de estratificação.

Invariante protegido: ids do registry = `EntityNode`s do grafo, com o mesmo
`entity_type`; os eventos registrados são exatamente os do grafo menos a
gênese, sem repetição. Conferido ao CONSTRUIR o `NarrativeRecord`.

Log JSONL (`JsonlCallLog`): um arquivo por narrativa, uma linha por chamada ao
LLM e uma por veredito do validador; é a fonte das taxas de falha de entrega e
do custo. Invariante: NENHUMA CHAMADA FORA DO LOG. Toda chamada que passa pelo
`RecordingClient` com `on_call=log.on_call` vira linha, inclusive falhas de
transporte; erro ao gravar interrompe a rodada. Ficam com quem monta o cliente:
`max_retries=0` e TODA chamada do loop passando por ele.

`log_version` 2: o escopo traz `attempt` (tentativa SEMÂNTICA do evento, 1-3) e
as linhas `format_error`, `reference_error` e `fallback`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, NamedTuple
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.graph import GraphFormatError, NarraeGraph, NodeKind
from src.llm.cost_report import classify_call
from src.llm.recording import CallObservation
from src.registry import EntityRecord, EntityRegistry
from src.validator import DryRunResult

NARRATIVE_FORMAT = "narrae-narrative"
NARRATIVE_FORMAT_VERSION = 1

Condition = Literal["C1", "C2", "C3"]


class NarrativeFormatError(ValueError):
    """Registro de narrativa que não fecha com o próprio grafo, ou arquivo de
    outro formato/versão. Subclasse de `ValueError`, como `GraphFormatError`
    (que também pode sair daqui, se o grafo gravado estiver corrompido)."""


class NarrativeEvent(BaseModel):
    """Um evento comitado, na ordem em que foi gerado, e sua prosa."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: UUID
    prose: str


class NarrativeRecord(BaseModel):
    """
    Conteúdo de um arquivo de narrativa. `graph` é o node-link CRU (só tipos
    JSON); `load()` devolve os objetos vivos.

    Construir já confere o invariante do módulo: o validador decodifica o
    grafo e o confronta com `entities`, `genesis_event` e `events`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["narrae-narrative"] = NARRATIVE_FORMAT
    version: Literal[1] = NARRATIVE_FORMAT_VERSION
    narrative_id: str = Field(min_length=1)
    condition: Condition
    model: str = Field(min_length=1)
    premise: str
    genre: str
    detail: str
    entities: tuple[EntityRecord, ...]
    genesis_event: UUID
    events: tuple[NarrativeEvent, ...]
    graph: dict[str, Any]

    @model_validator(mode="after")
    def _closes_with_graph(self) -> NarrativeRecord:
        _check_consistency(
            NarraeGraph.from_node_link(self.graph),
            self.entities,
            self.genesis_event,
            self.events,
        )
        return self

    def load(self) -> LoadedNarrative:
        """Grafo e registry vivos, com os ids originais."""
        return LoadedNarrative(
            record=self,
            graph=NarraeGraph.from_node_link(self.graph),
            registry=EntityRegistry.from_records(self.entities),
        )


class LoadedNarrative(NamedTuple):
    record: NarrativeRecord
    graph: NarraeGraph
    registry: EntityRegistry


def _check_consistency(
    graph: NarraeGraph,
    entities: Iterable[EntityRecord],
    genesis_event: UUID,
    events: Iterable[NarrativeEvent],
) -> None:
    raw = graph.graph
    entities = list(entities)
    try:
        EntityRegistry.from_records(entities)  # id ou nome repetido
    except ValueError as exc:
        raise NarrativeFormatError(str(exc)) from exc

    graph_entities = {
        node: data.get("entity_type")
        for node, data in raw.nodes(data=True)
        if data.get("kind") == NodeKind.ENTITY
    }
    registry_entities = {record.id: record.entity_type for record in entities}
    if set(graph_entities) != set(registry_entities):
        only_registry = set(registry_entities) - set(graph_entities)
        only_graph = set(graph_entities) - set(registry_entities)
        raise NarrativeFormatError(
            f"registry e grafo divergem: só no registry {sorted(map(str, only_registry))}, "
            f"só no grafo {sorted(map(str, only_graph))}"
        )
    for entity_id, entity_type in registry_entities.items():
        if graph_entities[entity_id] != entity_type:
            raise NarrativeFormatError(
                f"entidade {entity_id}: {entity_type!r} no registry, "
                f"{graph_entities[entity_id]!r} no grafo"
            )

    graph_events = set(graph.events())
    if genesis_event not in graph_events:
        raise NarrativeFormatError(f"gênese {genesis_event} não é evento do grafo")

    recorded = [event.event_id for event in events]
    if len(set(recorded)) != len(recorded):
        raise NarrativeFormatError("evento repetido na sequência de geração")
    expected = graph_events - {genesis_event}
    if set(recorded) != expected:
        missing = expected - set(recorded)
        extra = set(recorded) - expected
        raise NarrativeFormatError(
            f"eventos não fecham com o grafo: faltam {sorted(map(str, missing))}, "
            f"sobram {sorted(map(str, extra))}"
        )


def build_record(
    *,
    narrative_id: str,
    condition: Condition,
    model: str,
    premise: str,
    genre: str,
    detail: str,
    graph: NarraeGraph,
    registry: EntityRegistry,
    genesis_event: UUID,
    events: Iterable[NarrativeEvent],
) -> NarrativeRecord:
    """Monta o registro a partir dos objetos vivos do loop. Levanta
    `NarrativeFormatError` se não fecharem entre si."""
    return _validate(
        {
            "narrative_id": narrative_id,
            "condition": condition,
            "model": model,
            "premise": premise,
            "genre": genre,
            "detail": detail,
            "entities": tuple(registry),
            "genesis_event": genesis_event,
            "events": tuple(events),
            "graph": graph.to_node_link(),
        }
    )


def write_narrative(path: Path, record: NarrativeRecord) -> None:
    """
    Grava o registro em `path` (UTF-8, JSON). Escreve num temporário ao lado
    e troca por `os.replace`: uma rodada interrompida no meio da escrita não
    deixa arquivo truncado no corpus — ou o anterior, ou o novo inteiro.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_narrative(path: Path) -> LoadedNarrative:
    """
    Lê um arquivo gravado por `write_narrative` e devolve registro, grafo e
    registry vivos. Formato, versão ou consistência errados:
    `NarrativeFormatError` (ou `GraphFormatError`, se o grafo em si não
    decodificar).
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NarrativeFormatError(f"{path}: JSON inválido: {exc}") from exc
    if not isinstance(data, dict):
        raise NarrativeFormatError(f"{path}: esperado objeto JSON")
    version = data.get("version")
    if (
        data.get("format") != NARRATIVE_FORMAT
        or version != NARRATIVE_FORMAT_VERSION
        or isinstance(version, bool)
    ):
        raise NarrativeFormatError(
            f"{path}: formato {data.get('format')!r} v{version!r}, "
            f"esperado {NARRATIVE_FORMAT!r} v{NARRATIVE_FORMAT_VERSION}"
        )
    return _validate(data).load()


def _validate(data: dict[str, Any]) -> NarrativeRecord:
    """Constrói o registro devolvendo os erros do projeto: o Pydantic
    embrulha em `ValidationError` o que o validador levanta."""
    try:
        return NarrativeRecord.model_validate(data)
    except ValidationError as exc:
        for error in exc.errors():
            cause = error.get("ctx", {}).get("error")
            if isinstance(cause, (NarrativeFormatError, GraphFormatError)):
                raise cause from exc
        raise NarrativeFormatError(str(exc)) from exc


# -- Log JSONL das chamadas -------------------------------------------------------

CALL_LOG_VERSION = 2

Phase = Literal["bootstrap", "delta", "prose", "baseline", "judge"]
_PHASES = ("bootstrap", "delta", "prose", "baseline", "judge")
"""
`baseline`: as chamadas de C1, que não tem bootstrap nem delta. `event_seq` é
opcional nela: `None` no modo oneshot (CU: uma chamada para a narrativa
inteira), o número do evento no incremental. `judge`: a anotação do LLM-juiz,
uma chamada por narrativa, sem `event_seq`.
"""


class CallLogError(RuntimeError):
    """
    Uso do log que deixaria uma linha sem contexto: chamada fora de `scope`, escopo
    inválido, veredito de delta fora da fase `delta`, log fechado. Erro de
    programação no loop, não do provider.
    """


def _response_payload(response: Any) -> dict[str, Any] | None:
    """
    O que o modelo devolveu na 1ª choice, inteiro: texto, raciocínio (à parte do
    texto: `reasoning_content` ou `reasoning`, conforme o provedor) e os argumentos
    CRUS de cada tool call, antes do `json.loads`, para que JSON quebrado também
    fique registrado.
    """
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    message = choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []
    return {
        "content": getattr(message, "content", None),
        "reasoning_content": getattr(message, "reasoning_content", None),
        "reasoning": getattr(message, "reasoning", None),
        "tool_arguments": [call.function.arguments for call in tool_calls],
    }


def _outcome_payload(result: DryRunResult) -> dict[str, Any]:
    """Veredito do validador como linha: `accepted`, violações (`invariant`,
    `layer`, `reason`) ou `construction_error`."""
    construction = result.construction_error
    return {
        "accepted": result.accepted,
        "violations": [
            {"invariant": v.invariant.value, "layer": v.layer.value, "reason": v.reason}
            for v in result.violations
        ],
        "construction_error": None
        if construction is None
        else {"op": type(construction.op).__name__, "reason": construction.reason},
    }


class JsonlCallLog:
    """Sink do `RecordingClient` (`on_call=log.on_call`) para UMA narrativa.

    O loop declara o contexto com `scope(phase=..., event_seq=...)` em volta das
    chamadas; cada linha leva o escopo vigente. Arquivo em modo de acréscimo e
    `flush` por linha: rodada interrompida perde no máximo a linha em curso.

    Linhas (`log_version` 2; todas levam `phase`, `event_seq`, `attempt`):
        - `call`: escopo, horário (UTC), `model`, os campos do `CallRecord`,
          `failure` (`classify_call`, única fonte da classificação), o request
          inteiro (mensagens E `tools`, para a linha ser autocontida), a resposta e,
          se houve, a mensagem da exceção.
        - `delta_outcome`: veredito do validador sobre o delta do evento
          (`accepted`, violações com `invariant`, `layer`, `reason`, ou
          `construction_error`); é o que dispara o retry.
        - `bootstrap_outcome`: o mesmo veredito, sobre o estado de partida.
        - `format_error`: os argumentos da tool call não viraram o schema pedido
          (`JSONDecodeError`/`ValidationError`).
        - `reference_error`: o delta cita, em `location_id` ou `witnesses`, entidade
          fora do elenco, que o validador não vê.
        - `fallback`: o evento foi substituído pelo delta mínimo-seguro depois de
          esgotar as tentativas; traz `attempts` e o tipo da última falha (`cause`).
    """

    def __init__(
        self, path: Path, *, now: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self.path = Path(path)
        self._now = now
        self._file: IO[str] | None = self.path.open("a", encoding="utf-8")
        self._scope: dict[str, Any] | None = None

    # -- contexto --

    @contextmanager
    def scope(
        self, *, phase: Phase, event_seq: int | None = None, attempt: int = 1
    ) -> Iterator[None]:
        """
        Contexto das chamadas que acontecerem dentro do bloco.

        `event_seq` é a posição do evento na ORDEM DE GERAÇÃO (1, 2, …), a mesma de
        `NarrativeRecord.events`; obrigatório em `delta`/`prose`, proibido em
        `bootstrap`. `attempt` é a tentativa semântica, a partir de 1. Não aninha: um
        escopo dentro de outro é erro (a linha ficaria ambígua).
        """
        if phase not in _PHASES:
            raise CallLogError(f"fase desconhecida: {phase!r}")
        if phase in ("bootstrap", "judge"):
            if event_seq is not None:
                raise CallLogError(f"{phase} não tem event_seq")
        elif phase == "baseline" and event_seq is None:
            pass
        elif not (isinstance(event_seq, int) and not isinstance(event_seq, bool)) or (
            event_seq < 1
        ):
            raise CallLogError(f"{phase}: event_seq precisa ser int >= 1, veio {event_seq!r}")
        if not (isinstance(attempt, int) and not isinstance(attempt, bool)) or attempt < 1:
            raise CallLogError(f"attempt precisa ser int >= 1, veio {attempt!r}")
        if self._scope is not None:
            raise CallLogError(f"escopo aninhado dentro de {self._scope}")
        self._scope = {"phase": phase, "event_seq": event_seq, "attempt": attempt}
        try:
            yield
        finally:
            self._scope = None

    # -- linhas --

    def on_call(self, observation: CallObservation) -> None:
        """Gancho do `RecordingClient`. Fora de `scope` é `CallLogError`: a
        chamada não teria fase nem evento, e bootstrap × delta não se
        distinguem pelos sinais crus."""
        error = observation.error
        self._write(
            {
                "type": "call",
                "model": observation.request.get("model"),
                **asdict(observation.record),
                "failure": classify_call(observation.record),
                "request": dict(observation.request),
                "response": _response_payload(observation.response),
                "error": None if error is None else f"{type(error).__name__}: {error}",
            }
        )

    def delta_outcome(self, result: DryRunResult) -> None:
        """
        Veredito do `dry_run_validate` sobre o delta do evento corrente; no loop, o
        `DryRunResult` de cada tentativa, aceito ou não.
        """
        self._require_phase("delta_outcome", ("delta",))
        self._write({"type": "delta_outcome", **_outcome_payload(result)})

    def bootstrap_outcome(self, result: DryRunResult) -> None:
        """Veredito do `dry_run_validate` sobre o estado de partida."""
        self._require_phase("bootstrap_outcome", ("bootstrap",))
        self._write({"type": "bootstrap_outcome", **_outcome_payload(result)})

    def format_error(self, error: BaseException) -> None:
        """
        Saída que não virou o formato pedido: o schema (bootstrap, delta ou juiz), em C1
        oneshot o número de parágrafos, no juiz um parágrafo fora da narrativa.
        """
        self._require_phase("format_error", ("bootstrap", "delta", "baseline", "judge"))
        self._write(
            {
                "type": "format_error",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )

    def reference_error(self, fields: Iterable[str]) -> None:
        """Delta com entidade fora do elenco em campo que o validador não lê."""
        self._require_phase("reference_error", ("delta",))
        self._write({"type": "reference_error", "fields": sorted(set(fields))})

    def fallback(self, *, attempts: int, cause: str) -> None:
        """Evento corrente substituído pelo delta mínimo-seguro."""
        self._require_phase("fallback", ("delta",))
        self._write({"type": "fallback", "attempts": attempts, "cause": cause})

    def _require_phase(self, kind: str, phases: tuple[str, ...]) -> None:
        if self._scope is not None and self._scope["phase"] not in phases:
            raise CallLogError(f"{kind} na fase {self._scope['phase']!r}")

    def _write(self, payload: dict[str, Any]) -> None:
        if self._file is None:
            raise CallLogError(f"{self.path}: log fechado")
        if self._scope is None:
            raise CallLogError(f"linha {payload['type']!r} fora de scope()")
        line = {
            "log_version": CALL_LOG_VERSION,
            "ts": self._now().isoformat(),
            **self._scope,
            **payload,
        }
        self._file.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._file.flush()

    # -- ciclo de vida --

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> JsonlCallLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# -- Registro de C1 ------------------------------------------------------------
#
# C1 não tem grafo, registry nem gênese: o `NarrativeRecord` exige os três e
# confere que fecham entre si, e afrouxá-lo enfraqueceria o invariante para
# C2/C3. Registro próprio, com o MESMO cabeçalho (o que a cegagem e o pareamento
# por premissa usam) e a prosa como lista de parágrafos, um por evento —
# a unidade que a anotação compara com C2/C3.

BASELINE_FORMAT = "narrae-baseline"
BASELINE_FORMAT_VERSION = 1

BaselineMode = Literal["oneshot", "incremental"]


class BaselineRecord(BaseModel):
    """Conteúdo de um arquivo de narrativa de C1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["narrae-baseline"] = BASELINE_FORMAT
    version: Literal[1] = BASELINE_FORMAT_VERSION
    narrative_id: str = Field(min_length=1)
    condition: Literal["C1"] = "C1"
    mode: BaselineMode
    model: str = Field(min_length=1)
    premise: str
    genre: str
    detail: str
    paragraphs: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _paragraphs_not_blank(self) -> BaselineRecord:
        for i, paragraph in enumerate(self.paragraphs, start=1):
            if not paragraph.strip():
                raise ValueError(f"parágrafo {i} vazio")
        return self


def write_baseline(path: Path, record: BaselineRecord) -> None:
    """Par de `write_narrative`: temporário ao lado + `os.replace`."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_baseline(path: Path) -> BaselineRecord:
    """Lê um arquivo de `write_baseline`. Formato, versão ou conteúdo errados:
    `NarrativeFormatError`."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NarrativeFormatError(f"{path}: JSON inválido: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != BASELINE_FORMAT:
        raise NarrativeFormatError(f"{path}: não é um registro {BASELINE_FORMAT}")
    try:
        return BaselineRecord.model_validate(data)
    except ValidationError as exc:
        raise NarrativeFormatError(f"{path}: {exc}") from exc
