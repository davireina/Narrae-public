"""Validador dry-run mínimo: aplica um delta candidato, decomposto em lista
ordenada de operações, a uma cópia de `NarraeGraph`, roda `INVARIANTS` e aceita
ou rejeita. O descarte é o `accepted=False` retornado, sem mutar o grafo
recebido; reiniciar a geração é de quem chama.

Delta como lista de operações: cada dataclass abaixo é wrapper 1:1 da
assinatura do `add_*` correspondente, e a mesma lista é reusada em `commit()`,
que aplica as `ops` no grafo real depois do aceite.

A ordem de aplicação é forçada pelas guardas dos `add_*` (entidade -> evento ->
fato -> referência a fato do mesmo delta -> aresta relacional -> aresta de
conhecimento); quem monta a lista responde por ela. O validador aplica em
sequência e traduz o primeiro `ValueError` de integridade referencial em
rejeição, sem rodar `INVARIANTS` sobre grafo parcial.

`Ref`: os `add_*` geram o UUID do nó internamente, e uma op muitas vezes
precisa referenciar o nó que uma anterior da mesma lista ainda vai criar. Cada
op que cria nó aceita um `ref` opcional, e as seguintes usam `Ref(mesmo label)`
em vez do UUID.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import UUID

from src.graph import CausalEdgeType, NarraeGraph, RelationAxis
from src.invariants import INVARIANTS, InvariantCheck, Violation
from src.registry import EntityType


@dataclass(frozen=True)
class Ref:
    """
    Aponta para o nó que uma op anterior da mesma lista vai criar (os `add_*` geram
    o UUID internamente).
    """

    label: str


NodeRef = UUID | Ref


# -- Operações sobre o grafo, uma por add_* existente ------------------
# Wrapper 1:1 da assinatura correspondente — nenhum shape novo. Campos que
# sempre apontam para uma entidade (id já fixado pelo EntityRegistry, nunca
# gerado pelo grafo) ficam UUID puro; campos que podem apontar para um nó
# gerado dentro do mesmo delta aceitam NodeRef.


@dataclass(frozen=True)
class AddEntity:
    entity_id: UUID
    entity_type: EntityType | None = None


@dataclass(frozen=True)
class AddEvent:
    actor_id: UUID
    time_index: int
    target_ids: list[UUID] = field(default_factory=list)
    facts_referenced: list[UUID] = field(default_factory=list)
    action: str | None = None
    ref: str | None = None


@dataclass(frozen=True)
class AddFact:
    content_entities: list[UUID]
    introduced_by: NodeRef | None = None
    content: str | None = None
    ref: str | None = None


@dataclass(frozen=True)
class AddFactReference:
    """
    Evento usa fato como base da ação. Os dois lados aceitam `Ref`: é o que alcança
    um fato introduzido no mesmo delta, que só nasce depois do evento (reação
    imediata). `AddEvent.facts_referenced` continua para fatos que já existiam.
    """

    event: NodeRef
    fact: NodeRef


@dataclass(frozen=True)
class AddFactDisclosure:
    """
    Evento revela fato existente às testemunhas. O fato é quase sempre `UUID` (já
    existia); `event` aceita `Ref` para o evento do próprio delta.
    """

    event: NodeRef
    fact: NodeRef


@dataclass(frozen=True)
class AddAgent:
    entity_id: UUID
    ref: str | None = None


@dataclass(frozen=True)
class AddCausalEdge:
    source: NodeRef
    target: NodeRef
    edge_type: CausalEdgeType
    reason: str | None = None


@dataclass(frozen=True)
class AddRelationalEdge:
    source: UUID
    target: UUID
    relation_type: str
    axis: RelationAxis
    reason_event: NodeRef
    time_index: int
    basis_facts: tuple[NodeRef, ...] = ()


@dataclass(frozen=True)
class AddKnowledgeEdge:
    agent: NodeRef
    fact: NodeRef
    time_index: int


GraphOp = (
    AddEntity |
    AddEvent |
    AddFact |
    AddAgent |
    AddCausalEdge |
    AddRelationalEdge |
    AddKnowledgeEdge |
    AddFactReference |
    AddFactDisclosure
)


@dataclass(frozen=True)
class ConstructionError:
    """
    `ValueError` de guarda de construção (integridade referencial), distinto de
    `Violation` (regra de domínio narrativo): as duas categorias geram mensagens
    diferentes no retry.
    """

    op: GraphOp
    reason: str


@dataclass(frozen=True)
class DryRunResult:
    accepted: bool
    violations: list[Violation]
    construction_error: ConstructionError | None = None


def _resolve(value: NodeRef, refs: dict[str, UUID]) -> UUID:
    if isinstance(value, Ref):
        if value.label not in refs:
            raise ValueError(f"unresolved ref: {value.label!r}")
        return refs[value.label]
    return value


def _apply_add_entity(g: NarraeGraph, op: AddEntity, refs: dict[str, UUID]) -> UUID | None:
    return g.add_entity_node(op.entity_id, entity_type=op.entity_type)


def _apply_add_event(g: NarraeGraph, op: AddEvent, refs: dict[str, UUID]) -> UUID | None:
    return g.add_event_node(
        actor_id=op.actor_id,
        time_index=op.time_index,
        target_ids=op.target_ids,
        facts_referenced=op.facts_referenced,
        action=op.action,
    )


def _apply_add_fact(g: NarraeGraph, op: AddFact, refs: dict[str, UUID]) -> UUID | None:
    introduced_by = (
        _resolve(op.introduced_by, refs) if op.introduced_by is not None else None
    )
    return g.add_fact_node(
        content_entities=op.content_entities,
        introduced_by=introduced_by,
        content=op.content,
    )


def _apply_add_agent(g: NarraeGraph, op: AddAgent, refs: dict[str, UUID]) -> UUID | None:
    return g.add_agent_node(op.entity_id)


def _apply_add_causal_edge(
    g: NarraeGraph, op: AddCausalEdge, refs: dict[str, UUID]
) -> UUID | None:
    g.add_causal_edge(
        source=_resolve(op.source, refs),
        target=_resolve(op.target, refs),
        edge_type=op.edge_type,
        reason=op.reason,
    )
    return None


def _apply_add_relational_edge(
    g: NarraeGraph, op: AddRelationalEdge, refs: dict[str, UUID]
) -> UUID | None:
    g.add_relational_edge(
        source=op.source,
        target=op.target,
        relation_type=op.relation_type,
        axis=op.axis,
        reason_event=_resolve(op.reason_event, refs),
        time_index=op.time_index,
        basis_facts=[_resolve(fact, refs) for fact in op.basis_facts],
    )
    return None


def _apply_add_knowledge_edge(
    g: NarraeGraph, op: AddKnowledgeEdge, refs: dict[str, UUID]
) -> UUID | None:
    g.add_knowledge_edge(
        agent=_resolve(op.agent, refs),
        fact=_resolve(op.fact, refs),
        time_index=op.time_index,
    )
    return None


def _apply_add_fact_reference(
    g: NarraeGraph, op: AddFactReference, refs: dict[str, UUID]
) -> UUID | None:
    g.add_fact_reference(event=_resolve(op.event, refs), fact=_resolve(op.fact, refs))
    return None


def _apply_add_fact_disclosure(
    g: NarraeGraph, op: AddFactDisclosure, refs: dict[str, UUID]
) -> UUID | None:
    g.add_fact_disclosure(event=_resolve(op.event, refs), fact=_resolve(op.fact, refs))
    return None


_DISPATCH: dict[type, Callable[[NarraeGraph, GraphOp, dict[str, UUID]], UUID | None]] = {
    AddEntity: _apply_add_entity,
    AddEvent: _apply_add_event,
    AddFact: _apply_add_fact,
    AddAgent: _apply_add_agent,
    AddCausalEdge: _apply_add_causal_edge,
    AddRelationalEdge: _apply_add_relational_edge,
    AddKnowledgeEdge: _apply_add_knowledge_edge,
    AddFactReference: _apply_add_fact_reference,
    AddFactDisclosure: _apply_add_fact_disclosure,
}


def _apply_ops(
    graph: NarraeGraph, ops: list[GraphOp]
) -> tuple[dict[str, UUID], ConstructionError | None]:
    """
    Aplica `ops`, em ordem, direto sobre `graph` (muta-o). Resolve `Ref` por label
    conforme cada op cria seu nó. `dry_run_validate` chama isso sobre uma cópia
    descartável; `commit`, sobre o grafo real, só depois que
    `dry_run_validate(graph, ops).accepted` é `True`.
    """
    refs: dict[str, UUID] = {}
    for op in ops:
        handler = _DISPATCH[type(op)]
        try:
            node_id = handler(graph, op, refs)
        except ValueError as exc:
            return refs, ConstructionError(op=op, reason=str(exc))
        label = getattr(op, "ref", None)
        if label is not None:
            refs[label] = node_id
    return refs, None


def dry_run_validate(
    graph: NarraeGraph,
    ops: list[GraphOp],
    invariants: Sequence[InvariantCheck] = INVARIANTS,
) -> DryRunResult:
    """
    Aplica `ops`, em ordem, sobre uma cópia de `graph`; roda `invariants` só se
    todas as ops forem aplicadas sem erro de integridade referencial. Nunca muta
    `graph`. Não decide retry nem fallback.

    Coleta todas as violações (não para na primeira), de acordo com a solidez
    declarada dos invariantes: a lista completa é insumo do retry informado e das
    mensagens escaladas, não só um sim/não.

    `invariants` é o conjunto da condição experimental (`invariants_for`,
    `src/invariants`); o padrão é `INVARIANTS` inteiro (C3).
    """
    working = deepcopy(graph)
    refs, error = _apply_ops(working, ops)
    if error is not None:
        return DryRunResult(accepted=False, violations=[], construction_error=error)

    violations = [v for check in invariants for v in check(working)]
    return DryRunResult(accepted=not violations, violations=violations)


def commit(graph: NarraeGraph, ops: list[GraphOp]) -> dict[str, UUID]:
    """
    Aplica `ops`, em ordem, direto sobre `graph` (muta-o). Só deve ser chamada
    depois que `dry_run_validate(graph, ops).accepted` é `True`; não revalida
    integridade referencial nem roda `INVARIANTS` de novo.

    Devolve o mapa `label -> UUID` das ops que tinham `ref`, para quem chamou
    recuperar o id de um nó gerado (ex.: o evento novo) sem percorrer o grafo.

    Levanta `ValueError` se uma op falhar aqui: não deveria acontecer para um delta
    que já passou em `dry_run_validate` sobre o mesmo `graph`, mas a checagem fica
    explícita em vez de assumida em silêncio.
    """
    refs, error = _apply_ops(graph, ops)
    if error is not None:
        raise ValueError(f"commit chamado com ops inválidas: {error.reason}")
    return refs