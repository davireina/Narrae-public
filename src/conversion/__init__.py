"""Conversão `Delta` -> `ops`: a ponte entre o delta estruturado do LLM e a
aplicação das ops pelo validador, numa cópia do grafo seguida de `INVARIANTS`.

Função pura: não consulta o grafo. UUID inexistente ou de nó do tipo errado é
acusado pela guarda do `add_*` na aplicação (`ConstructionError`), não aqui.

Ordem emitida, forçada pelas guardas do grafo:
    1. `AddEvent(ref=EVENT_LABEL)`, com os `facts_referenced` que são UUID;
    2. `AddCausalEdge` por `causal_link`, chegando ao evento do delta;
    3. `AddFact(ref=spec.id)` por fato introduzido;
    4. `AddFactReference` para `facts_referenced` que são rótulo local (reação
       imediata: o fato só nasce depois do evento);
    5. `AddFactDisclosure` por fato divulgado;
    6. `propagate_knowledge(delta)`: `AddAgent` + `AddKnowledgeEdge`;
    7. `AddRelationalEdge` por mudança relacional; `reason_event` e `basis_facts`
       como rótulo viram `Ref(EVENT_LABEL)` e `Ref(spec.id)`.

Mapa de rótulos devolvido por `commit`: `EVENT_LABEL` -> evento, `spec.id` ->
cada fato introduzido, `agent:<id>` -> cada AgentNode tocado pela propagação.

Todo campo do `Delta` é consumido, salvo `location_id` (sem consumidor).
Não emite `AddEntity`: sincronizar registry -> grafo é de quem chama.
`bootstrap_to_ops` é o par para o estado de partida e o único produtor de
`AddEntity`; também é pura.
"""

from __future__ import annotations

from uuid import UUID

from src.propagation import agent_ref, propagate_knowledge
from src.registry import EntityRecord, EntityRegistry
from src.schemas import (
    BOOTSTRAP_EVENT_LABEL,
    BOOTSTRAP_TIME_INDEX,
    EVENT_LABEL,
    Bootstrap,
    Delta,
    LocalRef,
)
from src.validator import (
    AddAgent,
    AddCausalEdge,
    AddEntity,
    AddEvent,
    AddFact,
    AddFactDisclosure,
    AddFactReference,
    AddKnowledgeEdge,
    AddRelationalEdge,
    GraphOp,
    NodeRef,
    Ref,
)


def _as_node_ref(value: LocalRef) -> NodeRef:
    """Rótulo local vira `Ref`; UUID passa direto. O schema já garantiu que
    o rótulo aponta para nó criado neste delta."""
    return Ref(value) if isinstance(value, str) else value


def _split_referenced(delta: Delta) -> tuple[list[UUID], list[str]]:
    """
    Separa `facts_referenced` pelo momento em que o fato existe em relação ao
    evento: UUID é fato anterior (cabe no `AddEvent`); rótulo local é fato
    introduzido por este mesmo delta, que só nasce depois do evento e precisa de
    `AddFactReference`. Ordem preservada em cada parte.
    """
    existing = [ref for ref in delta.facts_referenced if isinstance(ref, UUID)]
    local = [ref for ref in delta.facts_referenced if isinstance(ref, str)]
    return existing, local


def delta_to_ops(delta: Delta) -> list[GraphOp]:
    """Lista de ops do `delta`, na ordem que as guardas do grafo exigem."""
    existing_refs, local_refs = _split_referenced(delta)
    event = Ref(EVENT_LABEL)

    ops: list[GraphOp] = [
        AddEvent(
            actor_id=delta.actor_id,
            time_index=delta.time_index,
            target_ids=delta.target_ids,
            facts_referenced=existing_refs,
            action=delta.action,
            ref=EVENT_LABEL,
        )
    ]
    ops.extend(
        AddCausalEdge(
            source=link.from_event,
            target=event,
            edge_type=link.edge_type,
            reason=link.reason,
        )
        for link in delta.causal_links
    )
    ops.extend(
        AddFact(
            content_entities=spec.about_ids,
            introduced_by=event,
            content=spec.content,
            ref=spec.id,
        )
        for spec in delta.facts_introduced
    )
    ops.extend(AddFactReference(event=event, fact=Ref(label)) for label in local_refs)
    ops.extend(AddFactDisclosure(event=event, fact=fact) for fact in delta.facts_disclosed)
    ops.extend(propagate_knowledge(delta))
    ops.extend(
        AddRelationalEdge(
            source=change.source_id,
            target=change.target_id,
            relation_type=change.relation_type,
            axis=change.axis,
            reason_event=_as_node_ref(change.reason_event),
            time_index=change.time_index,
            basis_facts=tuple(_as_node_ref(fact) for fact in change.basis_facts),
        )
        for change in delta.relational_changes
    )
    return ops


BOOTSTRAP_ACTION = "estado inicial"
"""
`action` do evento de gênese. Não chega à prosa: o id da gênese não é exposto ao
gerador de delta, então nenhum `causal_link` parte dela.
"""


def bootstrap_to_ops(bootstrap: Bootstrap, registry: EntityRegistry) -> list[GraphOp]:
    """
    Ops do estado de partida, na ordem que as guardas do grafo exigem:

        1. `AddEntity` por entidade, com o `entity_type` do REGISTRY (fonte de
           verdade do tipo; `register` já recusou divergência);
        2. `AddEvent(ref=BOOTSTRAP_EVENT_LABEL)`, o evento de gênese, com o
           primeiro CHARACTER como ator (`Bootstrap.genesis_actor`);
        3. `AddFact(ref=fact.id)` por fato inicial, sem `introduced_by`: a
           aresta `EVENT_INTRODUCES_FACT` não tem consumidor para o estado de
           partida;
        4. `AddAgent` para quem conhece algum fato, no rótulo `agent:<id>` da
           propagação; NON_CHARACTER aqui é barrado pelo gate CHARACTER;
        5. `AddKnowledgeEdge` por (fato, conhecedor), em `BOOTSTRAP_TIME_INDEX`;
        6. `AddRelationalEdge` por relação inicial, com `reason_event` na
           gênese (mudança-com-causa vale também para o estado de partida).

    Toda entidade do bootstrap precisa estar no `registry`; ausente é bug de
    quem chama (`run_bootstrap` registra o elenco antes) e levanta
    `ValueError`.
    """

    def record(name: str) -> EntityRecord:
        found = registry.get_by_name(name)
        if found is None:
            raise ValueError(f"entidade '{name}' não está no registry")
        return found

    def uid(name: str) -> UUID:
        return record(name).id

    genesis = Ref(BOOTSTRAP_EVENT_LABEL)
    ops: list[GraphOp] = [
        AddEntity(entity_id=rec.id, entity_type=rec.entity_type)
        for rec in (record(entity.name) for entity in bootstrap.entities)
    ]

    ops.append(
        AddEvent(
            actor_id=uid(bootstrap.genesis_actor),
            time_index=BOOTSTRAP_TIME_INDEX,
            action=BOOTSTRAP_ACTION,
            ref=BOOTSTRAP_EVENT_LABEL,
        )
    )
    ops.extend(
        AddFact(
            content_entities=[uid(name) for name in fact.about],
            content=fact.content,
            ref=fact.id,
        )
        for fact in bootstrap.facts
    )

    knowers = dict.fromkeys(uid(name) for fact in bootstrap.facts for name in fact.known_by)
    ops.extend(AddAgent(entity_id=entity, ref=agent_ref(entity)) for entity in knowers)
    ops.extend(
        AddKnowledgeEdge(
            agent=Ref(agent_ref(uid(name))),
            fact=Ref(fact.id),
            time_index=BOOTSTRAP_TIME_INDEX,
        )
        for fact in bootstrap.facts
        for name in fact.known_by
    )

    ops.extend(
        AddRelationalEdge(
            source=uid(relation.source),
            target=uid(relation.target),
            relation_type=relation.relation_type,
            axis=relation.axis,
            reason_event=genesis,
            time_index=BOOTSTRAP_TIME_INDEX,
        )
        for relation in bootstrap.relations
    )
    return ops
