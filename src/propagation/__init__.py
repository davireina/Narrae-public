"""Propagação de conhecimento por testemunho: dado um `Delta`, quais arestas de
conhecimento ele implica. É a única fonte de `AddKnowledgeEdge` vindas de um
delta; a leitura está em `edge_grants_knowledge` (`src/graph`).

Função pura: não consulta o grafo e não deduplica (aresta repetida
agente -> fato é inofensiva, pois `knowledge_at` e o invariante valem pela mais
cedo). `witnesses` não vira nó nem aresta: é só entrada desta função.

Destinatários:
    - `facts_introduced`: `witnesses` + ator (o ator sabe o que introduziu).
    - `facts_disclosed`: só `witnesses`. O ator é a fonte da revelação; dar
      aresta a ele faria "quem revela precisa saber" ler o grafo
      pós-propagação e sempre passar, mascarando a violação.

Todas as arestas levam `time_index = delta.time_index`. Precondição: quem chama
já emitiu `AddEvent(ref=EVENT_LABEL)` e um `AddFact(ref=spec.id)` por fato
introduzido; aqui saem só `AddAgent` e `AddKnowledgeEdge`. Testemunha
NON_CHARACTER gera `AddAgent` e é barrada pelo gate CHARACTER como `Violation`.
"""

from __future__ import annotations

from uuid import UUID

from src.schemas import AGENT_LABEL_PREFIX, Delta
from src.validator import AddAgent, AddKnowledgeEdge, GraphOp, Ref


def agent_ref(entity_id: UUID) -> str:
    """
    Rótulo local do AgentNode de uma entidade, no formato `agent:<id>` usado pelo
    bootstrap. O prefixo é reservado no schema.
    """
    return f"{AGENT_LABEL_PREFIX}{entity_id}"


def _introduced_recipients(delta: Delta) -> list[UUID]:
    """
    Quem passa a conhecer os fatos introduzidos: ator primeiro, depois `witnesses`
    na ordem do delta. O ator listado também em `witnesses` aparece uma vez só
    (`dict.fromkeys` preserva a primeira ocorrência).
    """
    return list(dict.fromkeys([delta.actor_id, *delta.witnesses]))


def _disclosed_recipients(delta: Delta) -> list[UUID]:
    """
    Quem passa a conhecer os fatos divulgados: `witnesses`, sem o ator. O ator
    listado em `witnesses` é filtrado em silêncio, não rejeitado: saída inofensiva
    não gasta tentativa de retry, pelo mesmo critério de
    `Delta._normalize_duplicates`. Ele não ganha aresta por revelar, e o invariante
    "quem revela precisa saber" continua capaz de acusá-lo.
    """
    return [entity for entity in delta.witnesses if entity != delta.actor_id]


def propagate_knowledge(delta: Delta) -> list[GraphOp]:
    """Ops epistêmicas (`AddAgent` + `AddKnowledgeEdge`) que `delta` implica."""
    introduced = _introduced_recipients(delta) if delta.facts_introduced else []
    disclosed = _disclosed_recipients(delta) if delta.facts_disclosed else []

    ops: list[GraphOp] = [
        AddAgent(entity_id=entity, ref=agent_ref(entity))
        for entity in dict.fromkeys([*introduced, *disclosed])
    ]
    ops.extend(
        AddKnowledgeEdge(
            agent=Ref(agent_ref(entity)),
            fact=Ref(spec.id),
            time_index=delta.time_index,
        )
        for spec in delta.facts_introduced
        for entity in introduced
    )
    ops.extend(
        AddKnowledgeEdge(
            agent=Ref(agent_ref(entity)),
            fact=fact,
            time_index=delta.time_index,
        )
        for fact in delta.facts_disclosed
        for entity in disclosed
    )
    return ops
