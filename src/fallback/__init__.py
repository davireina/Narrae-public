"""Delta mínimo-seguro determinístico.

Acionado quando as 3 tentativas semânticas de um evento se esgotam (rejeição do
validador, defeito de formato ou entidade fora do elenco). Substitui o evento
por um que não afirma nada além de "o tempo passou":

    - `actor_id`: ator do evento mais recente em tempo da história, gênese
      inclusa (empate: o último inserido), a única leitura pura do grafo;
    - `action`: "<nome> espera, sem agir."; `time_index`: o mais recente + 1;
    - nenhum alvo, local, testemunha, fato, mudança relacional ou `causal_link`
      (até `precedes` afirmaria uma ligação que ninguém estabeleceu).

Invariante protegido: válido por construção sobre qualquer grafo que os
invariantes aceitam, porque não cria aresta causal nem relacional, referência,
revelação ou fato. Mesmo assim passa pelo `dry_run_validate`, e a rejeição do
fallback é defeito do sistema, não falha do modelo: sobe.

Não é o delta recusado sem os campos ofensores: a `action` recusada continuaria
afirmando o que a base ilegítima sustentava.

A taxa de fallback é métrica diagnóstica (alta indica invariantes
sobre-restritivos ou mensagens que não orientam). Só falha semântica do modelo
leva a ele; falha de entrega esgotada e defeito do sistema abortam a narrativa.
"""

from __future__ import annotations

from uuid import UUID

from src.graph import NarraeGraph
from src.registry import EntityRegistry
from src.schemas import Delta

FALLBACK_ACTION = "{name} espera, sem agir."


class FallbackError(ValueError):
    """
    O grafo não permite montar o fallback: sem eventos, evento sem `time_index` ou
    sem ator, ator fora do registry. Só alcançável com um grafo que não veio de
    `run_bootstrap` + deltas (defeito do sistema).
    """


def _latest_event(graph: NarraeGraph) -> tuple[UUID, int]:
    latest: tuple[UUID, int] | None = None
    for event in graph.events():  # ordem de inserção: empate fica com o último
        at = graph.time_index_of(event)
        if at is None:
            raise FallbackError(f"evento {event} sem time_index")
        if latest is None or at >= latest[1]:
            latest = (event, at)
    if latest is None:
        raise FallbackError("grafo sem eventos (falta o bootstrap)")
    return latest


def fallback_delta(graph: NarraeGraph, registry: EntityRegistry) -> Delta:
    """Delta mínimo-seguro para o próximo evento de `graph` (ver módulo)."""
    event, at = _latest_event(graph)
    actor = graph.actor_of(event)
    if actor is None:
        raise FallbackError(f"evento {event} sem ator")
    record = registry.get_by_id(actor)
    if record is None:
        raise FallbackError(f"ator {actor} fora do registry")
    return Delta(
        actor_id=actor,
        action=FALLBACK_ACTION.format(name=record.name),
        time_index=at + 1,
    )
