"""
EntityRegistry: identidade canônica de entidades através das três camadas.

Cada entidade (personagem ou não) tem um único UUID canônico, mas o papel
estrutural que ocupa varia por camada:

    causal      participante do evento (CHARACTER e NON_CHARACTER iguais)
    relacional  nó direto do grafo (CHARACTER e NON_CHARACTER iguais)
    epistêmica  NON_CHARACTER só como conteúdo referenciado dentro de um Fato;
                o papel de crente é exclusivo de CHARACTER

O registry não conhece nenhum desses grafos (sem NetworkX); interpretar o papel
é responsabilidade de cada construtor de camada. Garante uma única coisa: toda
referência à mesma entidade, em qualquer camada, resolve para o mesmo UUID. É o
que sustenta a verificação do acoplamento relacional↔epistêmico: sem identidade
estável, o acoplamento seria coincidência de nome.

Get-or-create por nome exato (idempotente). Resolução de alias e desambiguação
de homônimos entre personagens distintos ficam fora de escopo (limitação
declarada).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel


class EntityType(StrEnum):
    """
    Gate estrutural: CHARACTER é o único tipo que ocupa o papel de crente no grafo
    bipartido epistêmico. NON_CHARACTER participa de causal e relacional, mas na
    camada epistêmica só entra como conteúdo referenciado dentro de um Fato.
    """

    CHARACTER = "character"
    NON_CHARACTER = "non_character"


class EntityRecord(BaseModel):
    """Identidade canônica de uma entidade, estável através das três camadas."""

    id: UUID
    name: str
    entity_type: EntityType


class EntityRegistry:
    """
    Tabela de identidade canônica: `name -> UUID` estável e get-or-create. Não
    conhece NetworkX nem as camadas.

    Invariante protegido: toda referência à mesma entidade, em qualquer camada,
    resolve para o mesmo `EntityRecord.id`. Nunca duas entidades reais colapsam num
    id; nunca uma entidade real vira dois ids.
    """

    def __init__(self) -> None:
        self._by_name: dict[str, EntityRecord] = {}
        self._by_id: dict[UUID, EntityRecord] = {}

    def register(self, name: str, entity_type: EntityType) -> EntityRecord:
        """
        Get-or-create por nome exato (idempotente).

        Se `name` já foi registrado, devolve o EntityRecord existente, desde que
        `entity_type` seja consistente. Divergência de tipo ("Espada" como
        NON_CHARACTER e depois como CHARACTER) levanta ValueError: é sinal de colisão
        de nome entre duas entidades distintas (limitação conhecida) e precisa estourar
        no ponto de chamada, não se propagar.
        """
        existing = self.get_by_name(name)
        if existing is not None:
            if existing.entity_type != entity_type:
                raise ValueError(
                    f"Entity {name!r} already registered as "
                    f"{existing.entity_type.value!r}, got {entity_type.value!r}"
                )
            return existing

        record = EntityRecord(id=uuid4(), name=name, entity_type=entity_type)
        self._by_name[name] = record
        self._by_id[record.id] = record
        return record

    @classmethod
    def from_records(cls, records: Iterable[EntityRecord]) -> EntityRegistry:
        """
        Reconstrói um registry adotando ids existentes, na ordem dada.

        Usado na releitura de uma narrativa gravada (`src/runlog`): o grafo relido cita
        as entidades pelos ids originais. Não é caminho de criação: dentro do loop,
        `register` (chamado só por `run_bootstrap`) continua sendo o único ponto em que
        uma entidade nasce com id novo.

        Id ou nome repetido levanta `ValueError`: o primeiro colapsaria duas entidades
        num id, o segundo quebraria o get-or-create por nome.
        """
        registry = cls()
        for record in records:
            if record.id in registry._by_id:
                raise ValueError(f"entity id {record.id} repeated")
            if record.name in registry._by_name:
                raise ValueError(f"entity name {record.name!r} repeated")
            registry._by_name[record.name] = record
            registry._by_id[record.id] = record
        return registry

    def get_by_id(self, entity_id: UUID) -> EntityRecord | None:
        """Resolve um EntityRecord pelo UUID canônico. None se não existir."""
        return self._by_id.get(entity_id)

    def get_by_name(self, name: str) -> EntityRecord | None:
        """Resolve um EntityRecord pelo nome exato. None se não existir."""
        return self._by_name.get(name)

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[EntityRecord]:
        """
        Registros na ordem de registro, que é a ordem de declaração no `Bootstrap` e
        define o ator da gênese. Usado por `compose_world_state`, que precisa do elenco
        inteiro com id, nome e tipo.
        """
        return iter(list(self._by_id.values()))