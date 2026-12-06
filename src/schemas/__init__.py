"""Contratos de dados (Pydantic) do delta de evento.

O schema protege a forma do delta, nunca o estado: nenhum validador aqui
consulta o grafo. O que depende de histórico (fato acessível ao ator, ordem
temporal, eixo ocupado) fica em `src/invariants`, rodado pelo dry-run depois da
conversão delta -> ops.

Identificadores (mesma convenção do `Ref(label)` de `src/validator`):
    - campos que sempre apontam para entidade (`actor_id`, `target_ids`,
      `location_id`, `witnesses`, `about_ids`, `source_id`/`target_id`) são
      `UUID` puro, vindo do EntityRegistry;
    - campos que podem apontar para nó gerado no próprio delta (`reason_event`,
      `facts_referenced`, `basis_facts`) aceitam `UUID | str`; o `str` é um
      rótulo local (`EVENT_LABEL` ou o `FactSpec.id` de um fato introduzido
      aqui) e vira `Ref(label)` na conversão para ops.

`Bootstrap`, ao fim do módulo, é o schema do estado de partida. Não é um
`Delta`: cria entidades (o `Delta` não cria, e isso fecha o elenco), declara
conhecimento direto (`known_by`) e cita entidades por nome, porque ainda não
têm UUID.

`relation_type` é `str` livre dentro de cada eixo: o vocabulário depende do
gênero e a interpretação fica com o LLM. O `axis` é enum fechado. Nenhum
invariante lê o significado de `relation_type`; é limitação declarada.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.graph import RELATION_ENDED, CausalEdgeType, RelationAxis
from src.registry import EntityType

EVENT_LABEL = "event"
"""
Rótulo local do evento que o próprio delta cria (o mesmo que `commit_delta` usa
como `ref` do `AddEvent`).
"""

AGENT_LABEL_PREFIX = "agent:"
"""
Prefixo dos rótulos locais de AgentNode (`agent:<id>`), usados pela propagação e
pelo bootstrap. Reservado: `FactSpec.id` não pode começar com ele, porque fatos
e agentes dividem o mesmo mapa de `Ref` na conversão delta -> ops.
"""


def _uuid_if_parseable(value: object) -> object:
    """
    Normaliza antes da união: string que parseia como UUID vira `UUID`.

    Sem isto o Pydantic resolve `UUID | str` de forma diferente conforme a entrada:
    de JSON (saída do LLM, fixtures) a string vira `UUID`; de dict Python continua
    `str` e cairia na checagem de rótulo local. Consequência: rótulos locais não
    podem ter forma de UUID.
    """
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            return value
    return value


def _empty_as_none(value: object) -> object:
    """
    String vazia ou só com espaços vira `None`. Um modelo pode devolver
    `location_id: ""` em vez de `null`, o que geraria `ValidationError` antes do
    commit e gastaria uma tentativa de retry com saída inofensiva. Mesmo critério de
    `_normalize_duplicates`: só normaliza o que não muda o significado. Lixo
    (`"cozinha"`) continua `ValidationError`: local que não é id é erro real e
    precisa custar retry.
    """
    if isinstance(value, str) and not value.strip():
        return None
    return value


OptionalEntityId = Annotated[UUID | None, BeforeValidator(_empty_as_none)]
"""`UUID | None` tolerante a string vazia; hoje só `Delta.location_id`."""


LocalRef = Annotated[UUID | str, BeforeValidator(_uuid_if_parseable)]
"""Nó já existente (`UUID`) ou nó gerado neste delta (rótulo local)."""


def _dedupe(values: list) -> list:
    """Remove repetições preservando a ordem da primeira ocorrência."""
    return list(dict.fromkeys(values))


class FactSpec(BaseModel):
    """
    Fato novo introduzido pelo evento (`facts_introduced`).

    `id` é o rótulo local; o UUID real só existe depois do commit. `content` vai
    para o FactNode como atributo. `about_ids` viram FACT_ABOUT_ENTITY: entidades
    de que o fato trata, CHARACTER ou NON_CHARACTER.
    """

    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    about_ids: list[UUID] = Field(default_factory=list)

    @field_validator("about_ids")
    @classmethod
    def _normalize_about(cls, values: list[UUID]) -> list[UUID]:
        """Mesma normalização das listas do `Delta`."""
        return _dedupe(values)


class CausalLink(BaseModel):
    """
    Aresta causal de um evento anterior até o evento deste delta. O destino é
    sempre o evento do delta, por isso não aparece.

    `from_event` é só `UUID`: o delta cria um único evento, então um rótulo local
    aqui só poderia ser o próprio evento (laço de tamanho 1).
    """

    from_event: UUID
    edge_type: CausalEdgeType = CausalEdgeType.CAUSES
    reason: str | None = None


class RelationalChange(BaseModel):
    """
    Mudança relacional dirigida `source_id -> target_id`.

    `time_index` é o da transição, não herdado do evento nem do `reason_event`: na
    revelação retroativa ele fica no passado, abaixo do `time_index` do evento que
    a revela. `reason_event` é o evento que justifica a mudança (mudança-com-causa);
    tipicamente `EVENT_LABEL`, pode ser evento anterior.

    `basis_facts` são os fatos em que a origem fundamenta a mudança, o par
    relacional de `facts_referenced`. Lidos pelo invariante de acoplamento
    relacional↔epistêmico: cada um precisa estar acessível à origem no `time_index`
    da transição. Lista vazia é legítima (palpite, ou canal que o grafo não
    modela) e não é verificada: o invariante só checa a dependência declarada,
    nunca a infere. Aceita `UUID` (fato existente) ou o `FactSpec.id` de um fato
    introduzido neste delta (reação imediata). O alvo não é verificado: vínculo não
    correspondido e desconfiança secreta são legítimos.
    """

    source_id: UUID
    target_id: UUID
    relation_type: str = Field(min_length=1)
    axis: RelationAxis
    time_index: int
    reason_event: LocalRef = EVENT_LABEL
    basis_facts: list[LocalRef] = Field(default_factory=list)

    @field_validator("basis_facts")
    @classmethod
    def _normalize_basis(cls, values: list) -> list:
        """Mesma normalização das listas do `Delta`."""
        return _dedupe(values)


class Delta(BaseModel):
    """
    Delta estruturado de um evento.

    `facts_introduced` — fato novo, acessível às testemunhas.
    `facts_disclosed`  — fato existente que passa a ser acessível às testemunhas;
                         por isso só `UUID`.
    `facts_referenced` — base da ação do ator; não implica revelar. Aceita rótulo
                         local de fato introduzido neste mesmo delta (reação
                         imediata).
    """

    actor_id: UUID
    action: str = Field(min_length=1)
    target_ids: list[UUID] = Field(default_factory=list)
    location_id: OptionalEntityId = None
    time_index: int
    witnesses: list[UUID] = Field(default_factory=list)
    causal_links: list[CausalLink] = Field(default_factory=list)
    facts_introduced: list[FactSpec] = Field(default_factory=list)
    facts_disclosed: list[UUID] = Field(default_factory=list)
    facts_referenced: list[LocalRef] = Field(default_factory=list)
    relational_changes: list[RelationalChange] = Field(default_factory=list)

    @field_validator("target_ids", "witnesses", "facts_disclosed", "facts_referenced")
    @classmethod
    def _normalize_duplicates(cls, values: list) -> list:
        """
        Repetição em lista de referências não muda o significado (a mesma testemunha
        listada duas vezes é uma testemunha), então é normalizada em vez de rejeitada:
        não gasta tentativa de retry com saída inofensiva.

        `causal_links` e `relational_changes` ficam fora: duplicata exata gera aresta
        paralela inócua, e duas mudanças conflitantes no mesmo par, eixo e `time_index`
        já são acusadas por `check_relational_axis_consistency`; duplicar a regra aqui
        criaria duas fontes de verdade para o mesmo erro.
        """
        return _dedupe(values)

    @model_validator(mode="after")
    def _fact_ids_unique(self) -> Delta:
        """
        `FactSpec.id` repetido é REJEITADO, ao contrário das listas: dois
        fatos distintos sob o mesmo rótulo tornam ambíguo o que
        `facts_referenced` cita, e o mapa de `Ref` da conversão colidiria.
        """
        seen: set[str] = set()
        for fact in self.facts_introduced:
            if fact.id in seen:
                raise ValueError(f"FactSpec.id repetido: '{fact.id}'")
            seen.add(fact.id)
        return self

    @model_validator(mode="after")
    def _local_labels_resolve(self) -> Delta:
        """
        Todo rótulo local aponta para um nó que este delta cria, e do tipo certo para o
        campo:

            - `FactSpec.id` nunca é `EVENT_LABEL` nem começa com `AGENT_LABEL_PREFIX`
              (colidiria no mapa de `Ref` da conversão);
            - `reason_event` como rótulo só pode ser `EVENT_LABEL` (um fato não
              justifica mudança relacional);
            - `facts_referenced` como rótulo só pode ser um `FactSpec.id` deste delta
              (o evento não é fato): é o caso de reação imediata;
            - `basis_facts` segue a mesma regra de `facts_referenced`.

        Só forma: se um `UUID` aponta para nó existente e do tipo certo é integridade
        referencial, checada na conversão (`ConstructionError`).
        """
        fact_ids = {fact.id for fact in self.facts_introduced}
        if EVENT_LABEL in fact_ids:
            raise ValueError(f"FactSpec.id não pode ser '{EVENT_LABEL}'")
        for fact_id in fact_ids:
            if fact_id.startswith(AGENT_LABEL_PREFIX):
                raise ValueError(
                    f"FactSpec.id '{fact_id}' não pode começar com '{AGENT_LABEL_PREFIX}'"
                )

        for change in self.relational_changes:
            ref = change.reason_event
            if isinstance(ref, str) and ref != EVENT_LABEL:
                raise ValueError(f"reason_event '{ref}' não é UUID nem '{EVENT_LABEL}'")
            for basis in change.basis_facts:
                if isinstance(basis, str) and basis not in fact_ids:
                    raise ValueError(
                        f"basis_facts '{basis}' não é UUID nem fato introduzido neste delta"
                    )

        for ref in self.facts_referenced:
            if isinstance(ref, str) and ref not in fact_ids:
                raise ValueError(
                    f"facts_referenced '{ref}' não é UUID nem fato introduzido neste delta"
                )
        return self


# -- Bootstrap ------------------------------------------------------------

BOOTSTRAP_EVENT_LABEL = "e0"
"""Rótulo local do evento de gênese que ancora o estado de partida."""

BOOTSTRAP_TIME_INDEX = 0
"""`time_index` do estado de partida: o instante anterior a todo evento."""


class BootstrapEntity(BaseModel):
    """Entidade do elenco. `name` é o identificador dentro do bootstrap; o
    UUID canônico vem do `EntityRegistry`."""

    name: str = Field(min_length=1)
    entity_type: EntityType


class BootstrapFact(BaseModel):
    """
    Fato verdadeiro no início da história.

    `id` é rótulo local, como `FactSpec.id`. `about` e `known_by` citam entidades
    pelo nome declarado em `Bootstrap.entities`. `known_by` é conhecimento direto,
    em `BOOTSTRAP_TIME_INDEX`, sem testemunho, o que a propagação dos deltas não
    expressa. Quem conhece precisa ser CHARACTER, mas isso é do gate CHARACTER
    (`Violation`), não do schema: mesma fonte de verdade que barra testemunha
    NON_CHARACTER nos deltas.
    """

    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    about: list[str] = Field(default_factory=list)
    known_by: list[str] = Field(default_factory=list)

    @field_validator("about", "known_by")
    @classmethod
    def _normalize(cls, values: list[str]) -> list[str]:
        """Mesma normalização das listas do `Delta`."""
        return _dedupe(values)


class BootstrapRelation(BaseModel):
    """
    Relação dirigida vigente no início (nada é inferido da direção oposta). Entra
    no grafo em `BOOTSTRAP_TIME_INDEX`, ancorada no evento de gênese.
    """

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    axis: RelationAxis


class Bootstrap(BaseModel):
    """
    Estado de partida do mundo narrativo: elenco, fatos iniciais com quem os
    conhece, relações iniciais.

    Protege só a forma, como o `Delta`: nomes únicos, toda citação aponta para
    entidade declarada, rótulos de fato únicos e sem colisão com os rótulos
    reservados. Estado (eixo ocupado duas vezes, crente NON_CHARACTER) fica com os
    invariantes, rodados pelo validador.

    Exige ao menos um CHARACTER: o primeiro na ordem de declaração é o ator do
    evento de gênese (convenção). Nenhum invariante lê esse ator (o evento de
    gênese não referencia nem revela fato), mas `add_event_node` exige agência
    atribuível.
    """

    entities: list[BootstrapEntity] = Field(min_length=1)
    facts: list[BootstrapFact] = Field(default_factory=list)
    relations: list[BootstrapRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _well_formed(self) -> Bootstrap:
        """
        Nome de entidade e `id` de fato repetidos são rejeitados, não normalizados: são
        os identificadores do próprio bootstrap, e a repetição deixa ambíguo o que as
        citações apontam (mesmo critério de `FactSpec.id`).
        """
        names = [entity.name for entity in self.entities]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"nome de entidade repetido: {repeated}")
        if not any(e.entity_type == EntityType.CHARACTER for e in self.entities):
            raise ValueError("o elenco precisa de ao menos um CHARACTER (ator da gênese)")

        declared = set(names)

        def need(name: str, where: str) -> None:
            if name not in declared:
                raise ValueError(f"{where} cita entidade não declarada: '{name}'")

        seen: set[str] = set()
        for fact in self.facts:
            if fact.id in seen:
                raise ValueError(f"id de fato repetido: '{fact.id}'")
            seen.add(fact.id)
            if fact.id == BOOTSTRAP_EVENT_LABEL:
                raise ValueError(f"id de fato não pode ser '{BOOTSTRAP_EVENT_LABEL}'")
            if fact.id.startswith(AGENT_LABEL_PREFIX):
                raise ValueError(
                    f"id de fato '{fact.id}' não pode começar com '{AGENT_LABEL_PREFIX}'"
                )
            for name in fact.about:
                need(name, f"facts[{fact.id}].about")
            for name in fact.known_by:
                need(name, f"facts[{fact.id}].known_by")

        for relation in self.relations:
            need(relation.source, "relations.source")
            need(relation.target, "relations.target")
            if relation.relation_type == RELATION_ENDED:
                # O estado de partida declara o que VIGORA; um fim só
                # existe como transição de um estado anterior, e antes da
                # gênese não há nenhum.
                raise ValueError(
                    f"relação inicial {relation.source}->{relation.target} não pode ser "
                    f"'{RELATION_ENDED}' (fim de relação): declare só o que vigora"
                )
        return self

    @property
    def genesis_actor(self) -> str:
        """Nome do ator do evento de gênese: o primeiro CHARACTER declarado."""
        return next(e.name for e in self.entities if e.entity_type == EntityType.CHARACTER)


# -- Condição C2: sem a camada epistêmica ------------------------------------
#
# C2 tira a camada epistêmica COMO BLOCO (H2): o modelo não vê, não
# declara e o validador não verifica nada de conhecimento. Os schemas de C2
# são os de C3 sem os campos epistêmicos — e não os de C3 com os campos
# ignorados, porque o campo na ferramenta já é instrução ("declare a base").
#
# Saem: `witnesses` (só alimenta a propagação; a regra "só quem está presente
# fica sabendo" é epistêmica), `facts_introduced`, `facts_disclosed`,
# `facts_referenced`, `basis_facts` e `Bootstrap.facts`.
#
# Invariante protegido: todo `DeltaC2`/`BootstrapC2` válido se PROJETA num
# `Delta`/`Bootstrap` válido com as listas epistêmicas vazias, e a projeção
# é feita já na validação — erro do schema de C3 (ex.: `reason_event` que
# não é UUID nem `EVENT_LABEL`) aparece como `ValidationError` do schema de
# C2, o mesmo defeito de formato que o retry trata. Daí em diante o
# caminho é o de C3 (`delta_to_ops`, validador, gravação), e a conversão de
# uma projeção nunca gera op epistêmica (teste).
#
# Título do JSON Schema igual ao de C3 (`Delta`/`Bootstrap`): a ferramenta
# só difere nos campos, sem um nome que denuncie a condição.


class RelationalChangeC2(BaseModel):
    """`RelationalChange` sem `basis_facts` (o acoplamento não existe sem a
    camada epistêmica)."""

    model_config = ConfigDict(title="RelationalChange")

    source_id: UUID
    target_id: UUID
    relation_type: str = Field(min_length=1)
    axis: RelationAxis
    time_index: int
    reason_event: LocalRef = EVENT_LABEL


class DeltaC2(BaseModel):
    """`Delta` sem `witnesses` e sem os campos de fato. Ver o bloco acima."""

    model_config = ConfigDict(title="Delta")

    actor_id: UUID
    action: str = Field(min_length=1)
    target_ids: list[UUID] = Field(default_factory=list)
    location_id: OptionalEntityId = None
    time_index: int
    causal_links: list[CausalLink] = Field(default_factory=list)
    relational_changes: list[RelationalChangeC2] = Field(default_factory=list)

    @model_validator(mode="after")
    def _projects(self) -> DeltaC2:
        self.to_delta()
        return self

    def to_delta(self) -> Delta:
        """O `Delta` de C3 com os campos epistêmicos vazios."""
        return Delta.model_validate(
            {
                **self.model_dump(exclude={"relational_changes"}),
                "relational_changes": [c.model_dump() for c in self.relational_changes],
            }
        )


class BootstrapC2(BaseModel):
    """`Bootstrap` sem `facts`. Ver o bloco acima."""

    model_config = ConfigDict(title="Bootstrap")

    entities: list[BootstrapEntity] = Field(min_length=1)
    relations: list[BootstrapRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _projects(self) -> BootstrapC2:
        self.to_bootstrap()
        return self

    def to_bootstrap(self) -> Bootstrap:
        """O `Bootstrap` de C3 sem fatos."""
        return Bootstrap.model_validate(self.model_dump())
