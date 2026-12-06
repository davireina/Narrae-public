"""Rede multicamada única e tipada.

Todo nó carrega `layer` e `kind`. Toda aresta é intra-camada (`layer` = camada
em que vive) ou inter-camada (`layer = None` + `link_type: InterLayerType`).
Referência entre nós de camadas distintas é sempre aresta, nunca atributo: um
atributo seria invisível a `nx.has_path` e à matriz de supra-adjacência,
equivalendo a manter grafos separados. Fundamentação: Kivelä et al. (2014).

Intra-camada:
    causal      evento → evento      (`CausalEdgeType`)
    relacional  entidade → entidade  (`relation_type`, `axis`, `time_index`)
    epistêmica  agente → fato        (bipartido, `time_index`)

Inter-camada (`InterLayerType`):
    EVENT_ACTOR, EVENT_TARGET                        causal → relacional
    EVENT_INTRODUCES_FACT, EVENT_REFERENCES_FACT,
    EVENT_DISCLOSES_FACT                             causal → epistêmica
    FACT_ABOUT_ENTITY, AGENT_OF_ENTITY               epistêmica → relacional

Exceção: `reason_event` e `basis_facts` são atributos da aresta relacional,
porque ligam uma aresta a nós e o NetworkX não tem aresta apontando para
aresta. Uma aresta partindo do evento não serviria: o mesmo par pode ter várias
relações simultâneas, e ela não identificaria qual transição justifica.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

import networkx as nx

from src.registry import EntityType


class LayerType(StrEnum):
    """Camada a que um nó pertence, e a que uma aresta intra-camada
    pertence. Arestas inter-camada têm `layer = None`."""

    CAUSAL = "causal"
    RELATIONAL = "relational"
    EPISTEMIC = "epistemic"


class NodeKind(StrEnum):
    """
    Discriminador de tipo de nó. FactNode e AgentNode compartilham
    `layer=EPISTEMIC`; só `kind` permite impor o bipartido agente → fato.
    """

    EVENT = "event"
    ENTITY = "entity"
    FACT = "fact"
    AGENT = "agent"


class CausalEdgeType(StrEnum):
    """
    Tipo de aresta intra-camada causal. PRECEDES é ordem sem causação. Os três
    tipos estão sujeitos à aciclicidade e à ordem de `time_index`.
    """

    CAUSES = "causes"
    ENABLES = "enables"
    PRECEDES = "precedes"


class RelationAxis(StrEnum):
    """
    Eixo a que um `relation_type` pertence: estados exclusivos dentro do eixo,
    coexistentes entre eixos.

    O estado de um par ordenado num instante é a aresta de maior `time_index`
    por eixo. Enum fechado porque grafia divergente vinda do LLM criaria eixos
    fantasma. A partição é grosseira de propósito (O(n) rótulos contra uma matriz
    O(n²) de exclusão entre tipos) e estável entre gêneros. Sem eixos a camada
    seria append-only sem negação: `allied_with` em t=2 e `estranged_from` em t=9
    valeriam ambos para sempre, e o estado corrente não seria computável.
    """

    KINSHIP = "kinship"        # consanguinidade: sibling_of, parent_of
    BOND = "bond"              # vínculo formal: married_to, divorced_from
    ALLIANCE = "alliance"      # aliança prática: allied_with, rival_of
    AFFECTION = "affection"    # afeto privado: loves, resents
    HIERARCHY = "hierarchy"    # poder e dever: commands, serves, owes_to


RELATION_ENDED = "none"
"""
`relation_type` reservado para o fim de uma relação num eixo.

É verificado como qualquer transição, mas `relational_state_at` não o devolve
como estado. Quem lê arestas relacionais diretamente deve ignorá-lo.
"""


class InterLayerType(StrEnum):
    """
    Tipo de aresta inter-camada.

    AGENT_OF_ENTITY é acoplamento de identidade (a mesma entidade em duas
    camadas); os demais são dependência entre dimensões. O invariante sobre
    AGENT_OF_ENTITY mora em `src/invariants`.
    """

    EVENT_ACTOR = "event_actor"
    EVENT_TARGET = "event_target"
    EVENT_INTRODUCES_FACT = "event_introduces_fact"
    EVENT_REFERENCES_FACT = "event_references_fact"
    EVENT_DISCLOSES_FACT = "event_discloses_fact"
    FACT_ABOUT_ENTITY = "fact_about_entity"
    AGENT_OF_ENTITY = "agent_of_entity"


def edge_grants_knowledge(edge: Mapping[str, Any], at: int | None) -> bool:
    """
    A aresta `edge` torna o fato acessível ao agente até o instante `at`?

    Definição única de acessibilidade epistêmica: `check_epistemic_accessibility`
    e `NarraeGraph.knowledge_at` a usam, para que não divirjam. Conta só aresta
    intra-camada epistêmica; comparação `<=`. Sem `time_index` na aresta ou em
    `at`, conta como suficiente (super-inclusão, nunca acusação). Só é
    alcançável fora dos construtores, que exigem `int`.
    """
    if edge.get("layer") != LayerType.EPISTEMIC:
        return False
    known_at = edge.get("time_index")
    return known_at is None or at is None or known_at <= at


class NarraeGraph:
    """
    Wrapper tipado sobre um único `nx.MultiDiGraph` que carrega as três camadas e
    as arestas inter-camada.

    MultiDiGraph: direcionado porque a camada causal é um DAG; multi-aresta porque
    duas entidades podem ter mais de uma relação simultânea ("irmãos" e "rivais") e
    porque arestas de tipos diferentes conectam o mesmo par de nós sem colidir (um
    evento pode ser ator e alvo da mesma entidade).
    """

    def __init__(self) -> None:
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()

    # -- Validação e navegação compartilhadas -----------------------------

    def _require(self, node_id: UUID, kind: NodeKind, role: str) -> None:
        """
        Valida que `node_id` existe e é do `kind` esperado (`ValueError` uniforme).

        É integridade referencial, não invariante: nenhuma aresta nasce apontando para
        o vazio ou para o tipo errado. Checa `kind`, não `layer`, porque `kind`
        distingue FactNode de AgentNode dentro da camada epistêmica.
        """
        if node_id not in self._graph:
            raise ValueError(f"{role} {node_id} not found in graph")
        actual = self._graph.nodes[node_id].get("kind")
        if actual != kind:
            raise ValueError(f"{role} {node_id} is not a {kind.value.upper()} node")

    def _nodes_of_kind(self, kind: NodeKind) -> list[UUID]:
        return [n for n, data in self._graph.nodes(data=True) if data.get("kind") == kind]

    def _link(self, source: UUID, target: UUID, link_type: InterLayerType) -> None:
        """
        Cria uma aresta inter-camada (`layer=None`, ignorada pelas subviews por camada).
        """
        self._graph.add_edge(source, target, layer=None, link_type=link_type)

    def _linked(self, source: UUID, link_type: InterLayerType) -> Iterator[UUID]:
        """Vizinhos alcançados a partir de `source` por um tipo de aresta
        inter-camada."""
        for _u, v, data in self._graph.out_edges(source, data=True):
            if data.get("link_type") == link_type:
                yield v

    def _linked_back(self, target: UUID, link_type: InterLayerType) -> Iterator[UUID]:
        """Nós que apontam para `target` por um tipo de aresta
        inter-camada."""
        for u, _v, data in self._graph.in_edges(target, data=True):
            if data.get("link_type") == link_type:
                yield u

    # -- Camada relacional --------------------------------------------------

    def add_entity_node(
        self, entity_id: UUID, entity_type: EntityType | None = None
    ) -> UUID:
        """
        Cria (ou devolve, se já existir) o EntityNode relacional. O `entity_id` do
        EntityRegistry é o node id.

        `entity_type`, quando fornecido na criação, fica armazenado no nó. Duplica um
        dado do EntityRegistry, mas permite verificar "só CHARACTER ocupa o papel de
        crente" só com o grafo, sem o registry, inclusive em grafo montado fora das
        guardas. Chamada repetida não revalida o tipo: a
        consistência é de `EntityRegistry.register`, para não haver duas fontes de
        verdade.
        """
        if entity_id in self._graph:
            existing = self._graph.nodes[entity_id].get("kind")
            if existing != NodeKind.ENTITY:
                raise ValueError(
                    f"node id {entity_id} already exists as {existing}, not ENTITY"
                )
            return entity_id
        self._graph.add_node(
            entity_id,
            layer=LayerType.RELATIONAL,
            kind=NodeKind.ENTITY,
            entity_type=entity_type,
        )
        return entity_id

    def entity_type_of(self, entity_id: UUID) -> EntityType | None:
        """
        `entity_type` armazenado no nó, ou `None` se o nó não existe ou foi criado sem
        ele. Silêncio por falta de dado: nunca "é NON_CHARACTER" por omissão.
        """
        if entity_id not in self._graph:
            return None
        return self._graph.nodes[entity_id].get("entity_type")

    def add_relational_edge(
        self,
        source: UUID,
        target: UUID,
        relation_type: str,
        axis: RelationAxis,
        reason_event: UUID,
        time_index: int,
        basis_facts: Sequence[UUID] = (),
    ) -> None:
        """
        Aresta relacional `source -> target`, rotulada por `relation_type`, classificada
        por `axis` e indexada por `time_index`.

        É dirigida e representa o que o delta afirma naquela direção, o que permite
        vínculo não correspondido. Relação simétrica exige as duas arestas, explícitas.

        `relation_type` é `str` livre (o vocabulário depende do gênero); `axis` é
        fechado (`RelationAxis`). Nenhum invariante conhece o significado do tipo.

        `time_index` é o da transição, não herdado de `reason_event`: a distância entre
        os dois representa causação indireta ("rompe no evento 9 por causa da traição
        no evento 3").

        `reason_event` (invariante mudança-com-causa) pode apontar para um evento
        anterior ao do delta corrente. `basis_facts` são os fatos em que a origem
        fundamenta a mudança, lidos pelo invariante de acoplamento relacional↔epistêmico;
        cada id precisa ser FACT, e tupla vazia é o caso comum. Ambos ficam como atributo
        da aresta (ver docstring do módulo).
        """
        self._require(source, NodeKind.ENTITY, "source")
        self._require(target, NodeKind.ENTITY, "target")
        self._require(reason_event, NodeKind.EVENT, "reason_event")
        for fact in basis_facts:
            self._require(fact, NodeKind.FACT, "basis fact")
        self._graph.add_edge(
            source,
            target,
            layer=LayerType.RELATIONAL,
            relation_type=relation_type,
            axis=axis,
            reason_event=reason_event,
            time_index=time_index,
            basis_facts=tuple(basis_facts),
        )

    def relational_state_at(
        self, source: UUID, target: UUID, time_index: int
    ) -> dict[RelationAxis, str]:
        """
        Estado relacional corrente de `source -> target` em `time_index`: para cada
        eixo, o `relation_type` da aresta mais recente não posterior ao instante. Eixos
        sem aresta até ali ficam de fora.

        Derivação de estado, não validação: não produz `Violation`. Pressupõe grafo
        válido quanto a `check_relational_axis_consistency`; num grafo que viole isso o
        resultado é arbitrário, porque a ambiguidade é invariante e não é resolvida
        aqui por desempate implícito.

        Se a aresta mais recente do eixo é `RELATION_ENDED`, o eixo sai do resultado.
        A filtragem vem depois de escolher a mais recente: um fim antigo seguido de
        nova relação devolve a nova.
        """
        latest: dict[RelationAxis, tuple[int, str]] = {}
        for data in (self._graph.get_edge_data(source, target) or {}).values():
            if data.get("layer") != LayerType.RELATIONAL:
                continue
            axis, at = data.get("axis"), data.get("time_index")
            if axis is None or at is None or at > time_index:
                continue
            previous = latest.get(axis)
            if previous is None or at > previous[0]:
                latest[axis] = (at, data.get("relation_type"))
        return {
            axis: relation
            for axis, (_at, relation) in latest.items()
            if relation != RELATION_ENDED
        }

    # -- Camada causal ----------------------------------------------------

    def add_event_node(
        self,
        actor_id: UUID,
        time_index: int,
        target_ids: list[UUID] | None = None,
        facts_referenced: list[UUID] | None = None,
        action: str | None = None,
    ) -> UUID:
        """
        Cria um EventNode e as arestas inter-camada que o ancoram nas outras duas
        camadas.

        `actor_id` é singular e obrigatório; `target_ids` é plural. A assimetria é
        deliberada: o invariante de acessibilidade epistêmica exige um agente
        identificável, e recepção não é lida por invariante nenhum. Cena com
        vários agentes vira uma entidade coletiva ou eventos consecutivos no mesmo
        `time_index`; vários agentes agindo ao mesmo tempo com conhecimento
        divergente não é representável (limitação declarada).

        `facts_referenced` são fatos previamente estabelecidos que o ator usa como
        base da ação (EVENT_REFERENCES_FACT); é o que o invariante de acessibilidade
        verifica.

        `time_index` ordena o evento na linha do tempo da narrativa. Vem do delta e
        não coincide necessariamente com a ordem de geração: um flashback gerado no
        turno 9 pode ter `time_index` 2.

        `action`, opcional, é atributo do nó: nenhum invariante o lê, mas o contexto da
        prosa, o estado do delta e a mensagem de retry descrevem eventos por ela. No
        loop todo evento a tem. `location` não é modelado: nenhum invariante nem etapa
        do loop o consome.
        """
        self._require(actor_id, NodeKind.ENTITY, "actor_id")
        for target_id in target_ids or []:
            self._require(target_id, NodeKind.ENTITY, "target_id")
        for fact_id in facts_referenced or []:
            self._require(fact_id, NodeKind.FACT, "referenced fact")

        node_id = uuid4()
        self._graph.add_node(
            node_id,
            layer=LayerType.CAUSAL,
            kind=NodeKind.EVENT,
            time_index=time_index,
            action=action,
        )
        self._link(node_id, actor_id, InterLayerType.EVENT_ACTOR)
        for target_id in target_ids or []:
            self._link(node_id, target_id, InterLayerType.EVENT_TARGET)
        for fact_id in facts_referenced or []:
            self.add_fact_reference(node_id, fact_id)
        return node_id

    def add_fact_reference(self, event: UUID, fact: UUID) -> None:
        """
        Liga um evento já existente a um fato que o ator usa como base da ação
        (EVENT_REFERENCES_FACT). É a aresta que `add_event_node` cria por
        `facts_referenced`, que delega a este método.

        Existe porque um fato introduzido pelo próprio evento só nasce depois dele
        (precisa de `introduced_by`). Sem este método, "testemunhar e agir no mesmo
        evento" não é expressável e a reação imediata vira falso positivo.
        """
        self._require(event, NodeKind.EVENT, "event")
        self._require(fact, NodeKind.FACT, "referenced fact")
        self._link(event, fact, InterLayerType.EVENT_REFERENCES_FACT)

    def add_fact_disclosure(self, event: UUID, fact: UUID) -> None:
        """
        Liga um evento a um fato existente que ele torna acessível às testemunhas
        (EVENT_DISCLOSES_FACT; `facts_disclosed` do Delta).

        Distinta de EVENT_REFERENCES_FACT: referenciar é usar o fato como base da ação
        e não implica revelar; revelar é o fato ser o objeto da ação. Consumidores:
        `check_epistemic_disclosure_source` (quem revela precisa saber), o contexto da
        prosa e a mensagem de retry.

        Só a estrutura: que o ator conheça o fato é regra de domínio e vive em
        `src/invariants`.
        """
        self._require(event, NodeKind.EVENT, "event")
        self._require(fact, NodeKind.FACT, "disclosed fact")
        self._link(event, fact, InterLayerType.EVENT_DISCLOSES_FACT)

    def action_of(self, event: UUID) -> str | None:
        """Descrição da ação do evento, ou `None` se não foi fornecida."""
        return self._graph.nodes[event].get("action")

    def add_causal_edge(
        self,
        source: UUID,
        target: UUID,
        edge_type: CausalEdgeType,
        reason: str | None = None,
    ) -> None:
        """
        Aresta causal tipada `source -> target`.

        `reason` é justificativa textual livre e opcional, gravada na aresta; nenhum
        invariante a lê.

        Sem checagem de aciclicidade nem de ordem temporal aqui: são regras de domínio
        (`src/invariants`). O loop aplica o delta e só então valida, então o grafo
        precisa poder assumir transitoriamente um estado inválido para que a violação
        seja detectável.
        """
        self._require(source, NodeKind.EVENT, "source")
        self._require(target, NodeKind.EVENT, "target")
        self._graph.add_edge(
            source,
            target,
            layer=LayerType.CAUSAL,
            edge_type=edge_type,
            reason=reason,
        )

    def events(self) -> list[UUID]:
        """
        EventNodes do grafo, na ordem de inserção (consumidor: `compose_world_state`,
        que lista os eventos citáveis). Quem precisa de ordem semântica ordena por
        `time_index_of`.
        """
        return self._nodes_of_kind(NodeKind.EVENT)

    def time_index_of(self, event: UUID) -> int | None:
        """
        `time_index` do evento, ou `None` se o nó não o tem (só alcançável fora das
        guardas). Id que não é EventNode levanta `ValueError`.
        """
        self._require(event, NodeKind.EVENT, "event")
        return self._graph.nodes[event].get("time_index")

    def actor_of(self, event: UUID) -> UUID | None:
        """
        EntityNode do ator do evento, via EVENT_ACTOR. Singular por construção:
        `add_event_node` cria exatamente uma aresta dessas, e o invariante epistêmico
        depende disso.
        """
        return next(self._linked(event, InterLayerType.EVENT_ACTOR), None)

    def targets_of(self, event: UUID) -> list[UUID]:
        """EntityNodes alvo do evento, via EVENT_TARGET. Lista vazia
        quando o evento não tem alvo."""
        return list(self._linked(event, InterLayerType.EVENT_TARGET))

    def facts_referenced_by(self, event: UUID) -> list[UUID]:
        """FactNodes que o evento usa como base da ação, via
        EVENT_REFERENCES_FACT."""
        return list(self._linked(event, InterLayerType.EVENT_REFERENCES_FACT))

    def facts_disclosed_by(self, event: UUID) -> list[UUID]:
        """FactNodes que o evento revela, via EVENT_DISCLOSES_FACT."""
        return list(self._linked(event, InterLayerType.EVENT_DISCLOSES_FACT))

    def facts_introduced_by(self, event: UUID) -> list[UUID]:
        """
        FactNodes que o evento introduz (EVENT_INTRODUCES_FACT); inverso de
        `introducing_event`. Lido por `enrich_context` a partir do grafo comitado,
        porque depois do commit um `FactSpec` do delta só existe como UUID gerado pelo
        grafo.
        """
        return list(self._linked(event, InterLayerType.EVENT_INTRODUCES_FACT))

    # -- Camada epistêmica --------------------------------------------------

    def add_fact_node(
        self,
        content_entities: list[UUID],
        introduced_by: UUID | None = None,
        content: str | None = None,
    ) -> UUID:
        """
        Cria um FactNode e as arestas inter-camada correspondentes.

        `content_entities` viram FACT_ABOUT_ENTITY até EntityNodes existentes; qualquer
        entidade (CHARACTER ou NON_CHARACTER) pode ser conteúdo de um fato. Um
        CHARACTER pode ser o sujeito de um fato sem ser o crente: o papel de crente é
        exclusivo do AgentNode.

        `introduced_by` vira EVENT_INTRODUCES_FACT a partir do evento. Criada no único
        ponto em que um fato nasce, a cardinalidade 1:N fica garantida por construção
        (no máximo um evento de origem), e a propagação ganha o caminho
        `fato → evento → witnesses`.

        `content` é o texto do fato, atributo opcional do nó: nenhum invariante o lê,
        mas `enrich_context` precisa dizer em linguagem natural o que um personagem
        sabe, inclusive sobre fatos anteriores à janela de continuidade.
        """
        for entity_id in content_entities:
            self._require(entity_id, NodeKind.ENTITY, "content entity")
        if introduced_by is not None:
            self._require(introduced_by, NodeKind.EVENT, "introduced_by")

        node_id = uuid4()
        self._graph.add_node(
            node_id, layer=LayerType.EPISTEMIC, kind=NodeKind.FACT, content=content
        )
        for entity_id in content_entities:
            self._link(node_id, entity_id, InterLayerType.FACT_ABOUT_ENTITY)
        if introduced_by is not None:
            self._link(introduced_by, node_id, InterLayerType.EVENT_INTRODUCES_FACT)
        return node_id

    def add_agent_node(self, entity_id: UUID) -> UUID:
        """
        Cria um AgentNode epistêmico (o papel de crente de uma entidade CHARACTER) e o
        acopla ao EntityNode relacional da mesma entidade por AGENT_OF_ENTITY.

        É o acoplamento de identidade: state-node distinto, com id próprio, ligado por
        aresta à instância relacional da mesma entidade. O invariante que se impõe
        sobre ele (consistência entre alteração relacional e conhecimento mútuo) vive
        em `src/invariants`.

        Idempotente, como `add_entity_node`. Uma entidade tem no máximo um AgentNode:
        dois dividiriam o conhecimento do mesmo personagem e, como `find_agent_node`
        devolve um só, o invariante de acessibilidade acusaria um personagem que de
        fato conhece o fato (falso positivo, que quebra a solidez e infla a taxa de
        fallback).
        """
        self._require(entity_id, NodeKind.ENTITY, "entity_id")
        existing = self.find_agent_node(entity_id)
        if existing is not None:
            return existing
        node_id = uuid4()
        self._graph.add_node(node_id, layer=LayerType.EPISTEMIC, kind=NodeKind.AGENT)
        self._link(node_id, entity_id, InterLayerType.AGENT_OF_ENTITY)
        return node_id

    def add_knowledge_edge(self, agent: UUID, fact: UUID, time_index: int) -> None:
        """
        Aresta epistêmica `agent -> fact` (grafo bipartido de personagens a fatos).

        `time_index` é o momento em que o fato se torna acessível ao agente,
        tipicamente o do evento em que ele foi testemunha; o invariante de
        acessibilidade o compara com o `time_index` do evento que referencia o fato.
        O bipartido é imposto por `kind`: `layer` não bastaria, porque AgentNode e
        FactNode são ambos EPISTEMIC.
        """
        self._require(agent, NodeKind.AGENT, "agent")
        self._require(fact, NodeKind.FACT, "fact")
        self._graph.add_edge(
            agent, fact, layer=LayerType.EPISTEMIC, time_index=time_index
        )

    def find_agent_node(self, entity_id: UUID) -> UUID | None:
        """
        AgentNode epistêmico de uma entidade, ou `None` se ela ainda não ocupa o papel
        de crente. Percorre as arestas AGENT_OF_ENTITY que chegam no nó relacional
        (consulta local).
        """
        if entity_id not in self._graph:
            return None
        return next(self._linked_back(entity_id, InterLayerType.AGENT_OF_ENTITY), None)

    def knowledge_at(self, entity_id: UUID, time_index: int) -> frozenset[UUID]:
        """
        FactNodes acessíveis à entidade em `time_index`: a vizinhança do seu AgentNode,
        restrita às arestas de conhecimento com `time_index <=` o instante. É o corte
        temporal da camada epistêmica, par de `relational_state_at`. Derivação de
        estado, não validação.

        Entidade sem AgentNode devolve conjunto vazio (não sabe nada); não é erro,
        porque NON_CHARACTER nunca terá AgentNode. Id que não é EntityNode do grafo
        levanta `ValueError`: um UUID errado não pode passar por "não sabe nada".

        O instante é tempo da história, não ordem de geração: um flashback gerado depois
        já está acessível a quem o viveu em `t=1`. Várias arestas pelo mesmo fato valem
        pela mais cedo, em qualquer ordem de inserção. Só primeira ordem: o conjunto não
        registra quem sabe que quem sabe.
        """
        self._require(entity_id, NodeKind.ENTITY, "entity")
        agent = self.find_agent_node(entity_id)
        if agent is None:
            return frozenset()
        return frozenset(
            fact
            for _agent, fact, data in self._graph.out_edges(agent, data=True)
            if edge_grants_knowledge(data, time_index)
            and self._graph.nodes[fact].get("kind") == NodeKind.FACT
        )

    def knowledge_since(self, entity_id: UUID) -> dict[UUID, int | None]:
        """
        Para cada fato que a entidade conhece, o instante a partir do qual o conhece: o
        `time_index` da aresta de conhecimento mais cedo.

        Inverso de `knowledge_at`; os dois concordam por construção:
        `f ∈ knowledge_at(e, t)` ⇔ `f in since and (since[f] is None or since[f] <= t)`,
        pois usam o mesmo predicado (`edge_grants_knowledge`, com `at=None` = qualquer
        instante). Usado por `compose_world_state`: o gerador escolhe o `time_index` do
        evento e precisa saber desde quando cada personagem conhece cada fato.

        `None` = aresta sem `time_index` (só fora das guardas): o predicado a trata como
        válida em qualquer instante, então aqui ela domina qualquer `int`. Entidade sem
        AgentNode devolve `{}`; id que não é EntityNode levanta `ValueError`.
        """
        self._require(entity_id, NodeKind.ENTITY, "entity")
        agent = self.find_agent_node(entity_id)
        if agent is None:
            return {}
        since: dict[UUID, int | None] = {}
        for _agent, fact, data in self._graph.out_edges(agent, data=True):
            if not edge_grants_knowledge(data, None):
                continue
            if self._graph.nodes[fact].get("kind") != NodeKind.FACT:
                continue
            at = data.get("time_index")
            if fact not in since:
                since[fact] = at
            elif since[fact] is not None and (at is None or at < since[fact]):
                since[fact] = at
        return since

    def facts(self) -> list[UUID]:
        """
        FactNodes do grafo, na ordem de inserção (consumidor: `compose_world_state`,
        que lista os fatos citáveis).
        """
        return self._nodes_of_kind(NodeKind.FACT)

    def entity_of_agent(self, agent: UUID) -> UUID | None:
        """EntityNode relacional acoplado a um AgentNode, via
        AGENT_OF_ENTITY."""
        return next(self._linked(agent, InterLayerType.AGENT_OF_ENTITY), None)

    def fact_content(self, fact: UUID) -> list[UUID]:
        """EntityNodes que um fato referencia como conteúdo."""
        return list(self._linked(fact, InterLayerType.FACT_ABOUT_ENTITY))

    def fact_text(self, fact: UUID) -> str | None:
        """Texto do fato, ou `None` se não foi fornecido. Distinto de
        `fact_content`, que devolve as ENTIDADES de que o fato trata."""
        return self._graph.nodes[fact].get("content")

    def introducing_event(self, fact: UUID) -> UUID | None:
        """EventNode que introduziu o fato, via EVENT_INTRODUCES_FACT."""
        return next(
            self._linked_back(fact, InterLayerType.EVENT_INTRODUCES_FACT), None
        )

    # -- Acesso bruto -------------------------------------------------------

    @property
    def graph(self) -> nx.MultiDiGraph:
        """
        Acesso direto ao `nx.MultiDiGraph` subjacente, para composição de invariantes,
        queries cross-layer (`has_path`) e leitura direta das arestas.
        """
        return self._graph
    # -- Serialização -------------------------------------------------

    def to_node_link(self) -> dict[str, Any]:
        """
        Grafo como dicionário node-link só com tipos JSON (`str`, `int`, `None`,
        `list`, `dict`); a escrita em arquivo é de quem chama.

        Formato próprio, não `nx.node_link_data`, cuja assinatura mudou na NetworkX
        3.4: o arquivo do corpus não pode depender da versão instalada no dia da
        rodada.

        Invariante protegido (fidelidade da gravação): para todo grafo montado pela API
        `add_*`, `from_node_link(to_node_link())`, inclusive atravessando
        `json.dumps`/`json.loads`, tem os mesmos nós na mesma ordem, os mesmos
        atributos com o mesmo tipo (enum como enum, UUID como UUID, `None` como `None`)
        e as mesmas arestas `(u, v, key, atributos)` na mesma ordem de saída. O tipo
        importa porque os enums são `StrEnum` (`"causal" == LayerType.CAUSAL`): uma
        volta que devolvesse `str` passaria em igualdade e quebraria em silêncio.

        Atributo fora de `_ATTR_CODECS`, ou de tipo diferente do que os `add_*`
        escrevem, é `GraphFormatError` já na gravação.
        """
        if self._graph.graph:
            raise GraphFormatError(
                f"atributos de grafo não serializáveis: {sorted(self._graph.graph)}"
            )
        nodes = []
        for node_id, data in self._graph.nodes(data=True):
            record = {"id": _encode_uuid(node_id, "node id")}
            record.update(_encode_attrs(data, "node"))
            nodes.append(record)
        edges = []
        for u, v, key, data in self._graph.edges(keys=True, data=True):
            record = {
                "source": _encode_uuid(u, "edge source"),
                "target": _encode_uuid(v, "edge target"),
                "key": _encode_int(key, "edge key"),
            }
            record.update(_encode_attrs(data, "edge"))
            edges.append(record)
        return {
            "format": GRAPH_FORMAT,
            "version": GRAPH_FORMAT_VERSION,
            "nodes": nodes,
            "edges": edges,
        }

    @classmethod
    def from_node_link(cls, data: Mapping[str, Any]) -> NarraeGraph:
        """
        Inverso de `to_node_link`. Escreve direto no `MultiDiGraph`, sem passar pelas
        guardas `add_*`: reaplicá-las exigiria reordenar a criação e não protegeria
        nada que a ida e volta não proteja. A decodificação é estrita: tipo errado,
        valor fora do enum, `bool` no lugar de `int`, atributo desconhecido, formato ou
        versão diferentes levantam `GraphFormatError`. JSON que não saiu de
        `to_node_link` está fora do contrato.

        Ordem garantida: nós e arestas de saída de cada nó (incluindo chaves de
        multiaresta). A ordem das arestas de entrada não é garantida; hoje nenhum
        leitor depende dela.
        """
        if not isinstance(data, Mapping):
            raise GraphFormatError("grafo serializado precisa ser um objeto")
        expected = {"format", "version", "nodes", "edges"}
        if set(data) != expected:
            raise GraphFormatError(f"chaves de topo {sorted(data)}, esperado {sorted(expected)}")
        if data["format"] != GRAPH_FORMAT:
            raise GraphFormatError(f"formato {data['format']!r}, esperado {GRAPH_FORMAT!r}")
        if data["version"] != GRAPH_FORMAT_VERSION or isinstance(data["version"], bool):
            raise GraphFormatError(
                f"versão {data['version']!r}, esperada {GRAPH_FORMAT_VERSION}"
            )
        nodes, edges = data["nodes"], data["edges"]
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise GraphFormatError("'nodes' e 'edges' precisam ser listas")

        graph = cls()
        raw = graph._graph
        for record in nodes:
            if not isinstance(record, Mapping) or "id" not in record:
                raise GraphFormatError(f"nó sem 'id': {record!r}")
            node_id = _decode_uuid(record["id"], "node id")
            if node_id in raw:
                raise GraphFormatError(f"nó repetido: {node_id}")
            attrs = {k: v for k, v in record.items() if k != "id"}
            raw.add_node(node_id, **_decode_attrs(attrs, "node"))
        for record in edges:
            if not isinstance(record, Mapping) or not {"source", "target", "key"} <= set(
                record
            ):
                raise GraphFormatError(f"aresta sem source/target/key: {record!r}")
            u = _decode_uuid(record["source"], "edge source")
            v = _decode_uuid(record["target"], "edge target")
            key = _decode_int(record["key"], "edge key")
            if u not in raw or v not in raw:
                raise GraphFormatError(f"aresta {u} -> {v} aponta para nó inexistente")
            if raw.has_edge(u, v, key):
                raise GraphFormatError(f"aresta repetida: {u} -> {v} [{key}]")
            attrs = {k: x for k, x in record.items() if k not in {"source", "target", "key"}}
            raw.add_edge(u, v, key=key, **_decode_attrs(attrs, "edge"))
        return graph


# -- Codecs de atributo ----------------------------------------------------

GRAPH_FORMAT = "narrae-graph"
GRAPH_FORMAT_VERSION = 1


class GraphFormatError(ValueError):
    """
    Grafo que não pode ser gravado ou lido sem perda de fidelidade: atributo fora
    da tabela, tipo divergente do que os `add_*` escrevem, ou arquivo de outro
    formato/versão. Subclasse de `ValueError`.
    """


def _encode_uuid(value: Any, where: str) -> str:
    if not isinstance(value, UUID):
        raise GraphFormatError(f"{where}: esperado UUID, veio {type(value).__name__}")
    return str(value)


def _decode_uuid(value: Any, where: str) -> UUID:
    if not isinstance(value, str):
        raise GraphFormatError(f"{where}: esperado UUID em texto, veio {value!r}")
    try:
        return UUID(value)
    except ValueError as exc:
        raise GraphFormatError(f"{where}: UUID inválido {value!r}") from exc


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _encode_int(value: Any, where: str) -> int:
    if not _is_int(value):
        raise GraphFormatError(f"{where}: esperado int, veio {value!r}")
    return value


_decode_int = _encode_int


def _str_codec(nullable: bool):
    def check(value: Any, where: str) -> str | None:
        if value is None and nullable:
            return None
        if type(value) is not str:  # StrEnum é str: aqui só str puro
            raise GraphFormatError(f"{where}: esperado str, veio {value!r}")
        return value

    return check, check


def _enum_codec(enum_cls: type[StrEnum], nullable: bool):
    def encode(value: Any, where: str) -> str | None:
        if value is None and nullable:
            return None
        if not isinstance(value, enum_cls):
            raise GraphFormatError(
                f"{where}: esperado {enum_cls.__name__}, veio {value!r}"
            )
        return value.value

    def decode(value: Any, where: str) -> StrEnum | None:
        if value is None and nullable:
            return None
        try:
            return enum_cls(value)
        except ValueError as exc:
            raise GraphFormatError(
                f"{where}: {value!r} não é {enum_cls.__name__}"
            ) from exc

    return encode, decode


def _encode_uuid_tuple(value: Any, where: str) -> list[str]:
    if not isinstance(value, tuple):
        raise GraphFormatError(f"{where}: esperado tuple, veio {type(value).__name__}")
    return [_encode_uuid(item, where) for item in value]


def _decode_uuid_tuple(value: Any, where: str) -> tuple[UUID, ...]:
    if not isinstance(value, list):
        raise GraphFormatError(f"{where}: esperado lista, veio {value!r}")
    return tuple(_decode_uuid(item, where) for item in value)


_ATTR_CODECS: dict[str, tuple[Any, Any]] = {
    # Tabela plana por nome: cada atributo tem um só tipo em todas as formas de nó/aresta.
    # Atributo novo no grafo exige entrada aqui (teste: test_graph_serialization.py).
    "layer": _enum_codec(LayerType, nullable=True),  # None = inter-camada
    "kind": _enum_codec(NodeKind, nullable=False),
    "entity_type": _enum_codec(EntityType, nullable=True),
    "time_index": (_encode_int, _decode_int),
    "action": _str_codec(nullable=True),
    "content": _str_codec(nullable=True),
    "link_type": _enum_codec(InterLayerType, nullable=False),
    "edge_type": _enum_codec(CausalEdgeType, nullable=False),
    "reason": _str_codec(nullable=True),
    "relation_type": _str_codec(nullable=False),
    "axis": _enum_codec(RelationAxis, nullable=False),
    "reason_event": (_encode_uuid, _decode_uuid),
    "basis_facts": (_encode_uuid_tuple, _decode_uuid_tuple),
}


def _codec(name: str, where: str):
    try:
        return _ATTR_CODECS[name]
    except KeyError:
        raise GraphFormatError(f"{where}: atributo desconhecido {name!r}") from None


def _encode_attrs(attrs: Mapping[str, Any], where: str) -> dict[str, Any]:
    return {
        name: _codec(name, where)[0](value, f"{where}.{name}")
        for name, value in attrs.items()
    }


def _decode_attrs(attrs: Mapping[str, Any], where: str) -> dict[str, Any]:
    return {
        name: _codec(name, where)[1](value, f"{where}.{name}")
        for name, value in attrs.items()
    }
