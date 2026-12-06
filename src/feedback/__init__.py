"""Mensagem de retry informado: o texto que volta ao gerador de delta quando a
tentativa anterior não valeu.

O retry descarta o delta e regenera do zero, então a mensagem é a única memória
da recusa; o chamador a concatena ao `compose_delta_prompt`.
`retry_feedback(result, delta, graph, registry, attempt) -> str` é pura e
total: todo `DryRunResult` não aceito produz texto. `graph` é o grafo anterior
ao evento; `delta` é a tentativa recusada.

Três invariantes protegidos, por teste sobre a saída:

1. **Linguagem do mundo, nunca do mecanismo.** A mensagem nomeia o problema do
   mundo ("Ana ainda não sabia de X em t=3"), nunca o checador; falar em
   validação ou rejeição incentiva a omitir a declaração.
2. **Nenhum UUID, nenhum termo interno.** Tudo é traduzido para nome do
   registry, texto do fato ou ação do evento.
3. **Não ensina omissão.** "Tire o fato de `facts_referenced`/`basis_facts`/
   `facts_disclosed`" escapa em silêncio; só aparece como caso distinto (a
   ação é palpite), nunca como única nem primeira saída.

**Escalar**: `attempt` (a partir de 1) é a tentativa recusada. Nível 1 diz o
problema (quem, o quê, quando); nível 2 acrescenta o que o estado mostra e as
saídas que preservam a ação; nível 3 é o teto, com a saída mais direta que não
é omissão. Quantas tentativas há é decisão do loop.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from uuid import UUID

from src.conversion import delta_to_ops
from src.graph import LayerType, NarraeGraph, NodeKind
from src.invariants import InvariantType, Violation
from src.registry import EntityRegistry, EntityType
from src.schemas import EVENT_LABEL, Delta, RelationalChange
from src.validator import (
    AddAgent,
    AddCausalEdge,
    AddEvent,
    AddFact,
    AddFactDisclosure,
    AddRelationalEdge,
    ConstructionError,
    DryRunResult,
    commit,
)

MAX_LEVEL = 3
"""Teto da escalada: tentativas além dele repetem o nível 3."""

_UUID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


class FeedbackError(ValueError):
    """
    A falha de construção não vem do que o modelo escreveu (um `Ref` que a nossa
    conversão deixou sem resolver, uma op de propagação), então não há mensagem a
    dar: gastar uma tentativa do gerador não a corrigiria. O loop decide o que
    fazer (provavelmente deixar subir como defeito do sistema).
    """


# A guarda de integridade referencial do grafo (`NarraeGraph._require`) fala
# sempre num de dois formatos: "<role> <id> not found in graph" ou "<role>
# <id> is not a <KIND> node". Daí sai o id culpado direto, da própria guarda
# (fonte única), em vez de refazer a ordem das guardas sobre os operandos da
# op. O formato é pinado em teste de ponta a ponta (guarda real -> mensagem).
_GUARD = re.compile(
    rf"^(?P<role>.+) (?P<id>{_UUID.pattern}) "
    r"(?P<problem>not found in graph|is not a [A-Z]+ node)$"
)

# (tipo da op, role da guarda) -> (campo do `Delta` que o modelo escreveu, tipo
# de nó que a guarda exige). O tipo da op desambigua o mesmo role ("source" é
# `source_id` numa mudança relacional e `from_event` num elo causal). O que
# não está aqui não nasce do delta do modelo: `Ref` que sobrou, aresta de
# conhecimento da propagação, `introduced_by`.
_OPERAND: dict[tuple[type, str], tuple[str, NodeKind]] = {
    (AddEvent, "actor_id"): ("actor_id", NodeKind.ENTITY),
    (AddEvent, "target_id"): ("target_ids", NodeKind.ENTITY),
    (AddEvent, "referenced fact"): ("facts_referenced", NodeKind.FACT),
    (AddFactDisclosure, "disclosed fact"): ("facts_disclosed", NodeKind.FACT),
    (AddFact, "content entity"): ("about_ids de facts_introduced", NodeKind.ENTITY),
    (AddRelationalEdge, "source"): ("source_id de relational_changes", NodeKind.ENTITY),
    (AddRelationalEdge, "target"): ("target_id de relational_changes", NodeKind.ENTITY),
    (AddRelationalEdge, "reason_event"): (
        "reason_event de relational_changes",
        NodeKind.EVENT,
    ),
    (AddRelationalEdge, "basis fact"): ("basis_facts de relational_changes", NodeKind.FACT),
    (AddCausalEdge, "source"): ("from_event de causal_links", NodeKind.EVENT),
    (AddAgent, "entity_id"): ("witnesses", NodeKind.ENTITY),
}

_AS_NOUN = {
    NodeKind.ENTITY: "uma entidade",
    NodeKind.EVENT: "um evento",
    NodeKind.FACT: "um fato",
    NodeKind.AGENT: "um agente",
}

# Seção do bloco de estado onde mora cada tipo de id citável (títulos
# pinados em `test_prompts.py`, `_QUOTED_FROM_STATE`).
_SECTION = {
    NodeKind.ENTITY: "Elenco",
    NodeKind.EVENT: "Eventos anteriores",
    NodeKind.FACT: "Fatos estabelecidos",
}


def escalation_level(attempt: int) -> int:
    """Nível de especificidade (1..`MAX_LEVEL`) da mensagem que segue a
    tentativa recusada de número `attempt` (a partir de 1); satura no teto."""
    if attempt < 1:
        raise ValueError(f"attempt começa em 1, veio {attempt}")
    return min(attempt, MAX_LEVEL)


@dataclass(frozen=True)
class Names:
    """
    Como a mensagem chama um nó: o nome do registry (entidade), o texto do
    fato ou a ação do evento. Devolve `None` quando o id não existe ou o nó
    não tem texto, e NUNCA o próprio id: quem monta a mensagem decide o que
    dizer sem nome (invariante 2).
    """

    graph: NarraeGraph
    registry: EntityRegistry

    def kind_of(self, node_id: UUID) -> NodeKind | None:
        """Tipo do nó no grafo, ou `None` se o id não existe nele."""
        nodes = self.graph.graph.nodes
        return nodes[node_id].get("kind") if node_id in nodes else None

    def of(self, node_id: UUID) -> str | None:
        record = self.registry.get_by_id(node_id)
        if record is not None:
            return record.name
        kind = self.kind_of(node_id)
        if kind == NodeKind.FACT:
            return self.graph.fact_text(node_id)
        if kind == NodeKind.EVENT:
            return self.graph.action_of(node_id)
        return None

    def scrub(self, text: str) -> str:
        """
        UUID dentro de texto livre do modelo (a ação do delta recusado) vira o nome,
        quando há, ou some. Não é reparo do estado: o texto só alimenta a mensagem,
        nunca o grafo.
        """

        def replace(match: re.Match[str]) -> str:
            name = self.of(UUID(match.group(0)))
            return name if name is not None else ""

        return " ".join(_UUID.sub(replace, text).split())


def retry_feedback(
    result: DryRunResult,
    delta: Delta,
    graph: NarraeGraph,
    registry: EntityRegistry,
    genesis_event: UUID,
    attempt: int,
) -> str:
    """
    Mensagem que segue a tentativa recusada `attempt`. Levanta `ValueError` com um
    `result` aceito (não há o que dizer) ou com `attempt < 1`.

    `genesis_event` (de `refs["e0"]`, como em `compose_delta_prompt`): a gênese
    nunca é sugerida como causa, porque o gerador não pode citá-la. Por parâmetro
    explícito, nunca inferida do texto da ação.
    """
    if result.accepted:
        raise ValueError("retry_feedback chamado com delta aceito")
    level = escalation_level(attempt)
    names = Names(graph, registry)

    lines = [_header(delta, names)]
    if result.construction_error is not None:
        lines += _construction_lines(result.construction_error, delta, names, level)
    else:
        lines += _violation_lines(
            result.violations, delta, graph, registry, genesis_event, level
        )
    return "\n".join(lines)


def _header(delta: Delta, names: Names) -> str:
    actor = names.of(delta.actor_id)
    who = f", de {actor}," if actor is not None else ""
    return (
        f"Na tentativa anterior, o evento «{names.scrub(delta.action)}»{who} "
        f"em t={delta.time_index}, não se sustentou no mundo descrito acima:"
    )


_GENERIC = (
    "- O que o evento declara contradiz o que o mundo já estabelece; "
    "revise a ação, o instante e o que ela cita."
)
"""Rede de segurança: classe sem texto próprio (`causal_acyclic` e
`relational_change_with_cause`, inalcançáveis por `Delta`), ou recomputação
que não bate com o número de violações."""


@dataclass(frozen=True)
class _World:
    """
    Os dois grafos de que a mensagem precisa.

    `before` é o mundo que o gerador viu: é dele que sai "quem sabe e desde
    quando". `after` é `before` com o delta recusado aplicado, o mesmo grafo que os
    invariantes julgaram: serve para achar os itens culpados com os leitores
    públicos (`knowledge_at`), em vez de ler o texto da `Violation`. Usar `after`
    para "quem sabe" seria errado: numa revelação recusada, as testemunhas
    apareceriam sabendo justamente pela revelação que não valeu. A exceção é o fato
    introduzido neste delta, que só existe em `after` (e lá seus conhecedores são
    legítimos: introduzir não foi o que falhou).
    """

    before: NarraeGraph
    after: NarraeGraph
    event: UUID
    refs: dict[str, UUID]
    registry: EntityRegistry
    genesis: UUID

    def reference_for(self, fact: UUID) -> NarraeGraph:
        return self.before if fact in self.before.graph.nodes else self.after

    def name(self, node_id: UUID) -> str | None:
        return Names(self.reference_for(node_id), self.registry).of(node_id)

    def knowers(self, fact: UUID) -> list[tuple[UUID, str, int | None]]:
        """(entidade, nome, desde) de cada personagem que conhece `fact` no
        grafo de referência, do mais cedo ao mais tarde (desempate pela ordem
        do registry); `None` (aresta sem instante) vem primeiro."""
        graph = self.reference_for(fact)
        found = []
        for order, record in enumerate(self.registry):
            if record.entity_type != EntityType.CHARACTER:
                continue
            since = graph.knowledge_since(record.id)
            if fact in since:
                at = since[fact]
                found.append((-1 if at is None else at, order, record.id, record.name, at))
        return [(eid, name, at) for *_key, eid, name, at in sorted(found)]


def _apply(
    graph: NarraeGraph, delta: Delta, registry: EntityRegistry, genesis: UUID
) -> _World | None:
    """`_World` do delta recusado, ou `None` se as ops não aplicam (não
    deveria: só se chega aqui sem `ConstructionError`)."""
    after = deepcopy(graph)
    try:
        refs = commit(after, delta_to_ops(delta))
    except ValueError:
        return None
    return _World(graph, after, refs[EVENT_LABEL], refs, registry, genesis)


def _violation_lines(
    violations: Sequence[Violation],
    delta: Delta,
    graph: NarraeGraph,
    registry: EntityRegistry,
    genesis: UUID,
    level: int,
) -> list[str]:
    """
    Despacho por classe: `Violation` só traz texto e não diz de qual fato fala,
    então cada classe recomputa os seus itens culpados e dá uma linha por item. Se a
    recomputação não acha exatamente tantos itens quanto há violações da classe, a
    classe cai no genérico (melhor esforço: nunca levanta). Ordem das classes =
    ordem em que as violações chegam (a de `INVARIANTS`), determinística.
    """
    world = _apply(graph, delta, registry, genesis)
    by_class: dict[InvariantType, int] = {}
    for violation in violations:
        by_class[violation.invariant] = by_class.get(violation.invariant, 0) + 1

    lines: list[str] = []
    for invariant, count in by_class.items():
        renderer = _RENDERERS.get(invariant)
        rendered = renderer(world, delta, level) if renderer and world else None
        if rendered is not None and len(rendered) == count:
            lines += rendered
        else:
            lines += [_GENERIC] * count
    return lines


# -- Família epistêmica -------------------------------------------------------
#
# Mesmo esqueleto nas três classes, porque a pergunta é a mesma ("o sujeito
# conhecia o fato no instante?"; regra única em `_inaccessible_to`):
#   nível 1: o problema (quem, o quê, quando);
#   nível 2: + quem sabe e desde quando + as saídas que preservam a ação, e
#            por último a do palpite, redigida como mudança da AÇÃO (ela diz
#            que desconfia), nunca como retirada do fato do campo;
#   nível 3: + "O mais direto: ...", a saída concreta que não é omissão, e
#            que é a última coisa que o modelo lê.
# A descoberta (fato novo de mesmo conteúdo, regra do DELTA_PROMPT) só é
# oferecida quando ninguém sabe o fato: quando alguém sabe, ensinaria a
# contornar qualquer recusa duplicando o fato.


def _since_text(at: int | None) -> str:
    return "" if at is None else f" (desde t={at})"


def _knowers_text(knowers: list[tuple[UUID, str, int | None]]) -> str:
    if not knowers:
        return " Ninguém sabe disso ainda."
    listed = ", ".join(f"{name}{_since_text(at)}" for _eid, name, at in knowers)
    return f" Quem sabe disso: {listed}."


def _known_by_then(knowers, at: int) -> list[tuple[UUID, str, int | None]]:
    return [k for k in knowers if k[2] is None or k[2] <= at]


def _subject_since(knowers, subject: UUID) -> int | None:
    """Desde quando o próprio sujeito sabe, ou `None` se não sabe (aqui o
    sujeito nunca sabe a tempo, então `None` só significa "não sabe")."""
    return next((at for eid, _n, at in knowers if eid == subject), None)


def _direct(
    knowers,
    subject: UUID,
    at: int,
    *,
    later: str,
    other: str,
    late: str,
    none: str,
    last: UUID | None = None,
) -> str:
    """
    A saída do nível 3, na ordem:
    1. o próprio sujeito sabe depois -> mover o instante (`later`, `{t}`);
    2. outro já sabe no instante -> passar para quem sabe (`other`, `{k}`);
    3. outro sabe, mas só depois -> `late` (`{k}`, `{t}`);
    4. ninguém sabe -> `none` (só aqui a descoberta pode aparecer).

    `last` vai para o fim da fila de quem pode contar, sem sair dela: no acoplamento
    é o ALVO, que costuma saber o fato justamente por tê-lo feito (sugerir que o
    sabotador conte a própria sabotagem). Excluí-lo seria falso quando ele é o
    único que sabe a tempo ("ninguém sabe").
    """
    own = _subject_since(knowers, subject)
    if own is not None and own > at:
        return " O mais direto: " + later.format(t=own)
    others = sorted((k for k in knowers if k[0] != subject), key=lambda k: k[0] == last)
    in_time = _known_by_then(others, at)
    if in_time:
        return " O mais direto: " + other.format(k=in_time[0][1])
    if others:
        return " O mais direto: " + late.format(k=others[0][1], t=others[0][2])
    return " O mais direto: " + none


def _actor_fact_lines(
    world: _World,
    delta: Delta,
    level: int,
    facts: list[UUID],
    *,
    verb: str,
    keep: str,
    hunch: str,
    discovery: str,
    later: str,
    other: str,
    late: str,
    none: str,
) -> list[str]:
    """Acessibilidade e revelação: o sujeito é o ator, o instante é o do
    evento. Os textos variam só no verbo e nas saídas."""
    actor = delta.actor_id
    t = delta.time_index
    actor_name = world.registry.get_by_id(actor).name
    known = world.after.knowledge_at(actor, t)

    lines = []
    for fact in facts:
        if fact in known:
            continue
        text = world.name(fact)
        line = f"- {actor_name} {verb} «{text}», mas em t={t} ainda não sabia disso."
        knowers = world.knowers(fact)
        if level >= 2:
            line += _knowers_text(knowers)
            line += " " + (keep if knowers else discovery).format(a=actor_name)
            line += " " + hunch.format(a=actor_name)
        if level >= 3:
            line += _direct(
                knowers,
                actor,
                t,
                later=later.format(a=actor_name, t="{t}"),
                other=other.format(a=actor_name, k="{k}"),
                late=late.format(a=actor_name, k="{k}", t="{t}"),
                none=none.format(a=actor_name),
            )
        lines.append(line)
    return lines


def _accessibility(world: _World, delta: Delta, level: int) -> list[str]:
    return _actor_fact_lines(
        world,
        delta,
        level,
        world.after.facts_referenced_by(world.event),
        verb="age com base em",
        keep=(
            "Para manter a ação, ela acontece quando {a} já sabe disso, ou é de "
            "quem já sabe; senão, a ação é outra, que não dependa disso."
        ),
        hunch=(
            "Se o que move {a} é só um palpite, a ação diz isso (desconfia, "
            "supõe) em vez de agir como quem sabe."
        ),
        discovery=(
            "Se {a} descobre isso agora, a descoberta é um fato novo, de mesmo "
            "conteúdo, que a própria ação introduz; senão, a ação é outra, que "
            "não dependa disso."
        ),
        later="situar a ação em t={t} ou depois, quando {a} já sabe.",
        other=(
            "{k} já sabe disso nesse instante; a ação pode ser de {k}, ou o evento "
            "passa a ser {k} contando isso a {a}, que age depois."
        ),
        late=(
            "nesse instante ninguém sabe disso ainda; {k} sabe a partir de t={t}, "
            "então a ação pode ser de {k}, em t={t} ou depois."
        ),
        none="a ação mostra {a} descobrindo isso, como fato novo que ela mesma introduz.",
    )


def _disclosure(world: _World, delta: Delta, level: int) -> list[str]:
    return _actor_fact_lines(
        world,
        delta,
        level,
        world.after.facts_disclosed_by(world.event),
        verb="conta",
        keep=(
            "Para manter a revelação, ela acontece quando {a} já sabe disso, ou "
            "é feita por quem já sabe; senão, a ação é outra, em que {a} não "
            "conta isso."
        ),
        hunch=(
            "Se {a} só desconfia, a fala diz isso como suspeita, não como fato "
            "que {a} conhece."
        ),
        discovery=(
            "Se {a} descobre isso agora e conta, a descoberta é um fato novo, de "
            "mesmo conteúdo, que a própria ação introduz; senão, a ação é outra, "
            "em que {a} não conta isso."
        ),
        later="situar a revelação em t={t} ou depois, quando {a} já sabe.",
        other="{k} já sabe disso nesse instante; quem conta pode ser {k}.",
        late=(
            "nesse instante ninguém sabe disso ainda; {k} sabe a partir de t={t}, "
            "então quem conta pode ser {k}, em t={t} ou depois."
        ),
        none="a ação mostra {a} descobrindo isso e contando, como fato novo que ela introduz.",
    )


def _basis_ids(change: RelationalChange, refs: dict[str, UUID]) -> list[UUID]:
    return [refs[b] if isinstance(b, str) else b for b in change.basis_facts]


def _coupling(world: _World, delta: Delta, level: int) -> list[str]:
    """
    Acoplamento: o sujeito é a ORIGEM da mudança (não necessariamente o ator) e o
    instante é o da TRANSIÇÃO (retroativa fica no passado). O alvo não é
    verificado, então a mensagem nunca fala do que o alvo sabe. Sem saída de troca
    de sujeito: a origem é quem muda de posição.
    """
    lines = []
    for change in delta.relational_changes:
        source = change.source_id
        at = change.time_index
        source_name = world.registry.get_by_id(source).name
        target_name = world.registry.get_by_id(change.target_id).name
        known = world.after.knowledge_at(source, at)
        for fact in _basis_ids(change, world.refs):
            if fact in known:
                continue
            line = (
                f"- A mudança de {source_name} para «{change.relation_type}» em "
                f"relação a {target_name}, em t={at}, se apoia em "
                f"«{world.name(fact)}», mas em t={at} {source_name} ainda não sabia "
                "disso."
            )
            if at != delta.time_index:
                line += f" O instante que vale é o da mudança, t={at}, não o do evento."
            knowers = world.knowers(fact)
            if level >= 2:
                line += _knowers_text(knowers)
                line += (
                    f" Para manter essa base, a mudança é datada de quando "
                    f"{source_name} já sabe disso, ou vem depois de alguém contar "
                    f"isso a {source_name}."
                )
                line += (
                    f" Se {source_name} muda de posição por palpite, a mudança não "
                    "se apoia em fato nenhum, e a ação mostra isso como impressão, "
                    "não como certeza."
                )
            if level >= 3:
                line += _direct(
                    knowers,
                    source,
                    at,
                    later=f"datar a mudança de t={{t}} ou depois, quando {source_name} já sabe.",
                    other=(
                        f"{{k}} já sabe disso nesse instante; o evento pode ser {{k}} "
                        f"contando isso a {source_name}, e a mudança vem depois."
                    ),
                    late=(
                        f"nesse instante ninguém sabe disso ainda; {{k}} sabe a partir "
                        f"de t={{t}}, então a mudança só se apoia nisso depois de {{k}} "
                        f"contar a {source_name}."
                    ),
                    none=(
                        f"enquanto ninguém sabe disso, {source_name} só pode mudar "
                        "de posição por impressão, não com base nesse fato."
                    ),
                    last=change.target_id,
                )
            lines.append(line)
    return lines


# -- Causal, relacional temporal, eixo e gate CHARACTER ---------------------
#
# Nenhuma destas classes tem declaração cuja retirada esconda o problema:
# corrigir uma ordem, um instante ou um eixo resolve uma contradição. Mesmo
# esqueleto de níveis da família epistêmica (problema; + o que o estado mostra e as
# saídas; + "O mais direto"), sem nome de campo nem verbo de retirada.


def _citable_before(world: _World, at: int, *, inclusive: bool) -> bool:
    """Há evento que o gerador pode citar (gênese fora) com `time_index` antes
    de `at` (ou até `at`)? Decide só se a saída "outra causa" existe."""
    for event in world.before.events():
        if event == world.genesis:
            continue
        t = world.before.time_index_of(event)
        if t is not None and (t <= at if inclusive else t < at):
            return True
    return False


def _causal_order(world: _World, delta: Delta, level: int) -> list[str]:
    """
    Um item por antecedente com `time_index` >= o do evento (a regra é estrita).
    Antecedente é sempre evento já gerado (`CausalLink`).
    """
    t = delta.time_index
    lines = []
    for link in delta.causal_links:
        cause = link.from_event
        tc = world.before.time_index_of(cause)
        if tc is None or tc < t:
            continue
        action = world.before.action_of(cause)
        when = (
            f"no mesmo instante, t={t}"
            if tc == t
            else f"em t={tc}, depois deste evento (t={t})"
        )
        line = (
            f"- O evento decorre de «{action}», que acontece {when}: a causa vem "
            "antes do que ela produz."
        )
        if level >= 2:
            line += (
                f" Se o evento vem depois de «{action}», ele fica em t={tc + 1} ou "
                f"mais; se vem antes, a causa é outro evento, anterior a t={t}."
            )
        if level >= 3:
            # nunca nomeia UM evento como causa: a ordem é verificável, o sentido
            # não, e uma causa arbitrária que o modelo copiasse passaria pelo
            # validador (a recusa some, a coerência piora em silêncio)
            if tc > t and _citable_before(world, t, inclusive=False):
                direct = (
                    f"a causa é, entre os «Eventos anteriores» a t={t}, o que de fato "
                    "leva a este."
                )
            else:
                direct = f"situar o evento em t={tc + 1} ou depois."
            line += " O mais direto: " + direct
        lines.append(line)
    return lines


def _ref(value: UUID | str, refs: dict[str, UUID]) -> UUID:
    return refs[value] if isinstance(value, str) else value


def _relational_order(world: _World, delta: Delta, level: int) -> list[str]:
    """Um item por mudança do delta datada ANTES da sua causa. O caso comum é
    a retroativa com a causa no próprio evento, que só a revela: a regra do
    DELTA_PROMPT é a causa ser o evento passado em que a relação começou."""
    lines = []
    for change in delta.relational_changes:
        cause = _ref(change.reason_event, world.refs)
        tc = world.after.time_index_of(cause)
        at = change.time_index
        if tc is None or at >= tc:
            continue
        own = cause == world.event
        source = world.registry.get_by_id(change.source_id).name
        target = world.registry.get_by_id(change.target_id).name
        cause_text = (
            f"este evento, em t={tc}" if own else f"«{world.before.action_of(cause)}», em t={tc}"
        )
        line = (
            f"- A mudança de {source} para «{change.relation_type}» em relação a "
            f"{target} está datada de t={at}, mas a causa dela é {cause_text}: a "
            "mudança não vem antes da causa."
        )
        if level >= 2:
            line += (
                f" Se a relação começou em t={at}, a causa é o evento passado em que "
                f"ela começou, e este só a revela; se começa agora, ela é datada de "
                f"t={tc}."
            )
        if level >= 3:
            # mesma razão do causal: aponta a seção, não um evento
            if _citable_before(world, at, inclusive=True):
                direct = (
                    f"se a relação vem de antes, a causa é, entre os «Eventos "
                    f"anteriores» até t={at}, aquele em que ela começou; se começa "
                    f"agora, datar a mudança de t={tc}."
                )
            else:
                direct = f"datar a mudança de t={tc}."
            line += " O mais direto: " + direct
        lines.append(line)
    return lines


def _axis_conflicts(world: _World) -> list[tuple]:
    """
    (origem, alvo, eixo, instante, primeiro estado, se o primeiro já estava no
    mundo, estado em conflito), na mesma regra de balde de
    `check_relational_axis_consistency` (o primeiro estado de cada (par, eixo,
    instante) fica; cada estado diferente dele é um conflito). O mundo
    anterior foi aceito, então todo conflito envolve uma mudança deste delta.
    """
    first: dict[tuple, tuple[str, bool]] = {}
    found = []
    for u, v, key, data in world.after.graph.edges(keys=True, data=True):
        if data.get("layer") != LayerType.RELATIONAL:
            continue
        axis, at = data.get("axis"), data.get("time_index")
        if axis is None or at is None:
            continue
        slot = (u, v, axis, at)
        relation = data.get("relation_type")
        if slot not in first:
            first[slot] = (relation, world.before.graph.has_edge(u, v, key))
        elif first[slot][0] != relation:
            found.append((*slot, *first[slot], relation))
    return found


def _axis(world: _World, delta: Delta, level: int) -> list[str]:
    lines = []
    for u, v, axis, at, held, held_before, other in _axis_conflicts(world):
        source = world.registry.get_by_id(u).name
        target = world.registry.get_by_id(v).name
        if held_before:
            # o gerador só vê o corte relacional mais recente:
            # aqui a mensagem é a única fonte de que esse estado existia
            line = (
                f"- Em t={at}, {source} já é «{held}» em relação a {target}, no eixo "
                f"{axis}, e a mudança declara também «{other}» no mesmo instante: "
                "nesse eixo vale um estado por vez."
            )
            more = (
                f" Se {source} passa de «{held}» a «{other}», a mudança fica num "
                f"instante depois de t={at}."
            )
            direct = f"datar a mudança de t={at + 1} ou depois."
        else:
            line = (
                f"- {source} fica ao mesmo tempo «{held}» e «{other}» em relação a "
                f"{target} em t={at}, no eixo {axis}: nesse eixo vale um estado por vez."
            )
            more = (
                f" Se {source} passa de um a outro, as mudanças ficam em instantes "
                "diferentes, na ordem em que acontecem; se é ambivalência, ela fica "
                "na ação, não em dois estados."
            )
            direct = f"escolher o estado que vale em t={at}."
        if level >= 2:
            line += more
        if level >= 3:
            line += " O mais direto: " + direct
        lines.append(line)
    return lines


def _non_character_knower(world: _World, delta: Delta, level: int) -> list[str]:
    """
    Um item por entidade NON_CHARACTER que passa a ter agente (a regra conta um por
    AgentNode). Testemunha não personagem, ou ator não personagem de evento que
    traz fato novo: o ator é testemunha implícita do que introduz. Sair de quem
    presencia É a correção certa: nunca há o que esconder, porque um não
    personagem não pode saber.
    """
    lines = []
    for record in world.registry:
        # o mundo anterior foi aceito: todo agente não personagem é deste delta
        if record.entity_type != EntityType.NON_CHARACTER:
            continue
        if world.after.find_agent_node(record.id) is None:
            continue
        name = record.name
        if record.id == delta.actor_id:
            line = (
                f"- «{name}» não é um personagem e não pode ficar sabendo de nada, mas "
                f"o evento é de «{name}» e traz algo novo, que quem age passa a saber."
            )
            more = (
                " Um objeto ou um lugar pode ser assunto do que se descobre, não quem "
                "descobre; o que acontece com ele é ação de um personagem."
            )
            direct = f"a ação passa a ser de um personagem, e «{name}» fica como assunto."
        else:
            line = (
                f"- «{name}» não é um personagem e não pode ficar sabendo de nada, mas "
                "aparece entre quem presencia o evento."
            )
            more = (
                " Quem presencia é quem percebe; um objeto ou um lugar entra no que se "
                "sabe como assunto, não como quem sabe."
            )
            direct = f"«{name}» fica fora de quem presencia o evento."
        if level >= 2:
            line += more
        if level >= 3:
            line += " O mais direto: " + direct
        lines.append(line)
    return lines


_RENDERERS: dict[InvariantType, Callable[[_World, Delta, int], list[str]]] = {
    InvariantType.EPISTEMIC_ACCESSIBILITY: _accessibility,
    InvariantType.EPISTEMIC_DISCLOSURE_SOURCE: _disclosure,
    InvariantType.RELATIONAL_EPISTEMIC_COUPLING: _coupling,
    InvariantType.CAUSAL_TEMPORAL_ORDER: _causal_order,
    InvariantType.RELATIONAL_TEMPORAL_ORDER: _relational_order,
    InvariantType.RELATIONAL_AXIS_CONSISTENCY: _axis,
    InvariantType.EPISTEMIC_AGENT_IS_CHARACTER: _non_character_knower,
}


def _construction_lines(
    error: ConstructionError, delta: Delta, names: Names, level: int
) -> list[str]:
    """
    Uma linha: em qual campo do delta está o id que não vale e o que há de errado
    com ele, sem nunca citar o id.

    Id que EXISTE com outro tipo tem nome ("«X» é um evento, não um fato"); id que
    não existe não tem, e a linha diz só o campo (a causa mais comum é UUID copiado
    com caracteres trocados). Nível 2 acrescenta a seção do estado onde estão os
    ids do tipo exigido; nível 3, a instrução de copiar o id sem alterar nada. Quem
    não é do delta do modelo levanta `FeedbackError`.
    """
    match = _GUARD.match(error.reason)
    operand = _OPERAND.get((type(error.op), match["role"])) if match else None
    if match is None or operand is None:
        raise FeedbackError(
            f"falha de construção que não vem do delta do modelo: "
            f"{type(error.op).__name__}: {error.reason}"
        )
    field, required = operand
    return [_id_line(field, required, UUID(match["id"]), names, level)]


def _id_line(field: str, required: NodeKind, node_id: UUID, names: Names, level: int) -> str:
    """
    Linha de id que não vale num campo, compartilhada pelo `ConstructionError` e
    pela referência solta.
    """
    actual = names.kind_of(node_id)
    if actual is None:
        line = f"- Em {field}, um dos ids citados não consta no estado."
    else:
        name = names.of(node_id)
        subject = f"«{name}»" if name is not None else "um dos ids citados"
        line = f"- Em {field}, {subject} é {_AS_NOUN[actual]}, não {_AS_NOUN[required]}."

    if level >= 2:
        line += f" Os ids citáveis aqui estão na seção «{_SECTION[required]}» do estado."
    if level >= 3:
        line += " Copie o id exatamente como aparece nessa seção, sem alterar nenhum caractere."
    return line


# -- Referência solta ----------------------------------------------------------

# `location_id` (a conversão o ignora) e `witnesses` em evento sem fato
# introduzido ou revelado (a propagação não gera op) são campos de entidade que
# nenhuma op lê: id fora do elenco neles passa pelo validador com o grafo válido e
# só estoura no contexto da prosa, depois do commit. Os demais campos de entidade
# já são guardados pelo grafo.


def dangling_references(delta: Delta, registry: EntityRegistry) -> tuple[str, ...]:
    """Campos soltos (`location_id`, `witnesses`) que citam entidade fora do
    elenco, nessa ordem. Vazio = o delta pode seguir para o validador."""
    fields = []
    if delta.location_id is not None and registry.get_by_id(delta.location_id) is None:
        fields.append("location_id")
    if any(registry.get_by_id(w) is None for w in delta.witnesses):
        fields.append("witnesses")
    return tuple(fields)


def reference_feedback(
    delta: Delta, graph: NarraeGraph, registry: EntityRegistry, attempt: int
) -> str:
    """
    Mensagem que segue a tentativa `attempt` recusada por `dangling_references`:
    o mesmo cabeçalho e a mesma linha do `ConstructionError` (um id por linha,
    sem citá-lo, com nome quando o id existe com outro tipo), escalada pelo
    mesmo nível. Levanta `ValueError` se não houver referência solta.
    """
    level = escalation_level(attempt)
    names = Names(graph, registry)
    cited = [] if delta.location_id is None else [("location_id", delta.location_id)]
    cited += [("witnesses", w) for w in delta.witnesses]
    lines: list[str] = []
    for field, node_id in cited:
        if registry.get_by_id(node_id) is None:
            line = _id_line(field, NodeKind.ENTITY, node_id, names, level)
            if line not in lines:
                lines.append(line)
    if not lines:
        raise ValueError("reference_feedback chamado sem referência solta")
    return "\n".join([_header(delta, names), *lines])
