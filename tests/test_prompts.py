"""Testes dos três prompts: `PROSE_PROMPT`, `BOOTSTRAP_PROMPT`
e o guia de relações compartilhado, `DELTA_PROMPT` e
`compose_delta_prompt`. Só a ESTRUTURA do texto: o prompt é
mitigação, não verificação, e nenhum teste aqui confere que o modelo
obedece. O efeito de cada instrução só aparece na geração com o LLM real. O que os
testes protegem é o contrato do template:

- `{context}` é o ÚNICO placeholder e o bloco entra literal, no fim;
- o template não traz UUID nem nome de campo do `Delta` (os dois vazamentos
  que `generate_prosa` já fecha por construção; o template não pode
  reabri-los);
- cada instrução decidida está presente (apagar uma por engano
  derruba o teste);
- as citações que o prompt faz do bloco batem com o que o `_render` emite
  (se o renderizador mudar um cabeçalho, o prompt passa a citar o que não
  existe).
"""

import re
import string

import pytest

from src.context import (
    Asymmetry,
    EnrichedContext,
    RelationTransition,
    compose_world_state,
)
from src.graph import CausalEdgeType, RelationAxis
from src.llm.prompts._shared import (
    AXIS_DESCRIPTION,
    RELATION_GUIDE,
    RELATION_TYPE_EXAMPLES,
)
from src.llm.prompts.bootstrap import BOOTSTRAP_PROMPT
from src.llm.prompts.delta import DELTA_PROMPT, EDGE_TYPE_MEANING
from src.llm.prompts.prosa import PREVIOUS_HEADER, PROSE_PROMPT, render_previous
from src.loop import (
    CONTINUITY_WINDOW,
    compose_delta_prompt,
    generate_prosa,
    run_bootstrap,
)
from src.registry import EntityType
from src.schemas import (
    AGENT_LABEL_PREFIX,
    BOOTSTRAP_EVENT_LABEL,
    EVENT_LABEL,
    Bootstrap,
    BootstrapEntity,
    BootstrapFact,
    BootstrapRelation,
    CausalLink,
    Delta,
    FactSpec,
    RelationalChange,
)
from tests.narrative_fixtures import load_all, replay

AXIS = next(iter(RelationAxis))

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _context() -> EnrichedContext:
    """Contexto com tudo o que o prompt cita do bloco: base da ação,
    transição agora, transição retroativa e assimetria."""
    return EnrichedContext(
        actor="Ana",
        action="exige que Bruno devolva o dinheiro",
        targets=("Bruno",),
        facts_referenced=("A carta registra o desvio",),
        transitions=(
            RelationTransition(
                source="Ana",
                target="Bruno",
                axis=AXIS,
                before="allied_with",
                after="rival_of",
                retroactive=False,
            ),
            RelationTransition(
                source="Bruno",
                target="Ana",
                axis=AXIS,
                before=None,
                after="allied_with",
                retroactive=True,
            ),
        ),
        asymmetries=(Asymmetry(fact="O desvio", aware=("Bruno",), unaware=("Ana",)),),
    )


# -- Estrutura do template --------------------------------------------------


def test_previous_and_context_are_the_only_placeholders():
    # `{previous}` (janela) antes de `{context}`, que segue o último trecho
    fields = [name for _, name, _, _ in string.Formatter().parse(PROSE_PROMPT) if name is not None]
    assert fields == ["previous", "context"]


def test_format_inserts_block_verbatim_and_last():
    # chaves e `%` dentro do bloco não podem ser reinterpretadas
    block = "Ação de Ana: abre {a_porta} com 100% de força."
    prompt = PROSE_PROMPT.format(previous="", context=block)
    assert prompt.endswith(block)
    assert prompt.count(block) == 1


def test_template_has_no_uuid_nor_delta_field_names():
    assert _UUID.search(PROSE_PROMPT) is None
    for name in Delta.model_fields:
        assert re.search(rf"\b{re.escape(name)}\b", PROSE_PROMPT) is None, name


# -- Instruções decididas --------------------------------------------

_INSTRUCTIONS = {
    "idioma": "português do Brasil",
    "pessoa e tempo": "terceira pessoa e no pretérito",
    "unidade curta": "unidade narrativa curta",
    "extensão alvo (4.6)": "um parágrafo de quatro a seis frases",
    "sem preâmbulo": "sem preâmbulo",
    "sem markdown": "sem markdown",
    "sem aspas": "sem aspas",
    "bloco não é texto a copiar": "não repita os cabeçalhos",
    "1 precedência da ação": "ALÉM do que a própria ação já implica",
    "2 base não é revelada": "nem o revela a quem não sabe",
    "2 diálogo direto (4.6)": "mostre a fala em discurso direto, com travessão",
    "2 fala não acrescenta fato (4.6)": "a fala não acrescenta fato",
    "aspas só em volta da resposta (4.6)": "diálogos usam travessão",
    "3 base ausente não se inventa": "não invente uma",
    "4 ausência não é informação": "não se afirma nem se nega",
    "4 sem personagem novo": "não crie personagem nomeado novo",
    "4 ornamento permitido": "Detalhes de ambiente",
    "4 relação sem intensidade (4.6)": "sem intensidade nem duração a mais",
    "4 sem atributo pessoal novo (4.6)": "não atribua idade, aparência ou passado",
    "5 rótulo de relação": "nunca copie o rótulo",
    "5 retroativa é descoberta": "descoberta de algo que já existia",
    "6 antecedente não se renarra": "não o reconte",
    "6 flashback": "flashback",
    "6 continuidade, não matéria nova (4.7)": "continuidade, não matéria nova",
    "6 texto anterior não é fato (4.7)": "não os trate como fatos",
    "6 contexto vale no conflito (4.7)": "vale se houver conflito",
}


@pytest.mark.parametrize("phrase", _INSTRUCTIONS.values(), ids=_INSTRUCTIONS.keys())
def test_template_carries_each_decided_instruction(phrase):
    assert phrase in PROSE_PROMPT


# -- O prompt cita o bloco: as citações têm de existir no renderizador ------

_QUOTED_FROM_BLOCK = ("Quem sabe o quê", "passa de", "revela-se que, antes, já")


@pytest.mark.parametrize("marker", _QUOTED_FROM_BLOCK)
def test_quoted_block_markers_exist_in_render_and_in_prompt(marker):
    assert marker in PROSE_PROMPT
    assert marker in _context().to_prose_prompt()


def test_base_of_action_section_exists_in_render():
    # a regra 2 fala da seção "o que X já sabia e motiva a ação"
    assert "já sabia e motiva a ação" in _context().to_prose_prompt()
    assert "já sabia e motiva a ação" in PROSE_PROMPT


# -- Fiação: o que `generate_prosa` manda ao modelo -------------------------


def test_generate_prosa_sends_template_with_rendered_block(monkeypatch):
    sent = []

    def fake_call_llm(prompt, response_schema=None, *, client=None, model=None):
        sent.append(prompt)
        return "prosa"

    monkeypatch.setattr("src.loop.call_llm", fake_call_llm)
    context = _context()

    assert generate_prosa(context) == "prosa"

    (prompt,) = sent
    assert prompt == PROSE_PROMPT.format(previous="", context=context.to_prose_prompt())


# -- Janela de continuidade --------------------------------------------


def test_continuity_window_is_three():
    assert CONTINUITY_WINDOW == 3


def test_render_previous_empty_is_empty_string():
    # primeiro evento: sem bloco, sem cabeçalho, sem linha em branco sobrando
    assert render_previous(()) == ""
    assert render_previous([]) == ""


def test_render_previous_keeps_order_verbatim_and_unnumbered():
    texts = ["Primeira {prosa} com 100%.", "Segunda.", "Terceira."]
    block = render_previous(texts)

    assert block.startswith(PREVIOUS_HEADER + "\n")
    assert block.endswith("\n\n")
    assert [block.index(t) for t in texts] == sorted(block.index(t) for t in texts)
    assert all(t in block for t in texts)
    # número convida a citar "o evento 2"
    assert re.search(r"(?m)^\s*\d+[.)]", block) is None


def test_render_previous_inside_prompt_survives_format():
    # chaves e `%` na prosa anterior não são reinterpretadas
    block = render_previous(["Ele abriu {a_porta} com 100% de força."])
    prompt = PROSE_PROMPT.format(previous=block, context="Ação de Ana: age.")
    assert "{a_porta}" in prompt and "100%" in prompt
    assert prompt.index(PREVIOUS_HEADER) < prompt.index("Contexto do evento:")
    assert prompt.endswith("Ação de Ana: age.")


def _capture_prompt(monkeypatch):
    sent = []

    def fake_call_llm(prompt, response_schema=None, *, client=None, model=None):
        sent.append(prompt)
        return "prosa"

    monkeypatch.setattr("src.loop.call_llm", fake_call_llm)
    return sent


def test_generate_prosa_keeps_only_the_last_window_in_generation_order(monkeypatch):
    sent = _capture_prompt(monkeypatch)
    history = [f"prosa-{i}" for i in range(5)]

    generate_prosa(_context(), history)

    (prompt,) = sent
    assert "prosa-0" not in prompt and "prosa-1" not in prompt
    kept = [f"prosa-{i}" for i in range(5 - CONTINUITY_WINDOW, 5)]
    assert all(t in prompt for t in kept)
    assert [prompt.index(t) for t in kept] == sorted(prompt.index(t) for t in kept)


def test_generate_prosa_with_shorter_history_sends_all_of_it(monkeypatch):
    sent = _capture_prompt(monkeypatch)

    generate_prosa(_context(), ["só uma"])

    (prompt,) = sent
    assert "só uma" in prompt and PREVIOUS_HEADER in prompt


def test_generate_prosa_without_history_has_no_trace_of_the_block(monkeypatch):
    sent = _capture_prompt(monkeypatch)
    context = _context()

    generate_prosa(context)
    generate_prosa(context, ())

    assert sent[0] == sent[1] == PROSE_PROMPT.format(previous="", context=context.to_prose_prompt())
    assert PREVIOUS_HEADER not in sent[0]
    assert "\n\n\n" not in sent[0]


def test_generate_prosa_puts_previous_before_context_and_context_last(monkeypatch):
    sent = _capture_prompt(monkeypatch)
    context = _context()

    generate_prosa(context, ["texto anterior"])

    (prompt,) = sent
    assert prompt.index("texto anterior") < prompt.index("Contexto do evento:")
    assert prompt.endswith(context.to_prose_prompt())


def test_enriched_context_has_no_prose_field():
    # o contexto é função do grafo e do delta: texto do LLM não é estado
    names = set(EnrichedContext.model_fields)
    assert not {n for n in names if "prose" in n or "prosa" in n or "previous" in n}


# ===========================================================================
# guia de relações compartilhado e BOOTSTRAP_PROMPT
# ===========================================================================

# -- Guia de relações (compartilhado com o prompt do delta) ---------


def test_every_axis_has_a_description_and_an_examples_entry():
    # eixo novo no enum sem entrada aqui falha: o guia nunca fica pela metade
    assert set(AXIS_DESCRIPTION) == set(RelationAxis) == set(RELATION_TYPE_EXAMPLES)


def test_examples_are_english_snake_case_and_belong_to_one_axis():
    snake = re.compile(r"^[a-z]+(_[a-z]+)*$")
    every = [t for types in RELATION_TYPE_EXAMPLES.values() for t in types]
    assert all(snake.match(t) for t in every)
    assert len(every) == len(set(every))  # um tipo, um eixo


def test_guide_lists_every_axis_and_every_example():
    for axis, types in RELATION_TYPE_EXAMPLES.items():
        assert axis.value in RELATION_GUIDE
        for relation_type in types:
            assert relation_type in RELATION_GUIDE


def test_guide_says_examples_are_not_a_closed_vocabulary():
    # decisão: `relation_type` livre dentro do eixo. A lista é
    # sugestão; se este texto sumir, ela vira vocabulário fechado sem decisão.
    assert "não é uma lista fechada" in RELATION_GUIDE
    assert "use outro" in RELATION_GUIDE
    assert "um só estado de cada vez" in RELATION_GUIDE  # exclusão por eixo
    assert "{" not in RELATION_GUIDE and "}" not in RELATION_GUIDE


def test_relation_type_outside_the_examples_is_accepted_by_the_validator():
    # o lado do código da mesma decisão: nada rejeita tipo fora dos exemplos
    bootstrap = Bootstrap(
        entities=[
            BootstrapEntity(name="Ana", entity_type=EntityType.CHARACTER),
            BootstrapEntity(name="Bruno", entity_type=EntityType.CHARACTER),
        ],
        relations=[
            BootstrapRelation(
                source="Ana", target="Bruno", relation_type="godmother_of", axis=AXIS
            )
        ],
    )
    assert "godmother_of" not in RELATION_GUIDE
    run_bootstrap(bootstrap)  # BootstrapRejected se o validador rejeitasse


# -- Template do bootstrap --------------------------------------------------


def test_bootstrap_premise_is_the_only_placeholder():
    fields = [
        name for _, name, _, _ in string.Formatter().parse(BOOTSTRAP_PROMPT) if name is not None
    ]
    assert fields == ["premise"]


def test_bootstrap_format_inserts_premise_verbatim_once():
    premise = "Ana abre {a_porta} com 100% de força."
    prompt = BOOTSTRAP_PROMPT.format(premise=premise)
    assert prompt.count(premise) == 1
    assert RELATION_GUIDE in prompt


def test_bootstrap_template_has_no_uuid_nor_reserved_label():
    assert _UUID.search(BOOTSTRAP_PROMPT) is None
    # o evento de gênese nasce de `bootstrap_to_ops`, o modelo não o declara
    assert re.search(rf"\b{BOOTSTRAP_EVENT_LABEL}\b", BOOTSTRAP_PROMPT) is None


@pytest.mark.parametrize(
    "model",
    [Bootstrap, BootstrapEntity, BootstrapFact, BootstrapRelation],
    ids=lambda m: m.__name__,
)
def test_bootstrap_prompt_names_every_schema_field(model):
    # renomear campo do schema sem atualizar o prompt derruba este teste
    for name in model.model_fields:
        assert f"`{name}`" in BOOTSTRAP_PROMPT, name


_BOOTSTRAP_INSTRUCTIONS = {
    "estado, não enredo": "não é uma jogada da trama",
    "elenco fechado": "O elenco é FECHADO",
    "elenco inclui lugares e objetos": "lugares, objetos e organizações",
    "nome citado com a mesma grafia": "repete o nome exatamente",
    "só character sabe": "Só um `character` pode saber algo",
    "fato verdadeiro": "VERDADEIRO",
    "primeira ordem": "nunca o que alguém sabe",
    "ao menos um conhecedor": "ao menos um conhecedor",
    "about não é known_by": "e não quem o conhece",
    "direção da relação": "não é inferida na direção oposta",
    "simétrica = duas entradas": "escreva as duas",
    "grupo é non_character (4.6)": "mesmo quando a premissa diz que agem",
    "premissa curta, estado curto (4.6)": "Premissa curta pede estado curto",
    "relação inicial só a implicada (4.6)": "sem isso o par começa neutro",
}


@pytest.mark.parametrize(
    "phrase", _BOOTSTRAP_INSTRUCTIONS.values(), ids=_BOOTSTRAP_INSTRUCTIONS.keys()
)
def test_bootstrap_template_carries_each_decided_instruction(phrase):
    assert phrase in BOOTSTRAP_PROMPT


def test_fact_without_knower_is_still_valid_state():
    # decisão de projeto: "um conhecedor por fato" é só de PROMPT. O schema e o
    # validador seguem aceitando fato que ninguém sabe.
    bootstrap = Bootstrap(
        entities=[BootstrapEntity(name="Ana", entity_type=EntityType.CHARACTER)],
        facts=[BootstrapFact(id="f1", content="O cofre está vazio", known_by=[])],
    )
    run_bootstrap(bootstrap)


# ===========================================================================
# DELTA_PROMPT e compose_delta_prompt
# ===========================================================================


def _world_n09_after_e3():
    """Estado com as quatro seções preenchidas: elenco com personagem e
    objeto, eventos, fatos com "desde t=", relações."""
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    result = replay(fixture, until="e3")
    return result.graph, result.registry, result.refs["e0"]


# -- Estrutura do template --------------------------------------------------


def test_delta_placeholders_are_premise_then_state():
    fields = [
        name for _, name, _, _ in string.Formatter().parse(DELTA_PROMPT) if name is not None
    ]
    assert fields == ["premise", "state"]


def test_delta_format_inserts_both_verbatim_once():
    premise = "Premissa com {chaves} e 100%."
    state = "Elenco:\n- [x] Ana {personagem}"
    prompt = DELTA_PROMPT.format(premise=premise, state=state)
    assert prompt.count(premise) == 1 and prompt.count(state) == 1
    assert prompt.index(premise) < prompt.index(state)
    assert RELATION_GUIDE in prompt


def test_delta_template_has_no_uuid():
    assert _UUID.search(DELTA_PROMPT) is None


@pytest.mark.parametrize(
    "model",
    [Delta, FactSpec, CausalLink, RelationalChange],
    ids=lambda m: m.__name__,
)
def test_delta_prompt_names_every_schema_field(model):
    # o prompt é quem ensina o schema (o bloco de estado não tem nome de
    # campo): campo novo ou renomeado sem o prompt derruba isto
    for name in model.model_fields:
        assert f"`{name}`" in DELTA_PROMPT, name


def test_delta_prompt_teaches_the_real_reserved_labels():
    # os rótulos vêm das constantes do código, não de texto copiado
    assert f'não pode ser "{EVENT_LABEL}"' in DELTA_PROMPT  # FactSpec.id
    assert f'começar com "{AGENT_LABEL_PREFIX}"' in DELTA_PROMPT  # FactSpec.id
    assert f'"{EVENT_LABEL}" (este evento)' in DELTA_PROMPT  # reason_event


def test_every_causal_edge_type_is_explained():
    assert set(EDGE_TYPE_MEANING) == set(CausalEdgeType)
    for edge in CausalEdgeType:
        assert f"{edge.value}: {EDGE_TYPE_MEANING[edge]}" in DELTA_PROMPT


_DELTA_INSTRUCTIONS_PINNED = {
    "mundo fechado, sem id inventado": "nenhum id pode ser inventado",
    "tempo da história": "tempo da história, não da ordem",
    "ator é personagem": "uma entidade marcada como personagem",
    "action concreta": "não uma descrição genérica",
    "action com nomes": "com os nomes do Elenco",
    "alvo não basta para saber": "Ser alvo não basta",
    "alvo ausente não fica sabendo (4.6)": "ele não fica sabendo",
    "fim de relação (4.6)": "o par deixa de ter estado naquele eixo",
    "location nulo fora do elenco": "null se o lugar não está no Elenco",
    "time_index normal": "instante mais recente mais um",
    "flashback": "flashback",
    "antecedente estritamente anterior": "estritamente menor",
    "primeira ordem": "nunca de quem sabe o quê",
    "revelar exige saber": "O ator só revela o que ele mesmo já sabe",
    "base não revela": "Usar um fato não o revela",
    "base completa": "Declare toda a base",
    "base: verificar pressupostos (4.6)": "cite o fato de cada pressuposto",
    "sem o fato, não age (4.6)": "ele não pode agir sobre ele",
    "testemunha é quem percebe (4.6)": "Quem está perto mas não percebe",
    "suspeita não é fato": "Suspeita não é fato",
    "descoberta é fato novo": "mesmo que um fato com esse conteúdo já esteja no estado",
    "fato que revela outro": "introduza as duas",
    "só mudança relacional": "Não declare o que já vigora",
    "simetria": "declare as duas direções",
    "precedência": "pressupõe outro",
    "retroativa: causa no passado": "nunca um evento posterior à mudança",
    "basis_facts da origem": "a origem (`source_id`) baseia a mudança",
    "palpite sem base": "Mudança por palpite ou impressão fica sem base",
    "alvo não verificado": "O alvo não precisa saber de nada",
}


@pytest.mark.parametrize(
    "phrase", _DELTA_INSTRUCTIONS_PINNED.values(), ids=_DELTA_INSTRUCTIONS_PINNED.keys()
)
def test_delta_template_carries_each_decided_instruction(phrase):
    assert phrase in DELTA_PROMPT


@pytest.mark.parametrize(
    "prompt",
    [DELTA_PROMPT, BOOTSTRAP_PROMPT, PROSE_PROMPT, RELATION_GUIDE],
    ids=["delta", "bootstrap", "prosa", "guia"],
)
def test_prompts_describe_the_world_not_the_checker(prompt):
    # decisão: regra como lógica do mundo, não como ameaça. Falar de
    # validação dá ao modelo incentivo a omitir a declaração (solidez intacta,
    # detecção do C3 menor).
    lowered = prompt.lower()
    for word in ("validador", "valida", "rejeit", "invariante", "verific"):
        assert word not in lowered, word


# -- O prompt cita o bloco de estado: as citações têm de existir lá -------

_QUOTED_FROM_STATE = (
    "Elenco",
    "Eventos anteriores",
    "Fatos estabelecidos",
    "desde t=",
    "personagem",
)


@pytest.mark.parametrize("marker", _QUOTED_FROM_STATE)
def test_quoted_state_markers_exist_in_render_and_in_prompt(marker):
    graph, registry, genesis = _world_n09_after_e3()
    block = compose_world_state(graph, registry, genesis).to_delta_prompt()
    assert marker in DELTA_PROMPT
    assert marker in block


# -- compose_delta_prompt ---------------------------------------------------


def test_compose_delta_prompt_is_template_plus_world_state():
    graph, registry, genesis = _world_n09_after_e3()
    block = compose_world_state(graph, registry, genesis).to_delta_prompt()

    prompt = compose_delta_prompt(graph, registry, genesis, "Uma estação em perigo.")

    assert prompt == DELTA_PROMPT.format(premise="Uma estação em perigo.", state=block)


def test_compose_delta_prompt_adds_no_id_beyond_the_state_block():
    # fechamento preservado na montagem: todo UUID do prompt final é
    # um id citável do bloco, cada um uma vez
    graph, registry, genesis = _world_n09_after_e3()
    block = compose_world_state(graph, registry, genesis).to_delta_prompt()

    prompt = compose_delta_prompt(graph, registry, genesis, "premissa")

    assert sorted(_UUID.findall(prompt)) == sorted(_UUID.findall(block))
    assert str(genesis) not in prompt  # gênese nunca exposta
