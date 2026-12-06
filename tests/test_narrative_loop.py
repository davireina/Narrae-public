"""Laço da narrativa inteira: `run_narrative` e `_run_one_event`; retry e
fallback do delta (`_attempt_delta`).

Sem rede: um cliente roteirizado (respostas em ordem) é embrulhado no
`RecordingClient` REAL com `on_call=log.on_call`, então `call_llm`, o gravador
e o `JsonlCallLog` rodam de verdade. Os ids do elenco são fixados
monkeypatchando `uuid4` do registry, para o roteiro poder citar o ator.

Invariantes de instrumento pinados:
    1. nenhuma chamada fora do log, cada uma no escopo certo;
    2. evento nunca duplicado — `committed` reflete se o evento está no grafo;
    3. ordem de geração = `NarrativeRecord.events` = histórico da janela.

Falha semântica do delta (recusa, formato, entidade fora do elenco)
gasta uma de 3 tentativas e nunca aborta (esgotadas, fallback); falha de
entrega tem orçamento próprio e, esgotada, aborta; defeito do sistema sobe
cru; a mensagem de retry vale só para a tentativa seguinte.
"""

from __future__ import annotations

import json
import re
from uuid import UUID, uuid4

import pytest

from src.context import ContextError
from src.feedback import FeedbackError
from src.graph import NodeKind
from src.llm import MODEL_ENV, REASONING_ENV, SERVICE_TIER_ENV, NarraeLLMError
from src.llm.recording import RecordingClient
from src.loop import (
    BOOTSTRAP_ATTEMPTS,
    CONTINUITY_WINDOW,
    DELIVERY_ATTEMPTS,
    DELIVERY_BACKOFF_S,
    DELTA_ATTEMPTS,
    BootstrapRejected,
    NarrativeAborted,
    run_narrative,
)
from src.runlog import CallLogError, JsonlCallLog, read_narrative, write_narrative

MODEL = "fornecedor/modelo-de-teste"
TOOL = "emit_structured_output"
ANA = UUID("00000000-0000-4000-8000-00000000000a")
BRUNO = UUID("00000000-0000-4000-8000-00000000000b")
PREMISE = "Ana e Bruno, irmãos, discutem a venda da casa da família."


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, MODEL)
    monkeypatch.delenv(SERVICE_TIER_ENV, raising=False)
    monkeypatch.delenv(REASONING_ENV, raising=False)
    fixed = iter([ANA, BRUNO])
    monkeypatch.setattr("src.registry.uuid4", lambda: next(fixed, None) or uuid4())


# -- dublê roteirizado ---------------------------------------------------------


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _tool(args: dict | str) -> _Obj:
    raw = args if isinstance(args, str) else json.dumps(args)
    call = _Obj(id="c1", function=_Obj(name=TOOL, arguments=raw))
    msg = _Obj(content=None, tool_calls=[call])
    return _Obj(choices=[_Obj(message=msg, finish_reason="tool_calls")])


def _text(content: str) -> _Obj:
    msg = _Obj(content=content, tool_calls=None)
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")])


class _Scripted:
    """Devolve as respostas em ordem; uma exceção no roteiro é levantada.
    Guarda o prompt de cada chamada."""

    def __init__(self, script: list):
        self._script = list(script)
        self.prompts: list[str] = []
        self.chat = _Obj(completions=_Obj(create=self._create))

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


BOOTSTRAP = {
    "entities": [
        {"name": "Ana", "entity_type": "character"},
        {"name": "Bruno", "entity_type": "character"},
    ],
    "facts": [],
    "relations": [],
}


def _delta(t: int, actor: UUID = ANA, **extra) -> dict:
    return {"actor_id": str(actor), "action": f"Ana fala com Bruno ({t})",
            "target_ids": [str(BRUNO)], "time_index": t, **extra}


def _happy_script(n: int) -> list:
    script: list = [_tool(BOOTSTRAP)]
    for t in range(1, n + 1):
        script += [_tool(_delta(t)), _text(f"PROSA-{t} Ana falou com Bruno.")]
    return script


def _run(tmp_path, script, n, **kw):
    kw.setdefault("sleep", lambda seconds: None)
    inner = _Scripted(script)
    log = JsonlCallLog(tmp_path / "calls.jsonl")
    client = RecordingClient(inner, on_call=log.on_call)
    try:
        record = run_narrative(
            PREMISE, n_events=n, narrative_id="t1", genre="drama", detail="curta",
            log=log, client=client, **kw,
        )
    finally:
        log.close()
    return record, inner, _lines(tmp_path)


def _lines(tmp_path) -> list[dict]:
    path = tmp_path / "calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# -- caminho feliz -------------------------------------------------------------


def test_happy_path_record_closes_and_round_trips(tmp_path):
    record, _, _ = _run(tmp_path, _happy_script(4), 4)

    assert record.condition == "C3"
    assert record.model == MODEL
    expected = [f"PROSA-{t} Ana falou com Bruno." for t in range(1, 5)]
    assert [e.prose for e in record.events] == expected

    write_narrative(tmp_path / "n.json", record)
    loaded = read_narrative(tmp_path / "n.json")
    assert loaded.record == record
    events = [n for n in loaded.graph.events() if n != record.genesis_event]
    assert set(events) == {e.event_id for e in record.events}


def test_every_call_is_logged_in_its_scope(tmp_path):
    n = 3
    _, inner, lines = _run(tmp_path, _happy_script(n), n)

    calls = [x for x in lines if x["type"] == "call"]
    assert len(calls) == len(inner.prompts) == 1 + 2 * n
    assert [(c["phase"], c["event_seq"]) for c in calls] == [("bootstrap", None)] + [
        (phase, seq) for seq in range(1, n + 1) for phase in ("delta", "prose")
    ]
    outcomes = [x for x in lines if x["type"] == "delta_outcome"]
    verdicts = [(o["event_seq"], o["accepted"]) for o in outcomes]
    assert verdicts == [(s, True) for s in range(1, n + 1)]
    assert all(o["phase"] == "delta" for o in outcomes)


def test_window_receives_generation_order_cut_at_N(tmp_path):
    n = CONTINUITY_WINDOW + 2
    _, inner, _ = _run(tmp_path, _happy_script(n), n)
    prose_prompts = inner.prompts[2::2]  # bootstrap, (delta, prosa)*
    assert len(prose_prompts) == n

    assert "PROSA-" not in prose_prompts[0]
    last = prose_prompts[-1]
    window = range(n - CONTINUITY_WINDOW, n)
    for t in window:
        assert f"PROSA-{t}" in last
    assert f"PROSA-{n - CONTINUITY_WINDOW - 1}" not in last
    positions = [last.index(f"PROSA-{t}") for t in window]
    assert positions == sorted(positions)


# -- condição C2 ---------------------------------------------------------

_LAYER_TERMS = re.compile(
    r"facts_|known_by|witnesses|basis_facts|\bsab(?:e|em|ido|er|ia)\b|conhec|testemunh"
    r"|Fatos estabelecidos|Quem sabe",
    re.IGNORECASE,
)
"""Mesmos termos da camada que `tests/test_condition_c2.py` pina nos prompts."""

BOOTSTRAP_C2 = {k: v for k, v in BOOTSTRAP.items() if k != "facts"}


def _change(t: int, rel: str, src: UUID = ANA, dst: UUID = BRUNO) -> dict:
    return {"source_id": str(src), "target_id": str(dst), "relation_type": rel,
            "axis": "affection", "time_index": t}


def _c2_script(n: int) -> list:
    script: list = [_tool(BOOTSTRAP_C2)]
    for t in range(1, n + 1):
        script += [_tool(_delta(t)), _text(f"PROSA-{t} Ana falou com Bruno.")]
    return script


def test_c1_has_no_event_loop(tmp_path):
    with pytest.raises(ValueError, match="run_baseline"):
        _run(tmp_path, _happy_script(1), 1, condition="C1")


def test_c2_runs_the_same_loop_without_the_epistemic_layer(tmp_path):
    """C2 grava como C2; nenhum prompt (bootstrap, delta, prosa) nem schema de
    ferramenta nomeia a camada; o grafo final não tem fato nem agente."""
    n = 3
    record, inner, lines = _run(tmp_path, _c2_script(n), n, condition="C2")

    assert record.condition == "C2"
    assert len(inner.prompts) == 1 + 2 * n
    for prompt in inner.prompts:
        assert _LAYER_TERMS.findall(prompt) == []
    for call in (x for x in lines if x["type"] == "call"):
        tools = json.dumps(call["request"].get("tools", []))
        assert not re.search(r"fact|witness|known|basis", tools)

    graph = record.load().graph
    kinds = {data["kind"] for _, data in graph.graph.nodes(data=True)}
    assert NodeKind.FACT not in kinds and NodeKind.AGENT not in kinds


def test_c2_ignores_epistemic_fields_the_model_sends_anyway(tmp_path):
    """Se o modelo inventar campos de C3 em C2, eles não entram: o `DeltaC2`
    não os tem, e a projeção os deixa vazios."""
    fact = {"id": "f_x", "content": "o cofre está vazio", "about_ids": []}
    script = [_tool(BOOTSTRAP_C2),
              _tool(_delta(1, facts_introduced=[fact], witnesses=[str(BRUNO)])),
              _text("PROSA-1")]
    record, _, _ = _run(tmp_path, script, 1, condition="C2")
    kinds = {data["kind"] for _, data in record.load().graph.graph.nodes(data=True)}
    assert NodeKind.FACT not in kinds and NodeKind.AGENT not in kinds


def test_c2_retry_message_speaks_only_of_c2_classes(tmp_path):
    """Recusa de C2 (dois estados no mesmo eixo, par e instante) volta com a
    mensagem, e a mensagem não tem termo da camada epistêmica."""
    clash = _delta(1, relational_changes=[_change(1, "trusts"), _change(1, "distrusts")])
    script = [_tool(BOOTSTRAP_C2), _tool(clash), _tool(_delta(1)), _text("PROSA-1")]
    record, inner, lines = _run(tmp_path, script, 1, condition="C2")

    verdicts = [o["accepted"] for o in lines if o["type"] == "delta_outcome"]
    assert verdicts == [False, True]
    retry_prompt = inner.prompts[2]
    feedback = retry_prompt[len(inner.prompts[1]):]
    assert feedback.strip()
    assert _LAYER_TERMS.findall(retry_prompt) == []
    assert len(record.events) == 1


def test_c2_fallback_is_valid_under_c2_invariants(tmp_path):
    clash = _delta(1, relational_changes=[_change(1, "trusts"), _change(1, "distrusts")])
    script = [_tool(BOOTSTRAP_C2)] + [_tool(clash)] * DELTA_ATTEMPTS + [_text("PROSA-1")]
    record, _, lines = _run(tmp_path, script, 1, condition="C2")

    assert [x["type"] for x in lines if x["type"] == "fallback"] == ["fallback"]
    assert [o["accepted"] for o in lines if o["type"] == "delta_outcome"][-1] is True
    assert record.condition == "C2" and len(record.events) == 1


def test_c3_prompts_still_carry_the_epistemic_layer(tmp_path):
    """Contraprova: no mesmo roteiro, C3 nomeia a camada no delta e mantém o
    schema com os campos de fato."""
    _, inner, lines = _run(tmp_path, _happy_script(1), 1)
    assert _LAYER_TERMS.findall(inner.prompts[1])
    delta_call = next(x for x in lines if x["type"] == "call" and x["phase"] == "delta")
    assert "facts_referenced" in json.dumps(delta_call["request"]["tools"])


# -- abortos e a fronteira do commit -------------------------------------------


def _graph_events(world_graph, genesis):
    return [e for e in world_graph.events() if e != genesis]


_BAD_BOOTSTRAP = {
    **BOOTSTRAP,
    "facts": [{"id": "f1", "content": "x", "known_by": ["Cofre"]}],
    "entities": BOOTSTRAP["entities"] + [{"name": "Cofre", "entity_type": "non_character"}],
}


def test_bootstrap_delivery_exhausted_aborts_at_seq_0(tmp_path):
    slept = []
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, [_text("")] * DELIVERY_ATTEMPTS, 2, sleep=slept.append)
    err = info.value
    assert (err.seq, err.stage, err.committed) == (0, "bootstrap", False)
    assert isinstance(err.cause, NarraeLLMError)
    assert slept == list(DELIVERY_BACKOFF_S)


def test_bootstrap_delivery_failure_is_retried(tmp_path):
    record, _, lines = _run(tmp_path, [_text("")] + _happy_script(1), 1)
    assert len(record.events) == 1
    boot = [x["attempt"] for x in lines if x["type"] == "call" and x["phase"] == "bootstrap"]
    assert boot == [1, 1]


def test_bootstrap_rejected_until_exhausted_aborts_at_seq_0(tmp_path):
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, [_tool(_BAD_BOOTSTRAP)] * BOOTSTRAP_ATTEMPTS, 2)
    assert (info.value.seq, info.value.committed) == (0, False)
    assert isinstance(info.value.cause, BootstrapRejected)
    outcomes = [(o["attempt"], o["accepted"]) for o in _of_type(_lines(tmp_path),
                                                                "bootstrap_outcome")]
    assert outcomes == [(a, False) for a in range(1, BOOTSTRAP_ATTEMPTS + 1)]


def test_bootstrap_rejected_then_accepted_continues(tmp_path, monkeypatch):
    # o bootstrap recusado também registra o elenco (e é descartado com ele)
    fixed = iter([uuid4(), uuid4(), uuid4(), ANA, BRUNO])
    monkeypatch.setattr("src.registry.uuid4", lambda: next(fixed, None) or uuid4())
    script = [_tool(_BAD_BOOTSTRAP)] + _happy_script(1)
    record, inner, lines = _run(tmp_path, script, 1)
    assert [r.name for r in record.load().registry] == ["Ana", "Bruno"]
    outcomes = [(o["attempt"], o["accepted"]) for o in _of_type(lines, "bootstrap_outcome")]
    assert outcomes == [(1, False), (2, True)]
    assert inner.prompts[0] == inner.prompts[1]  # sem mensagem no bootstrap


def test_bootstrap_format_error_is_retried(tmp_path):
    record, _, lines = _run(tmp_path, [_malformed()] + _happy_script(1), 1)
    (error,) = _of_type(lines, "format_error")
    assert (error["phase"], error["attempt"]) == ("bootstrap", 1)
    assert len(record.events) == 1


def test_prose_delivery_failure_is_retried_without_repeating_the_delta(tmp_path):
    script = _happy_script(1) + [_tool(_delta(2)), _text("   "), _text("PROSA-2")]
    record, inner, lines = _run(tmp_path, script, 2)
    assert record.events[-1].prose == "PROSA-2"
    graph = record.load().graph
    assert len([e for e in graph.events() if e != record.genesis_event]) == 2
    prose = [(x["event_seq"], x["attempt"]) for x in lines
             if x["type"] == "call" and x["phase"] == "prose"]
    assert prose == [(1, 1), (2, 1), (2, 1)]
    assert inner.prompts[-1] == inner.prompts[-2]


def test_prose_delivery_exhausted_aborts_committed(tmp_path, monkeypatch):
    seen = {}
    real = run_narrative.__globals__["_run_one_event"]

    def spy(world, *a, **kw):
        seen["world"] = world
        return real(world, *a, **kw)

    monkeypatch.setattr("src.loop._run_one_event", spy)
    script = _happy_script(1) + [_tool(_delta(2))] + [_text("   ")] * DELIVERY_ATTEMPTS
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, script, 3)
    err = info.value
    assert (err.seq, err.stage, err.committed) == (2, "prose", True)

    world = seen["world"]
    events = _graph_events(world.graph, world.refs["e0"])
    assert len(events) == 2  # o evento 2 entrou UMA vez e ficou
    delta_calls = _delta_calls(_lines(tmp_path))
    assert delta_calls == [(1, 1), (2, 1)]  # o delta nunca se repete depois do commit


def test_context_error_after_commit_is_a_system_defect(tmp_path, monkeypatch):
    def broken(*a, **kw):
        raise ContextError("defeito")

    monkeypatch.setattr("src.loop.enrich_context", broken)
    with pytest.raises(ContextError):
        _run(tmp_path, [_tool(BOOTSTRAP), _tool(_delta(1))], 1)


# -- retry do delta e fallback -----------------------------------------

GHOST = UUID("00000000-0000-4000-8000-0000000000ff")
HEADER = "Na tentativa anterior"
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def _rejected(t: int) -> _Obj:
    """Recusado pelo validador: ator fora do grafo (`ConstructionError`)."""
    return _tool(_delta(t, actor=GHOST))


def _dangling(t: int) -> _Obj:
    """Testemunha fora do elenco, sem fato: passaria pelo validador."""
    return _tool(_delta(t, witnesses=[str(GHOST)]))


def _malformed() -> _Obj:
    return _tool("{nao e json")


def _undelivered() -> _Obj:
    """Resposta sem `tool_call` a uma chamada estruturada: falha de entrega."""
    return _text("")


def _delta_calls(lines):
    return [(x["event_seq"], x["attempt"]) for x in lines
            if x["type"] == "call" and x["phase"] == "delta"]


def _of_type(lines, kind):
    return [x for x in lines if x["type"] == kind]


def _event_actions(record):
    graph = record.load().graph
    return [graph.action_of(e.event_id) for e in record.events]


def test_rejected_delta_is_retried_with_the_message(tmp_path):
    script = _happy_script(1) + [_rejected(2), _tool(_delta(2)), _text("PROSA-2")]
    record, inner, lines = _run(tmp_path, script, 2)

    assert [e.prose for e in record.events][-1] == "PROSA-2"
    outcomes = [(o["event_seq"], o["attempt"], o["accepted"])
                for o in _of_type(lines, "delta_outcome")]
    assert outcomes == [(1, 1, True), (2, 1, False), (2, 2, True)]
    assert _of_type(lines, "delta_outcome")[1]["construction_error"] is not None

    first, second = inner.prompts[3], inner.prompts[4]
    assert HEADER not in first
    assert second.startswith(first)  # concatenação ao prompt composto
    message = second[len(first):]
    assert message.startswith("\n\n" + HEADER)
    assert "actor_id" in message
    assert not re.search(UUID_RE, message)
    assert not _of_type(lines, "fallback")


def test_message_escalates_with_the_attempt(tmp_path):
    script = _happy_script(1) + [_rejected(2), _rejected(2), _tool(_delta(2)), _text("P")]
    _, inner, _ = _run(tmp_path, script, 2)
    first = inner.prompts[3]
    level1, level2 = (inner.prompts[i][len(first):] for i in (4, 5))
    assert "seção «Elenco»" not in level1
    assert "seção «Elenco»" in level2


def test_exhausted_attempts_become_the_fallback(tmp_path):
    script = _happy_script(1) + [_rejected(2)] * DELTA_ATTEMPTS + [_text("PROSA-F")]
    record, _, lines = _run(tmp_path, script, 2)

    assert _event_actions(record) == ["Ana fala com Bruno (1)", "Ana espera, sem agir."]
    assert record.events[-1].prose == "PROSA-F"
    (fallback,) = _of_type(lines, "fallback")
    assert (fallback["event_seq"], fallback["attempt"]) == (2, DELTA_ATTEMPTS + 1)
    assert (fallback["attempts"], fallback["cause"]) == (DELTA_ATTEMPTS, "rejected")
    last = _of_type(lines, "delta_outcome")[-1]
    assert (last["attempt"], last["accepted"]) == (DELTA_ATTEMPTS + 1, True)
    # o fallback não chama o modelo: só as 3 tentativas
    assert _delta_calls(lines) == [(1, 1)] + [(2, a) for a in range(1, DELTA_ATTEMPTS + 1)]


def test_fallback_event_enters_the_graph_once_and_the_window(tmp_path):
    script = (_happy_script(1) + [_rejected(2)] * DELTA_ATTEMPTS
              + [_text("PROSA-F"), _tool(_delta(3)), _text("PROSA-3")])
    record, inner, _ = _run(tmp_path, script, 3)
    graph = record.load().graph
    assert len([e for e in graph.events() if e != record.genesis_event]) == 3
    assert "PROSA-F" in inner.prompts[-1]  # a prosa do fallback é continuidade


def test_format_error_spends_an_attempt_without_a_message(tmp_path):
    script = _happy_script(1) + [_malformed(), _tool(_delta(2)), _text("P")]
    _, inner, lines = _run(tmp_path, script, 2)
    assert inner.prompts[3] == inner.prompts[4]  # mesma instrução, nada concatenado
    (error,) = _of_type(lines, "format_error")
    assert (error["event_seq"], error["attempt"], error["error_type"]) == (
        2, 1, "JSONDecodeError")
    assert _delta_calls(lines)[-2:] == [(2, 1), (2, 2)]


def test_dangling_reference_is_caught_before_the_commit(tmp_path):
    script = _happy_script(1) + [_dangling(2), _tool(_delta(2)), _text("P")]
    record, inner, lines = _run(tmp_path, script, 2)
    (error,) = _of_type(lines, "reference_error")
    assert (error["event_seq"], error["attempt"], error["fields"]) == (2, 1, ["witnesses"])
    message = inner.prompts[4][len(inner.prompts[3]):]
    assert "witnesses" in message and not re.search(UUID_RE, message)
    # nenhum veredito para a tentativa solta: não chegou ao validador
    outcomes = [(o["event_seq"], o["attempt"]) for o in _of_type(lines, "delta_outcome")]
    assert outcomes == [(1, 1), (2, 2)]
    assert len(record.events) == 2


def test_message_only_reaches_the_next_attempt(tmp_path):
    script = _happy_script(1) + [_rejected(2), _malformed(), _tool(_delta(2)), _text("P")]
    _, inner, _ = _run(tmp_path, script, 2)
    base = inner.prompts[3]
    assert HEADER in inner.prompts[4]
    assert inner.prompts[5] == base  # depois do formato, sem a mensagem antiga


@pytest.mark.parametrize(
    ("failures", "cause"),
    [
        (lambda: [_rejected(2), _dangling(2), _malformed()], "format"),
        (lambda: [_malformed(), _rejected(2), _dangling(2)], "reference"),
        (lambda: [_dangling(2), _malformed(), _rejected(2)], "rejected"),
    ],
    ids=["format", "reference", "rejected"],
)
def test_fallback_cause_is_the_last_failure(tmp_path, failures, cause):
    script = _happy_script(1) + failures() + [_text("P")]
    _, _, lines = _run(tmp_path, script, 2)
    (fallback,) = _of_type(lines, "fallback")
    assert fallback["cause"] == cause


def test_delivery_failure_is_retried_within_the_attempt(tmp_path):
    slept = []
    script = _happy_script(1) + [_undelivered(), _tool(_delta(2)), _text("P")]
    record, inner, lines = _run(tmp_path, script, 2, sleep=slept.append)
    assert slept == [DELIVERY_BACKOFF_S[0]]
    assert _delta_calls(lines)[-2:] == [(2, 1), (2, 1)]  # não gasta tentativa
    assert inner.prompts[3] == inner.prompts[4]
    assert len(record.events) == 2


def test_exhausted_delivery_aborts_instead_of_fallback(tmp_path):
    slept = []
    script = _happy_script(1) + [_undelivered()] * DELIVERY_ATTEMPTS
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, script, 2, sleep=slept.append)
    err = info.value
    assert (err.seq, err.stage, err.committed) == (2, "delta", False)
    assert isinstance(err.cause, NarraeLLMError)
    assert slept == list(DELIVERY_BACKOFF_S)
    assert not _of_type(_lines(tmp_path), "fallback")


def test_system_defects_are_not_retried(tmp_path, monkeypatch):
    def broken_feedback(*a, **kw):
        raise FeedbackError("defeito")

    monkeypatch.setattr("src.loop.retry_feedback", broken_feedback)
    script = _happy_script(1) + [_rejected(2)]
    with pytest.raises(FeedbackError):
        _run(tmp_path, script, 2)


def test_context_error_composing_the_state_is_not_retried(tmp_path, monkeypatch):
    def broken_compose(*a, **kw):
        raise ContextError("defeito")

    monkeypatch.setattr("src.loop.compose_delta_prompt", broken_compose)
    with pytest.raises(ContextError):
        _run(tmp_path, [_tool(BOOTSTRAP)], 1)


def test_broken_log_is_not_swallowed(tmp_path):
    inner = _Scripted(_happy_script(1))
    log = JsonlCallLog(tmp_path / "calls.jsonl")
    log.close()
    client = RecordingClient(inner, on_call=log.on_call)
    with pytest.raises(CallLogError):
        run_narrative(PREMISE, n_events=1, narrative_id="t", genre="g", detail="d",
                      log=log, client=client)


def test_graph_has_no_node_kind_drift(tmp_path):
    record, _, _ = _run(tmp_path, _happy_script(2), 2)
    loaded = record.load()
    kinds = {loaded.graph.graph.nodes[n]["kind"] for n in loaded.graph.graph.nodes}
    assert NodeKind.EVENT in kinds and NodeKind.ENTITY in kinds


def test_each_validation_receives_the_invariants_of_its_condition(tmp_path, monkeypatch):
    """Em C2 rodar os 9 invariantes daria o mesmo veredito (grafo sem fato nem
    agente: os epistêmicos são vácuos), então só um espião pega a fiação. Ela
    garante que cada condição valida só com os invariantes das suas camadas."""
    import src.loop as loop
    from src.graph import LayerType
    from src.invariants import invariants_for

    seen: list[tuple] = []
    real = loop.dry_run_validate

    def spy(graph, ops, invariants=None):
        seen.append(tuple(invariants))
        return real(graph, ops, invariants)

    monkeypatch.setattr(loop, "dry_run_validate", spy)
    _run(tmp_path, _c2_script(2), 2, condition="C2")
    c2 = invariants_for(frozenset({LayerType.CAUSAL, LayerType.RELATIONAL}))
    assert seen and all(s == c2 for s in seen)
