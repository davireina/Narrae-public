"""
Condição C1: `run_baseline`, prompts e `BaselineRecord`.

Sem rede: cliente roteirizado embrulhado no `RecordingClient` real, com o
`JsonlCallLog` real (mesmo arranjo de `test_narrative_loop.py`).

Invariantes pinados:
    1. mesmo estilo de C2/C3 — os trechos do `PROSE_PROMPT` entram byte a
       byte, e nenhuma regra de fidelidade ao contexto nem termo da camada
       epistêmica;
    2. exatamente `n_events` parágrafos no registro, nos dois modos;
    3. toda chamada no log, na fase `baseline`.
"""

from __future__ import annotations

import json
import re

import pytest

from src.baseline import (
    BASELINE_ATTEMPTS,
    ParagraphCountError,
    run_baseline,
    split_paragraphs,
)
from src.llm import MODEL_ENV, REASONING_ENV, SERVICE_TIER_ENV, NarraeLLMError
from src.llm.prompts.baseline import (
    CONTINUITY,
    DIALOGUE,
    INCREMENTAL_PROMPT,
    ONESHOT_PROMPT,
    STYLE,
)
from src.llm.prompts.c2 import PROSE_PROMPT_C2
from src.llm.prompts.prosa import PREVIOUS_HEADER, PROSE_PROMPT
from src.llm.recording import RecordingClient
from src.loop import CONTINUITY_WINDOW, DELIVERY_ATTEMPTS, NarrativeAborted
from src.runlog import (
    BaselineRecord,
    JsonlCallLog,
    NarrativeFormatError,
    read_baseline,
    write_baseline,
)

MODEL = "fornecedor/modelo-de-teste"
PREMISE = "Ana e Bruno, irmãos, discutem a venda da casa da família."

LAYER_TERMS = re.compile(
    r"facts_|known_by|witnesses|basis_facts|\bsab(?:e|em|ido|er|ia)\b|conhec|testemunh"
    r"|Fatos estabelecidos|Quem sabe",
    re.IGNORECASE,
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, MODEL)
    monkeypatch.delenv(SERVICE_TIER_ENV, raising=False)
    monkeypatch.delenv(REASONING_ENV, raising=False)


# -- dublê ---------------------------------------------------------------------


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _text(content: str) -> _Obj:
    msg = _Obj(content=content, tool_calls=None)
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")])


class _Scripted:
    def __init__(self, script):
        self._script = list(script)
        self.prompts: list[str] = []
        self.chat = _Obj(completions=_Obj(create=self._create))

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _run(tmp_path, script, n, mode):
    inner = _Scripted(script)
    log = JsonlCallLog(tmp_path / "calls.jsonl")
    client = RecordingClient(inner, on_call=log.on_call)
    try:
        record = run_baseline(
            PREMISE, n_events=n, mode=mode, narrative_id="b1", genre="drama",
            detail="curta", log=log, client=client, sleep=lambda s: None,
        )
    finally:
        log.close()
    path = tmp_path / "calls.jsonl"
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    return record, inner, lines


def _paragraphs(n: int) -> str:
    return "\n\n".join(f"Evento {i}. Ana falou.\n— Vamos vender — disse ela." for i in
                       range(1, n + 1))


# -- Prompts ----------------------------------------------------------------


def test_style_pieces_are_the_bytes_of_the_prose_prompt():
    for piece in (STYLE, DIALOGUE, CONTINUITY):
        assert PROSE_PROMPT.count(piece) == 1
    assert STYLE in PROSE_PROMPT_C2 and DIALOGUE in PROSE_PROMPT_C2
    assert STYLE.startswith("Escreva uma unidade") and STYLE.endswith("comentário depois.")
    assert "quatro a seis frases" in STYLE and "travessão" in DIALOGUE


@pytest.mark.parametrize(
    ("prompt", "pieces"),
    [(ONESHOT_PROMPT, (STYLE, DIALOGUE)), (INCREMENTAL_PROMPT, (STYLE, DIALOGUE, CONTINUITY))],
)
def test_c1_prompts_carry_the_style_and_nothing_of_the_layers(prompt, pieces):
    for piece in pieces:
        assert piece in prompt
    assert LAYER_TERMS.findall(prompt) == []
    assert "contexto" not in prompt.lower()  # sem regras de fidelidade ao contexto
    assert "Fidelidade" not in prompt


def test_c1_placeholders():
    pattern = re.compile(r"\{(\w+)\}")
    assert pattern.findall(ONESHOT_PROMPT) == ["premise", "n_events"]
    assert pattern.findall(INCREMENTAL_PROMPT) == ["premise", "previous"]


def test_incremental_gets_the_event_definition_of_the_delta_decider():
    """O incremental define evento como o decisor de C2/C3 (gesto ou decisão
    de um personagem) e decide antes de escrever; o oneshot não muda."""
    from src.llm.prompts.baseline import EVENT_DEFINITION
    from src.llm.prompts.delta import DELTA_PROMPT

    assert INCREMENTAL_PROMPT.count(EVENT_DEFINITION) == 1
    assert EVENT_DEFINITION not in ONESHOT_PROMPT
    assert "o gesto ou a decisão" in EVENT_DEFINITION
    assert "o gesto ou a decisão" in DELTA_PROMPT
    # nada de empurrar a trama, que C2/C3 não recebem
    assert not re.search(r"avan[cç]|trama|mude a situa", EVENT_DEFINITION, re.IGNORECASE)
    # a definição vem antes da continuidade de cena
    assert INCREMENTAL_PROMPT.index(EVENT_DEFINITION) < INCREMENTAL_PROMPT.index(CONTINUITY)


def test_incremental_does_not_know_the_total():
    """Como C2/C3, o incremental não sabe quantos eventos faltam."""
    assert "n_events" not in INCREMENTAL_PROMPT and "exatamente" not in INCREMENTAL_PROMPT


# -- split_paragraphs ------------------------------------------------------------


def test_split_keeps_dialogue_lines_inside_a_paragraph():
    text = "Ana entrou.\n— Oi — disse.\n\n   \nBruno saiu.\n"
    assert split_paragraphs(text, 2) == ("Ana entrou.\n— Oi — disse.", "Bruno saiu.")


@pytest.mark.parametrize("text", ["um só", "a\n\nb\n\nc"])
def test_split_refuses_a_wrong_count(text):
    with pytest.raises(ParagraphCountError):
        split_paragraphs(text, 2)


# -- Oneshot ----------------------------------------------------------------


def test_oneshot_happy_path(tmp_path):
    record, inner, lines = _run(tmp_path, [_text(_paragraphs(4))], 4, "oneshot")

    assert record.condition == "C1" and record.mode == "oneshot" and record.model == MODEL
    assert len(record.paragraphs) == 4
    assert record.paragraphs[0].startswith("Evento 1.")
    assert "exatamente 4 eventos" in inner.prompts[0]
    calls = [x for x in lines if x["type"] == "call"]
    assert [(c["phase"], c["event_seq"], c["attempt"]) for c in calls] == [
        ("baseline", None, 1)
    ]


def test_oneshot_wrong_count_spends_an_attempt(tmp_path):
    script = [_text(_paragraphs(3)), _text(_paragraphs(4))]
    record, inner, lines = _run(tmp_path, script, 4, "oneshot")

    assert len(record.paragraphs) == 4
    assert inner.prompts[0] == inner.prompts[1]  # sem mensagem: formato não nomeia mecanismo
    assert [(x["type"], x["attempt"]) for x in lines] == [
        ("call", 1), ("format_error", 1), ("call", 2)
    ]


def test_oneshot_aborts_when_attempts_run_out(tmp_path):
    script = [_text(_paragraphs(2))] * BASELINE_ATTEMPTS
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, script, 4, "oneshot")
    assert info.value.stage == "baseline" and info.value.seq == 0
    assert isinstance(info.value.cause, ParagraphCountError)
    lines = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert sum(x["type"] == "format_error" for x in lines) == BASELINE_ATTEMPTS


def test_oneshot_delivery_failure_is_retried_then_aborts(tmp_path):
    script = [_text("")] * DELIVERY_ATTEMPTS  # prosa vazia = falha de entrega
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, script, 2, "oneshot")
    assert isinstance(info.value.cause, NarraeLLMError)


def test_oneshot_delivery_failure_then_success(tmp_path):
    record, inner, _ = _run(tmp_path, [_text(""), _text(_paragraphs(2))], 2, "oneshot")
    assert len(inner.prompts) == 2 and len(record.paragraphs) == 2


# -- Incremental ------------------------------------------------------------


def test_incremental_one_call_per_event_with_the_window(tmp_path):
    n = CONTINUITY_WINDOW + 2
    script = [_text(f"PROSA-{t} Ana falou.") for t in range(1, n + 1)]
    record, inner, lines = _run(tmp_path, script, n, "incremental")

    assert record.mode == "incremental"
    assert record.paragraphs == tuple(f"PROSA-{t} Ana falou." for t in range(1, n + 1))
    calls = [x for x in lines if x["type"] == "call"]
    assert [(c["phase"], c["event_seq"]) for c in calls] == [
        ("baseline", t) for t in range(1, n + 1)
    ]

    assert PREVIOUS_HEADER not in inner.prompts[0]
    last = inner.prompts[-1]
    window = range(n - CONTINUITY_WINDOW, n)
    for t in window:
        assert f"PROSA-{t}" in last
    assert f"PROSA-{n - CONTINUITY_WINDOW - 1}" not in last
    positions = [last.index(f"PROSA-{t}") for t in window]
    assert positions == sorted(positions)


def test_incremental_delivery_exhausted_aborts_at_its_event(tmp_path):
    script = [_text("PROSA-1")] + [_text("")] * DELIVERY_ATTEMPTS
    with pytest.raises(NarrativeAborted) as info:
        _run(tmp_path, script, 3, "incremental")
    assert info.value.seq == 2 and info.value.stage == "baseline"


def test_unknown_mode_and_bad_n(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, [], 2, "agentic")
    with pytest.raises(ValueError):
        _run(tmp_path, [], 0, "oneshot")


# -- registro ----------------------------------------------------------------------


def test_record_round_trips(tmp_path):
    record, _, _ = _run(tmp_path, [_text(_paragraphs(3))], 3, "oneshot")
    write_baseline(tmp_path / "b.json", record)
    assert read_baseline(tmp_path / "b.json") == record


def test_record_refuses_blank_paragraph_and_other_formats(tmp_path):
    with pytest.raises(ValueError):
        BaselineRecord(narrative_id="x", mode="oneshot", model="m", premise="p",
                       genre="g", detail="d", paragraphs=("ok", "  "))
    (tmp_path / "n.json").write_text(json.dumps({"format": "narrae-narrative"}))
    with pytest.raises(NarrativeFormatError):
        read_baseline(tmp_path / "n.json")
