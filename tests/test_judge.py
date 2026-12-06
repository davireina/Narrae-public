"""
Testes do LLM-juiz: normalização dos registros, prompt sem pista
da condição, validação do veredito, tentativas e log.
"""

from __future__ import annotations

import json
import re

import pytest

from src.judge import (
    JUDGE_ATTEMPTS,
    JudgeFailed,
    JudgeInput,
    JudgeVerdict,
    compose_judge_prompt,
    judge_input,
    read_judge,
    run_judge,
    write_judge,
)
from src.llm import MODEL_ENV, REASONING_ENV, SERVICE_TIER_ENV
from src.llm.prompts.judge import JUDGE_PROMPT
from src.llm.recording import RecordingClient
from src.runlog import BaselineRecord, CallLogError, JsonlCallLog, write_baseline, write_narrative
from tests.narrative_fixtures import load_all
from tests.test_runlog_narrative import _record

JUDGE = "openai/gpt-6.1-terra"
GENERATOR = "google/gemini-3.8-flash"
TOOL = "emit_structured_output"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(MODEL_ENV, raising=False)
    monkeypatch.delenv(SERVICE_TIER_ENV, raising=False)
    monkeypatch.delenv(REASONING_ENV, raising=False)


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _tool(args: dict | str) -> _Obj:
    raw = args if isinstance(args, str) else json.dumps(args)
    call = _Obj(id="c1", function=_Obj(name=TOOL, arguments=raw))
    msg = _Obj(content=None, tool_calls=[call])
    return _Obj(choices=[_Obj(message=msg, finish_reason="tool_calls")])


def _no_tool() -> _Obj:
    """Resposta sem `tool_call`: falha de entrega para `call_llm`."""
    msg = _Obj(content="", tool_calls=None)
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")])


class _Scripted:
    def __init__(self, script: list):
        self._script = list(script)
        self.prompts: list[str] = []
        self.models: list[str] = []
        self.chat = _Obj(completions=_Obj(create=self._create))

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        self.models.append(kwargs["model"])
        return self._script.pop(0)


def _item(n: int = 3, **over) -> JudgeInput:
    fields = {
        "narrative_id": "c07-c3",
        "condition": "C3",
        "generator_model": GENERATOR,
        "premise": "Glória e Vitória disputam o grimório.",
        "paragraphs": tuple(f"Parágrafo número {i}." for i in range(1, n + 1)),
    }
    fields.update(over)
    return JudgeInput(**fields)


def _judge(tmp_path, script, item=None):
    client = _Scripted(script)
    with JsonlCallLog(tmp_path / "j.calls.jsonl") as log:
        rec = run_judge(
            item or _item(),
            judge_model=JUDGE,
            log=log,
            client=RecordingClient(client, on_call=log.on_call),
            sleep=lambda s: None,
        )
    lines = [json.loads(x) for x in (tmp_path / "j.calls.jsonl").read_text().splitlines()]
    return rec, client, lines


# -- normalização: o juiz lê o mesmo texto que o avaliador ----------------------


def test_baseline_record_becomes_premise_and_paragraphs(tmp_path):
    rec = BaselineRecord(
        narrative_id="c01-c1i", mode="incremental", model=GENERATOR,
        premise="P.", genre="drama", detail="densa", paragraphs=("um", "dois"),
    )
    write_baseline(tmp_path / "b.json", rec)
    item = judge_input(tmp_path / "b.json")
    assert (item.premise, item.paragraphs) == ("P.", ("um", "dois"))
    assert (item.narrative_id, item.condition, item.generator_model) == (
        "c01-c1i", "C1", GENERATOR,
    )


def test_narrative_record_paragraphs_follow_generation_order(tmp_path):
    fixture = next(f for f in load_all() if f.id.startswith("n05"))  # flashback
    _, rec = _record(fixture)
    write_narrative(tmp_path / "n.json", rec)
    item = judge_input(tmp_path / "n.json")
    assert item.paragraphs == tuple(e.prose for e in rec.events)
    assert item.condition == "C3"


# -- prompt: premissa e parágrafos, nada que distinga a condição ---------------


def test_prompt_has_premise_and_numbered_paragraphs_in_order():
    text = compose_judge_prompt(_item(3))
    assert "Glória e Vitória disputam o grimório." in text
    positions = [text.index(f"§{i}. Parágrafo número {i}.") for i in (1, 2, 3)]
    assert positions == sorted(positions)


def test_prompt_never_carries_id_condition_or_model():
    text = compose_judge_prompt(_item(narrative_id="zz9-c2", condition="C2"))
    for leak in ("zz9", "C2", "C1", "C3", GENERATOR, "gemini", "oneshot", "incremental"):
        assert leak not in text


def test_prompt_never_names_the_mechanism():
    words = set(re.findall(r"\w+", JUDGE_PROMPT.lower()))
    for word in ("narrae", "grafo", "validador", "invariante", "delta", "condição", "modelo"):
        assert word not in words


def test_prompt_keeps_the_seven_rules_of_the_guide():
    for n in range(1, 8):
        assert f"\n{n}. " in JUDGE_PROMPT


# -- veredito -------------------------------------------------------------------


def test_verdict_rejects_unknown_type_and_paragraph_zero():
    with pytest.raises(ValueError):
        JudgeVerdict.model_validate({"flags": [{"paragraph": 1, "type": "X",
                                                "justification": "j"}]})
    with pytest.raises(ValueError):
        JudgeVerdict.model_validate({"flags": [{"paragraph": 0, "type": "E",
                                                "justification": "j"}]})


def test_happy_path_records_sorted_flags_and_one_call(tmp_path):
    flags = [{"paragraph": 3, "type": "C", "justification": "b"},
             {"paragraph": 1, "type": "E", "justification": "a"}]
    rec, client, lines = _judge(tmp_path, [_tool({"flags": flags})])
    assert [(f.paragraph, f.type) for f in rec.flags] == [(1, "E"), (3, "C")]
    assert (rec.attempts, rec.n_paragraphs, rec.judge_model) == (1, 3, JUDGE)
    assert client.models == [JUDGE]
    assert [(x["type"], x["phase"], x["event_seq"]) for x in lines] == [("call", "judge", None)]


def test_empty_list_means_no_problems(tmp_path):
    rec, _, _ = _judge(tmp_path, [_tool({"flags": []})])
    assert rec.flags == ()


def test_paragraph_beyond_the_narrative_costs_an_attempt(tmp_path):
    bad = {"flags": [{"paragraph": 4, "type": "E", "justification": "x"}]}
    rec, client, lines = _judge(tmp_path, [_tool(bad), _tool({"flags": []})])
    assert rec.attempts == 2
    assert client.prompts[0] == client.prompts[1]  # mesmo prompt, sem mensagem
    errors = [x for x in lines if x["type"] == "format_error"]
    assert len(errors) == 1 and errors[0]["error_type"] == "ParagraphOutOfRange"


def test_malformed_json_costs_an_attempt(tmp_path):
    rec, _, lines = _judge(tmp_path, [_tool("{nao e json"), _tool({"flags": []})])
    assert rec.attempts == 2
    assert [x["attempt"] for x in lines if x["type"] == "call"] == [1, 2]


def test_format_exhausted_fails(tmp_path):
    bad = _tool({"flags": [{"paragraph": 9, "type": "E", "justification": "x"}]})
    with pytest.raises(JudgeFailed, match="formato esgotado"):
        _judge(tmp_path, [bad] * JUDGE_ATTEMPTS)


def test_delivery_failure_is_retried_within_the_same_attempt(tmp_path):
    rec, _, lines = _judge(tmp_path, [_no_tool(), _tool({"flags": []})])
    assert rec.attempts == 1
    assert [x["attempt"] for x in lines if x["type"] == "call"] == [1, 1]


def test_delivery_exhausted_fails(tmp_path):
    with pytest.raises(JudgeFailed, match="entrega esgotada"):
        _judge(tmp_path, [_no_tool()] * 3)


def test_judge_cannot_be_the_generator(tmp_path):
    with pytest.raises(ValueError, match="próprio gerador"):
        _judge(tmp_path, [], item=_item(generator_model=JUDGE))


def test_judge_phase_has_no_event_seq(tmp_path):
    with JsonlCallLog(tmp_path / "x.jsonl") as log, pytest.raises(CallLogError):
        with log.scope(phase="judge", event_seq=1):
            pass


def test_record_round_trips(tmp_path):
    rec, _, _ = _judge(tmp_path, [_tool({"flags": [
        {"paragraph": 2, "type": "R", "justification": "sem motivo"}]})])
    write_judge(tmp_path / "r.judge.json", rec)
    assert read_judge(tmp_path / "r.judge.json") == rec
