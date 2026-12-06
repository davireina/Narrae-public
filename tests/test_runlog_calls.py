"""
Log JSONL das chamadas: `RecordingClient(on_call=...)` +
`JsonlCallLog`. Sem rede: dublês de `test_recording`.

Invariante protegido: nenhuma chamada fora do log — toda chamada pelo
gravador vira linha, inclusive falha de transporte; gravar fora de contexto
ou com o log fechado interrompe a rodada em vez de seguir sem registro.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from src.llm import MODEL_ENV, NarraeLLMError, call_llm
from src.llm.cost_report import classify_call
from src.llm.recording import RecordingClient
from src.registry import EntityType
from src.runlog import CALL_LOG_VERSION, CallLogError, JsonlCallLog
from src.validator import AddEntity, ConstructionError, DryRunResult
from tests.narrative_fixtures import load_all, replay
from tests.test_recording import (
    Foo,
    _FakeClient,
    _FakeMessage,
    _FakeResponse,
    _FakeUsage,
    _StepClock,
    _text_response,
    _tool_call_response,
)

FIXED_NOW = datetime(2026, 10, 16, 22, 0, tzinfo=UTC)


MODEL = "fornecedor/modelo-de-teste"


@pytest.fixture(autouse=True)
def _model_in_env(monkeypatch):
    monkeypatch.setenv(MODEL_ENV, MODEL)


@pytest.fixture
def log(tmp_path):
    with JsonlCallLog(tmp_path / "n01.calls.jsonl", now=lambda: FIXED_NOW) as call_log:
        yield call_log


def _client(inner, log: JsonlCallLog) -> RecordingClient:
    return RecordingClient(inner, clock=_StepClock(), on_call=log.on_call)


def _lines(log: JsonlCallLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


# -- Linha `call` ------------------------------------------------------------------


def test_structured_call_is_logged_whole(log):
    """Delta pelo caminho real (`call_llm` com schema): request inteiro,
    schema da tool incluso, e argumentos crus da tool call."""
    inner = _FakeClient(result=_tool_call_response({"x": 1, "name": "a"}, _FakeUsage(900, 40)))
    with log.scope(phase="delta", event_seq=3):
        call_llm("estado do mundo", response_schema=Foo, client=_client(inner, log))

    (line,) = _lines(log)
    assert line["log_version"] == CALL_LOG_VERSION
    assert line["type"] == "call"
    assert (line["phase"], line["event_seq"]) == ("delta", 3)
    assert line["ts"] == FIXED_NOW.isoformat()
    assert line["model"] == MODEL
    assert line["request"]["messages"] == [{"role": "user", "content": "estado do mundo"}]
    assert line["request"]["tools"][0]["function"]["parameters"] == Foo.model_json_schema()
    assert line["request"] == inner.chat.completions.last_call
    assert json.loads(line["response"]["tool_arguments"][0]) == {"x": 1, "name": "a"}
    assert (line["prompt_tokens"], line["completion_tokens"]) == (900, 40)
    assert line["structured"] is True
    assert line["failure"] is None
    assert line["error"] is None


def test_degenerate_prose_is_logged_with_reasoning(log):
    """A assinatura: `content` vazio, texto só no raciocínio. A
    chamada falha em `call_llm`, mas a linha fica, com o que veio."""
    message = _FakeMessage(content="")
    message.reasoning_content = "Write!!!"
    response = _FakeResponse(
        choices=[type("C", (), {"message": message, "finish_reason": "stop"})()],
        usage=_FakeUsage(200, 33),
    )
    with log.scope(phase="prose", event_seq=1), pytest.raises(NarraeLLMError):
        call_llm("contexto", client=_client(_FakeClient(result=response), log))

    (line,) = _lines(log)
    assert line["failure"] == "empty_prose"
    assert line["response"]["reasoning_content"] == "Write!!!"
    assert line["finish_reason"] == "stop"


def test_openrouter_reasoning_field_is_logged(log):
    """O OpenRouter devolve o raciocínio em `reasoning`, não em
    `reasoning_content` (outros provedores): os dois nomes ficam no log."""
    message = _FakeMessage(content="")
    message.reasoning = "pensando"
    response = _FakeResponse(
        choices=[type("C", (), {"message": message, "finish_reason": "stop"})()],
        usage=_FakeUsage(200, 10),
    )
    with log.scope(phase="prose", event_seq=1), pytest.raises(NarraeLLMError):
        call_llm("contexto", client=_client(_FakeClient(result=response), log))

    (line,) = _lines(log)
    assert line["response"]["reasoning"] == "pensando"


def test_transport_failure_is_logged(log):
    error = httpx.ConnectError("connection refused")
    with log.scope(phase="delta", event_seq=1), pytest.raises(NarraeLLMError):
        call_llm("p", response_schema=Foo, client=_client(_FakeClient(error=error), log))

    (line,) = _lines(log)
    assert line["failure"] == "transport:ConnectError"
    assert line["response"] is None
    assert line["error"] == "ConnectError: connection refused"
    assert line["prompt_tokens"] is None


def test_no_choices_is_logged(log):
    with log.scope(phase="prose", event_seq=2), pytest.raises(NarraeLLMError):
        call_llm("p", client=_client(_FakeClient(result=_FakeResponse(choices=[])), log))
    (line,) = _lines(log)
    assert line["failure"] == "no_choices"
    assert line["response"] is None


def test_non_json_tool_arguments_are_kept_raw(log):
    """Defeito de formato acontece DEPOIS da resposta: o log tem o texto cru
    que o `json.loads` de `call_llm` não conseguiu ler."""
    response = _tool_call_response({})
    response.choices[0].message.tool_calls[0].function.arguments = "{quebrado"
    with log.scope(phase="delta", event_seq=1), pytest.raises(json.JSONDecodeError):
        call_llm("p", response_schema=Foo, client=_client(_FakeClient(result=response), log))
    (line,) = _lines(log)
    assert line["response"]["tool_arguments"] == ["{quebrado"]
    assert line["failure"] is None  # entregou; o defeito é de formato, não de entrega


def test_bootstrap_scope_has_no_event_seq(log):
    with log.scope(phase="bootstrap"):
        call_llm("premissa", client=_client(_FakeClient(result=_text_response("ok")), log))
    (line,) = _lines(log)
    assert (line["phase"], line["event_seq"]) == ("bootstrap", None)


def test_text_is_written_without_escapes(log):
    inner = _FakeClient(result=_text_response("Clara hesitou à porta."))
    with log.scope(phase="prose", event_seq=1):
        call_llm("Ana já sabia", client=_client(inner, log))
    raw = log.path.read_text(encoding="utf-8")
    assert "Ana já sabia" in raw and "hesitou à porta" in raw


# -- Linha `delta_outcome` ---------------------------------------------------------


def test_rejected_delta_outcome_carries_violations(log):
    fixture = next(f for f in load_all() if f.id.startswith("n03"))
    rejected = next(r for r in replay(fixture).results.values() if not r.accepted)
    with log.scope(phase="delta", event_seq=2):
        log.delta_outcome(rejected)

    (line,) = _lines(log)
    assert line["type"] == "delta_outcome"
    assert line["accepted"] is False
    assert [v["invariant"] for v in line["violations"]] == [
        v.invariant.value for v in rejected.violations
    ]
    assert all(v["reason"] and v["layer"] for v in line["violations"])
    assert line["construction_error"] is None


def test_accepted_delta_outcome(log):
    with log.scope(phase="delta", event_seq=1):
        log.delta_outcome(DryRunResult(accepted=True, violations=[]))
    (line,) = _lines(log)
    assert (line["accepted"], line["violations"]) == (True, [])


def test_construction_error_is_logged(log):
    error = ConstructionError(op=AddEntity(uuid4(), EntityType.CHARACTER), reason="x not found")
    with log.scope(phase="delta", event_seq=1):
        log.delta_outcome(DryRunResult(accepted=False, violations=[], construction_error=error))
    (line,) = _lines(log)
    assert line["construction_error"] == {"op": "AddEntity", "reason": "x not found"}


def test_delta_outcome_outside_delta_phase_is_rejected(log):
    with log.scope(phase="prose", event_seq=1), pytest.raises(CallLogError):
        log.delta_outcome(DryRunResult(accepted=True, violations=[]))


# -- Nenhuma chamada fora do log ---------------------------------------------------


def test_call_outside_scope_stops_the_run(log):
    client = _client(_FakeClient(result=_text_response("x")), log)
    with pytest.raises(CallLogError, match="fora de scope"):
        call_llm("p", client=client)


def test_transport_error_is_kept_as_context_when_logging_fails(log):
    """Erro do log interrompe a rodada, mas a falha do provider não some."""
    error = httpx.ConnectError("boom")
    client = _client(_FakeClient(error=error), log)
    with pytest.raises(CallLogError) as info:
        client.chat.completions.create(model="m")
    assert info.value.__context__ is error


def test_closed_log_stops_the_run(tmp_path):
    call_log = JsonlCallLog(tmp_path / "x.jsonl")
    call_log.close()
    client = RecordingClient(_FakeClient(result=_text_response("x")), on_call=call_log.on_call)
    with call_log.scope(phase="prose", event_seq=1), pytest.raises(CallLogError, match="fechado"):
        call_llm("p", client=client)


@pytest.mark.parametrize(
    ("phase", "event_seq"),
    [("delta", None), ("prose", 0), ("delta", True), ("bootstrap", 1), ("render", 1)],
)
def test_invalid_scope_is_rejected(log, phase, event_seq):
    with pytest.raises(CallLogError), log.scope(phase=phase, event_seq=event_seq):
        pass


def test_nested_scope_is_rejected(log):
    with log.scope(phase="delta", event_seq=1), pytest.raises(CallLogError, match="aninhado"):
        with log.scope(phase="prose", event_seq=1):
            pass


def test_scope_is_cleared_after_the_block(log):
    with log.scope(phase="delta", event_seq=1):
        pass
    with pytest.raises(CallLogError):
        log.delta_outcome(DryRunResult(accepted=True, violations=[]))


# -- Arquivo e leitura ---------------------------------------------------------------


def test_reopening_appends_and_records_round_trip(tmp_path):
    """Retomar a narrativa continua o mesmo arquivo; os `CallRecord`s lidos
    de volta classificam as falhas como o gravador viu."""
    path = tmp_path / "n.calls.jsonl"
    recorded = []
    for event_seq, reply in [(1, "primeira"), (2, "")]:
        with JsonlCallLog(path) as call_log:
            client = RecordingClient(
                _FakeClient(result=_text_response(reply, _FakeUsage(10, 5))),
                clock=_StepClock(),
                on_call=call_log.on_call,
            )
            with call_log.scope(phase="prose", event_seq=event_seq):
                try:
                    call_llm("p", client=client)
                except NarraeLLMError:
                    pass
            recorded += client.records

    lines = [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines()]
    calls = [line for line in lines if line["type"] == "call"]
    assert [line["failure"] for line in calls] == [classify_call(r) for r in recorded]
    assert [line["failure"] for line in calls] == [None, "empty_prose"]






# -- log_version 2 ------------------------------------------------------------


def test_scope_attempt_defaults_to_one_and_is_written(log):
    with log.scope(phase="delta", event_seq=2):
        log.reference_error(["witnesses"])
    with log.scope(phase="delta", event_seq=2, attempt=3):
        log.reference_error(["witnesses"])
    assert [line["attempt"] for line in _lines(log)] == [1, 3]


@pytest.mark.parametrize("attempt", [0, -1, True, 1.0, "2"])
def test_invalid_attempt_is_rejected(log, attempt):
    with pytest.raises(CallLogError, match="attempt"), log.scope(
        phase="delta", event_seq=1, attempt=attempt
    ):
        pass


def test_format_error_line(log):
    with log.scope(phase="delta", event_seq=1, attempt=2):
        log.format_error(json.JSONDecodeError("Expecting value", "{x", 1))
    (line,) = _lines(log)
    assert line["type"] == "format_error"
    assert (line["phase"], line["event_seq"], line["attempt"]) == ("delta", 1, 2)
    assert line["error_type"] == "JSONDecodeError"
    assert "Expecting value" in line["error"]


def test_format_error_allowed_in_bootstrap_not_in_prose(log):
    with log.scope(phase="bootstrap"):
        log.format_error(ValueError("x"))
    with pytest.raises(CallLogError, match="format_error na fase 'prose'"), log.scope(
        phase="prose", event_seq=1
    ):
        log.format_error(ValueError("x"))


def test_reference_error_line_is_sorted_and_deduplicated(log):
    with log.scope(phase="delta", event_seq=1):
        log.reference_error(["witnesses", "location_id", "witnesses"])
    (line,) = _lines(log)
    assert line["type"] == "reference_error"
    assert line["fields"] == ["location_id", "witnesses"]


def test_fallback_line(log):
    with log.scope(phase="delta", event_seq=4, attempt=3):
        log.fallback(attempts=3, cause="rejected")
    (line,) = _lines(log)
    assert line["type"] == "fallback"
    assert (line["event_seq"], line["attempts"], line["cause"]) == (4, 3, "rejected")


@pytest.mark.parametrize("phase", ["bootstrap", "prose"])
def test_delta_only_lines_outside_delta_phase_are_rejected(log, phase):
    seq = None if phase == "bootstrap" else 1
    for write in (lambda: log.reference_error(["witnesses"]),
                  lambda: log.fallback(attempts=3, cause="rejected")):
        with pytest.raises(CallLogError, match="na fase"), log.scope(
            phase=phase, event_seq=seq
        ):
            write()


def test_new_lines_outside_scope_stop_the_run(log):
    for write in (lambda: log.format_error(ValueError("x")),
                  lambda: log.reference_error(["witnesses"]),
                  lambda: log.fallback(attempts=3, cause="format")):
        with pytest.raises(CallLogError, match="fora de scope"):
            write()






def test_bootstrap_outcome_line_only_in_bootstrap(log):
    rejected = DryRunResult(
        accepted=False,
        violations=[],
        construction_error=ConstructionError(AddEntity(uuid4(), EntityType.CHARACTER), "x"),
    )
    with log.scope(phase="bootstrap", attempt=2):
        log.bootstrap_outcome(rejected)
    (line,) = _lines(log)
    assert (line["type"], line["attempt"], line["accepted"]) == ("bootstrap_outcome", 2, False)
    assert line["construction_error"]["op"] == "AddEntity"
    with pytest.raises(CallLogError, match="bootstrap_outcome na fase"), log.scope(
        phase="delta", event_seq=1
    ):
        log.bootstrap_outcome(rejected)
