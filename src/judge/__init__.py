"""
O LLM-juiz: anotação das flags E/C/R de uma narrativa gravada, pela
mesma régua dos avaliadores humanos.

Invariante protegido: o juiz vê exatamente o texto do avaliador, a premissa e
os parágrafos em ordem de leitura, e nada que distinga as condições.
`judge_input` normaliza `BaselineRecord` (C1) e `NarrativeRecord` (C2/C3) para
o mesmo `JudgeInput`; o prompt (`src/llm/prompts/judge.py`) só recebe a
premissa e os parágrafos. Id, condição e modelo ficam no `JudgeInput` para o
registro, nunca no prompt.

O juiz nunca entra no loop de geração: validação por LLM é a fragilidade que o
artigo critica. É instrumento de medida, e sua validade é o κ contra os humanos
no subconjunto, não uma suposição.

Tentativas (mesmo desenho do retry da geração, sem fallback): falha de entrega
usa o orçamento de `_deliver` do loop; saída fora do formato (schema ou
parágrafo fora da narrativa) gasta uma de `JUDGE_ATTEMPTS`, com o mesmo prompt e
sem mensagem; esgotadas, `JudgeFailed`. Narrativa sem veredito é regerada,
nunca substituída.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.llm import NarraeLLMError, call_llm
from src.llm.prompts.judge import JUDGE_PROMPT, render_paragraphs
from src.loop import _deliver
from src.runlog import JsonlCallLog, read_baseline, read_narrative

JUDGE_ATTEMPTS = 3
JUDGE_FORMAT = "narrae-judge"
JUDGE_FORMAT_VERSION = 1

FlagType = Literal["E", "C", "R"]


class JudgeFlag(BaseModel):
    """Um problema apontado pelo juiz."""

    model_config = ConfigDict(extra="forbid")

    paragraph: int = Field(ge=1)
    type: FlagType
    justification: str = Field(min_length=1)


class JudgeVerdict(BaseModel):
    """O que o juiz devolve (schema da ferramenta). Lista vazia = sem problemas."""

    model_config = ConfigDict(extra="forbid")

    flags: list[JudgeFlag]


class JudgeInput(BaseModel):
    """Uma narrativa vista como o avaliador a vê, mais a identificação para o
    registro (que não vai ao prompt)."""

    model_config = ConfigDict(frozen=True)

    narrative_id: str
    condition: str
    generator_model: str
    premise: str
    paragraphs: tuple[str, ...] = Field(min_length=1)


class JudgeRecord(BaseModel):
    """O veredito gravado de uma narrativa."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["narrae-judge"] = JUDGE_FORMAT
    version: Literal[1] = JUDGE_FORMAT_VERSION
    narrative_id: str
    condition: str
    generator_model: str
    judge_model: str
    n_paragraphs: int
    attempts: int
    flags: tuple[JudgeFlag, ...]


class JudgeFailed(Exception):
    """Formato esgotado ou entrega esgotada: a narrativa fica sem veredito."""


class ParagraphOutOfRange(ValueError):
    """O juiz apontou um parágrafo que a narrativa não tem."""


def judge_input(path: Path) -> JudgeInput:
    """Lê um registro de C1 (`narrae-baseline`) ou de C2/C3 (`narrae-narrative`)
    e devolve premissa + parágrafos na ordem de leitura. Em C2/C3, a ordem é a
    de `NarrativeRecord.events` (geração), a mesma da planilha dos avaliadores."""
    path = Path(path)
    kind = json.loads(path.read_text(encoding="utf-8")).get("format")
    if kind == "narrae-baseline":
        rec = read_baseline(path)
        paragraphs = rec.paragraphs
    else:
        rec = read_narrative(path).record
        paragraphs = tuple(e.prose for e in rec.events)
    return JudgeInput(
        narrative_id=rec.narrative_id,
        condition=rec.condition,
        generator_model=rec.model,
        premise=rec.premise,
        paragraphs=paragraphs,
    )


def compose_judge_prompt(item: JudgeInput) -> str:
    return JUDGE_PROMPT.format(
        premise=item.premise.strip(), paragraphs=render_paragraphs(item.paragraphs)
    )


def _check_range(verdict: JudgeVerdict, n: int) -> None:
    for flag in verdict.flags:
        if flag.paragraph > n:
            raise ParagraphOutOfRange(
                f"parágrafo {flag.paragraph} apontado, a narrativa tem {n}"
            )


def run_judge(
    item: JudgeInput,
    *,
    judge_model: str,
    log: JsonlCallLog,
    client,
    sleep: Callable[[float], None] = time.sleep,
) -> JudgeRecord:
    """Uma narrativa → um `JudgeRecord`. Toda chamada no escopo `judge` do log."""
    if judge_model == item.generator_model:
        raise ValueError(
            f"{item.narrative_id}: o juiz ({judge_model}) é o próprio gerador"
        )
    prompt = compose_judge_prompt(item)
    last: Exception | None = None
    for attempt in range(1, JUDGE_ATTEMPTS + 1):
        with log.scope(phase="judge", attempt=attempt):
            try:
                verdict = _deliver(
                    lambda: call_llm(
                        prompt, JudgeVerdict, client=client, model=judge_model
                    ),
                    sleep,
                )
                _check_range(verdict, len(item.paragraphs))
            except (json.JSONDecodeError, ValidationError, ParagraphOutOfRange) as exc:
                log.format_error(exc)
                last = exc
                continue
            except NarraeLLMError as exc:  # entrega esgotada: sem veredito
                raise JudgeFailed(f"{item.narrative_id}: entrega esgotada") from exc
        return JudgeRecord(
            narrative_id=item.narrative_id,
            condition=item.condition,
            generator_model=item.generator_model,
            judge_model=judge_model,
            n_paragraphs=len(item.paragraphs),
            attempts=attempt,
            flags=tuple(sorted(verdict.flags, key=lambda f: (f.paragraph, f.type))),
        )
    raise JudgeFailed(f"{item.narrative_id}: formato esgotado") from last


def write_judge(path: Path, record: JudgeRecord) -> None:
    """Temporário ao lado + `os.replace`, como os outros registros."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_judge(path: Path) -> JudgeRecord:
    return JudgeRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))
