"""Uma narrativa em qualquer condição, com gravação: o log JSONL de todas as
chamadas e, se a narrativa terminar, o registro (`NarrativeRecord` em C2/C3,
`BaselineRecord` em C1).

    python scripts/run_narrative.py "premissa" --events 8 --id p01 --condition C2
    python scripts/run_narrative.py "premissa" --condition C1 --mode incremental
    python scripts/run_narrative.py "premissa" --events 8 --id p01 --all

`--all` roda a mesma premissa nas quatro variantes (C1 oneshot, C1 incremental,
C2 e C3) com ids `<id>-c1o`, `<id>-c1i`, `<id>-c2`, `<id>-c3`; uma variante que
aborta não impede as outras. No artigo, `c1o` é a condição CU e `c1i` é C1.

Grava `<out>/<id>.calls.jsonl` sempre e `<out>/<id>.json` só se não abortar.
C2/C3 têm retry e fallback: só entrega esgotada (ou bootstrap esgotado)
interrompe; ao fim, imprime o resumo das tentativas. C1 só tem retry de entrega
e, no oneshot, de contagem de parágrafos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

from src.baseline import run_baseline  # noqa: E402
from src.llm import API_KEY_ENV  # noqa: E402
from src.loop import NarrativeAborted, recording_client, run_narrative  # noqa: E402
from src.runlog import JsonlCallLog, write_baseline, write_narrative  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _retry_log import summary  # noqa: E402


class Variant(NamedTuple):
    suffix: str
    condition: str
    mode: str | None


VARIANTS = (
    Variant("c1o", "C1", "oneshot"),
    Variant("c1i", "C1", "incremental"),
    Variant("c2", "C2", None),
    Variant("c3", "C3", None),
)


def baseline_summary(path: Path) -> str:
    """Resumo do log de C1: chamadas e contagens de parágrafos recusadas."""
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    calls = sum(x["type"] == "call" for x in lines)
    formats = [x["error"] for x in lines if x["type"] == "format_error"]
    text = f"C1: {calls} chamada(s), {len(formats)} recusa(s) por contagem de parágrafos"
    return text + "".join(f"\n  - {e}" for e in formats)


def run_variant(
    premise: str,
    variant: Variant,
    narrative_id: str,
    args: argparse.Namespace,
    make_client: Callable = recording_client,
) -> bool:
    """Roda e grava uma variante; devolve False se abortou."""
    log_path = args.out / f"{narrative_id}.calls.jsonl"
    common = {
        "n_events": args.events,
        "narrative_id": narrative_id,
        "genre": args.genre,
        "detail": args.detail,
    }
    label = variant.condition + (f" {variant.mode}" if variant.mode else "")
    print(f"\n===== {narrative_id} ({label}) =====")
    with JsonlCallLog(log_path) as log:
        try:
            if variant.condition == "C1":
                record = run_baseline(
                    premise, mode=variant.mode, log=log, client=make_client(log), **common
                )
            else:
                record = run_narrative(
                    premise,
                    condition=variant.condition,
                    log=log,
                    client=make_client(log),
                    **common,
                )
        except NarrativeAborted as exc:
            report = baseline_summary(log_path) if variant.condition == "C1" else summary(log_path)
            print(f"!! {exc}\n{report}\nlog: {log_path}")
            return False

    out = args.out / f"{narrative_id}.json"
    if variant.condition == "C1":
        write_baseline(out, record)
        paragraphs, report = record.paragraphs, baseline_summary(log_path)
    else:
        write_narrative(out, record)
        paragraphs, report = [e.prose for e in record.events], summary(log_path)
    for i, text in enumerate(paragraphs, 1):
        print(f"\n[{i}] {text}")
    print(f"\n{report}\nnarrativa: {out}\nlog: {log_path}")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("premise")
    parser.add_argument("--events", type=int, default=8)
    parser.add_argument("--id", default="manual")
    parser.add_argument("--genre", default="")
    parser.add_argument("--detail", default="")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--condition", choices=("C1", "C2", "C3"), default="C3")
    parser.add_argument("--mode", choices=("oneshot", "incremental"), default=None,
                        help="só para C1 (obrigatório nela)")
    parser.add_argument("--all", action="store_true",
                        help="as quatro variantes do piloto, ids com sufixo")
    args = parser.parse_args(argv)
    if not args.all:
        if args.condition == "C1" and args.mode is None:
            parser.error("C1 exige --mode oneshot ou --mode incremental")
        if args.condition != "C1" and args.mode is not None:
            parser.error("--mode só vale para C1")
    return args


def main(argv: list[str] | None = None, make_client: Callable = recording_client) -> int:
    args = parse_args(argv)
    load_dotenv()
    if make_client is recording_client and not os.environ.get(API_KEY_ENV):
        sys.exit(f"{API_KEY_ENV} ausente (coloque no .env ou no ambiente).")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.all:
        jobs = [(v, f"{args.id}-{v.suffix}") for v in VARIANTS]
    else:
        chosen = next(
            v for v in VARIANTS if v.condition == args.condition and v.mode == args.mode
        )
        jobs = [(chosen, args.id)]

    failed = [nid for v, nid in jobs if not run_variant(args.premise, v, nid, args, make_client)]
    if failed:
        print(f"\nabortadas: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
