"""O LLM-juiz sobre narrativas gravadas: uma chamada por narrativa, pela régua do
guia dos avaliadores (`src/llm/prompts/judge.py`).

    export NARRAE_MODEL=openai/gpt-6.1-terra
    python scripts/run_judge.py runs/corpus-google_gemini-3.8-flash
    python scripts/run_judge.py corpus/piloto --out runs/judge-piloto   # calibração

Aceita pastas (lê os `*.json` de narrativa) e arquivos. Ids repetidos entre as
entradas são recusados (dois corpus têm os mesmos ids): um corpus por `--out`. O
juiz é o modelo de `NARRAE_MODEL`; a narrativa gerada pelo mesmo modelo é
recusada. Grava `<out>/<id>.judge.json` e o log `<out>/<id>.judge.calls.jsonl`;
retomável (o que já tem `.judge.json` é pulado). Padrão de saída:
`runs/judge-<modelo>/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.judge import JudgeFailed, judge_input, run_judge, write_judge  # noqa: E402
from src.llm import API_KEY_ENV, request_options, resolve_model  # noqa: E402
from src.loop import recording_client  # noqa: E402
from src.runlog import JsonlCallLog  # noqa: E402

NARRATIVE_FORMATS = ("narrae-baseline", "narrae-narrative")


def narrative_files(inputs: list[Path]) -> list[Path]:
    """Os registros de narrativa entre os caminhos dados, em ordem de nome."""
    found: list[Path] = []
    for item in inputs:
        candidates = sorted(item.glob("*.json")) if item.is_dir() else [item]
        for path in candidates:
            try:
                kind = json.loads(path.read_text(encoding="utf-8")).get("format")
            except (json.JSONDecodeError, OSError, AttributeError):
                continue
            if kind in NARRATIVE_FORMATS:
                found.append(path)
    return found


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="padrão: runs/judge-<modelo>")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv()
    judge_model = resolve_model()
    out = args.out or ROOT / "runs" / f"judge-{judge_model.replace('/', '_')}"
    items = [judge_input(p) for p in narrative_files(args.inputs)]
    dup = sorted(i for i, n in Counter(i.narrative_id for i in items).items() if n > 1)
    if dup:
        sys.exit(f"ids repetidos entre as entradas ({', '.join(dup[:8])}…): o veredito de uma "
                 "sobrescreveria o da outra. Rode cada corpus com o seu --out.")
    same = [i.narrative_id for i in items if i.generator_model == judge_model]
    if same:
        sys.exit(f"o juiz ({judge_model}) gerou {len(same)} das narrativas: {', '.join(same)}")
    todo = [i for i in items if not (out / f"{i.narrative_id}.judge.json").exists()]
    print(f"juiz: {judge_model} · opções: {request_options()}")
    print(f"saída: {out} · {len(todo)} de {len(items)} narrativa(s) a julgar")
    if args.dry_run:
        for i in todo:
            print(f"  {i.narrative_id} ({i.condition}, {len(i.paragraphs)} §)")
        return 0
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"{API_KEY_ENV} ausente (coloque no .env ou no ambiente).")

    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for n, item in enumerate(todo, 1):
        with JsonlCallLog(out / f"{item.narrative_id}.judge.calls.jsonl") as log:
            try:
                record = run_judge(
                    item, judge_model=judge_model, log=log, client=recording_client(log)
                )
            except JudgeFailed as exc:
                print(f"[{n}/{len(todo)}] !! {exc}")
                failed.append(item.narrative_id)
                continue
        write_judge(out / f"{item.narrative_id}.judge.json", record)
        tipos = " ".join(f"§{f.paragraph}{f.type}" for f in record.flags) or "sem problemas"
        print(f"[{n}/{len(todo)}] {item.narrative_id}: {tipos}")

    if failed:
        print(f"\nsem veredito (rode de novo): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
