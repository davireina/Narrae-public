"""O corpus do experimento: as premissas de `corpus/premissas.json` nas quatro
variantes (CU = C1 oneshot, `c1o`; C1 = incremental, `c1i`; C2; C3), uma a uma,
reaproveitando `run_variant` de `scripts/run_narrative.py`.

    python scripts/run_corpus.py                    # modelo do .env, as 40
    NARRAE_MODEL=deepseek/deepseek-v4.1-flash python scripts/run_corpus.py --secondary
    python scripts/run_corpus.py --dry-run          # lista o que falta, sem rodar
    python scripts/run_corpus.py --only c01 c02     # subconjunto

Retomável: uma variante com `<id>.json` gravado é pulada. Uma variante que
abortou (sem `.json`) é regerada na próxima execução, nunca substituída por
outra premissa (pré-registro); o log da tentativa abortada é movido para
`<id>.calls.abortN.jsonl` antes, para o log novo não se misturar a ele, e
continua disponível para contar abortos.

O modelo é o de `NARRAE_MODEL` (senão o padrão de `src/llm`), e a saída vai para
`runs/corpus-<modelo>/`, então dois modelos nunca escrevem no mesmo lugar.
`--secondary` restringe às premissas de `sorteio.json["secundario"]`; não
escolhe o modelo. Principal e secundário usam provedores diferentes e podem
rodar em paralelo (dois terminais).

Grava em `<out>/manifest.json` o modelo, o commit do repositório e o horário de
cada execução (material do pré-registro).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dotenv import load_dotenv  # noqa: E402

from src.llm import API_KEY_ENV, request_options, resolve_model  # noqa: E402

EVENTS = 10
DETAIL = "densa"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "src"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("+src-modificado" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"


def archive_aborted(log_path: Path) -> Path | None:
    """Move o log de uma tentativa abortada para `<id>.calls.abortN.jsonl`."""
    if not log_path.exists():
        return None
    stem = log_path.name.removesuffix(".calls.jsonl")
    n = 1
    while (target := log_path.with_name(f"{stem}.calls.abort{n}.jsonl")).exists():
        n += 1
    log_path.rename(target)
    return target


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus" / "premissas.json")
    parser.add_argument("--sorteio", type=Path, default=ROOT / "corpus" / "sorteio.json")
    parser.add_argument("--out", type=Path, default=None,
                        help="padrão: runs/corpus-<modelo>")
    parser.add_argument("--secondary", action="store_true",
                        help="só as premissas sorteadas para o modelo secundário")
    parser.add_argument("--only", nargs="+", default=None, help="ids de premissa")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv()
    model = resolve_model()
    if args.out is None:
        args.out = ROOT / "runs" / f"corpus-{model.replace('/', '_')}"

    premises = json.loads(args.corpus.read_text(encoding="utf-8"))["premissas"]
    if args.secondary:
        chosen = set(json.loads(args.sorteio.read_text(encoding="utf-8"))["secundario"]["ids"])
        premises = [p for p in premises if p["id"] in chosen]
    if args.only:
        premises = [p for p in premises if p["id"] in set(args.only)]

    from run_narrative import VARIANTS, run_variant  # noqa: PLC0415

    jobs = [
        (p, v, f"{p['id']}-{v.suffix}")
        for p in premises
        for v in VARIANTS
        if not (args.out / f"{p['id']}-{v.suffix}.json").exists()
    ]
    print(f"modelo: {model} · opções: {request_options()}")
    print(f"saída: {args.out} · {len(jobs)} variante(s) a rodar")
    if args.dry_run:
        for _, _, nid in jobs:
            print(f"  {nid}")
        return 0
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"{API_KEY_ENV} ausente (coloque no .env ou no ambiente).")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else {"runs": []})
    manifest["runs"].append({
        "started_utc": datetime.now(UTC).isoformat(),
        "model": model,
        "request_options": request_options(),
        "commit": git_commit(),
        "events": EVENTS,
        "corpus": str(args.corpus.relative_to(ROOT)),
        "jobs": [nid for _, _, nid in jobs],
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    run_args = argparse.Namespace(events=EVENTS, detail=DETAIL, out=args.out, genre="")
    failed = []
    for i, (premise, variant, nid) in enumerate(jobs, 1):
        archived = archive_aborted(args.out / f"{nid}.calls.jsonl")
        if archived:
            print(f"\n(log de tentativa abortada arquivado em {archived.name})")
        print(f"\n### {i}/{len(jobs)}")
        run_args.genre = premise["genero"]
        if not run_variant(premise["premissa"], variant, nid, run_args):
            failed.append(nid)

    print(f"\nconcluídas: {len(jobs) - len(failed)}/{len(jobs)}")
    if failed:
        print(f"abortadas (rode de novo para regerar): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
