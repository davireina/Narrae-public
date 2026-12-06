"""
Sorteios do corpus Narrae (pré-registro).

Uso: python scripts/sorteio_corpus.py corpus/premissas.json > corpus/sorteio.json

Dois sorteios independentes, ambos estratificados por gênero e com semente fixa:

1. ordem_humana: as 40 premissas numa ordem em que todo prefixo é
   aproximadamente balanceado por gênero (os gêneros se intercalam na proporção
   14/13/13). O subconjunto humano são as 12 primeiras (3 avaliadores).
2. secundario: 8 premissas para o modelo secundário (DeepSeek), 3/3/2 ou
   próximo disso, sorteio independente do primeiro.

O resultado depende só da semente e da lista de ids: rodar de novo dá a mesma
saída.
"""

import json
import random
import sys
from collections import defaultdict

SEED = 20261106
N_HUMANO = 12
N_SECUNDARIO = 8


def _por_genero(premissas):
    grupos = defaultdict(list)
    for p in premissas:
        grupos[p["genero"]].append(p["id"])
    for ids in grupos.values():
        ids.sort()
    return dict(sorted(grupos.items()))


def ordem_estratificada(premissas, rng):
    """Embaralha dentro de cada gênero e intercala pela proporção.

    A cada passo escolhe o gênero mais "atrasado" em relação à sua cota
    proporcional (menor razão sorteados/total); empate resolvido pelo rng.
    """
    grupos = _por_genero(premissas)
    for ids in grupos.values():
        rng.shuffle(ids)
    total = {g: len(ids) for g, ids in grupos.items()}
    usados = dict.fromkeys(grupos, 0)
    ordem = []
    while len(ordem) < sum(total.values()):
        candidatos = [g for g in grupos if usados[g] < total[g]]
        menor = min(usados[g] / total[g] for g in candidatos)
        empatados = [g for g in candidatos if usados[g] / total[g] == menor]
        g = rng.choice(sorted(empatados))
        ordem.append(grupos[g][usados[g]])
        usados[g] += 1
    return ordem


def main(path):
    premissas = json.load(open(path, encoding="utf-8"))["premissas"]
    genero = {p["id"]: p["genero"] for p in premissas}

    rng_humano = random.Random(SEED)
    ordem = ordem_estratificada(premissas, rng_humano)

    rng_sec = random.Random(SEED + 1)
    secundario = sorted(ordem_estratificada(premissas, rng_sec)[:N_SECUNDARIO])

    def contagem(ids):
        c = defaultdict(int)
        for i in ids:
            c[genero[i]] += 1
        return dict(sorted(c.items()))

    saida = {
        "semente": SEED,
        "ordem_humana": ordem,
        "subconjunto_humano": {"ids": ordem[:N_HUMANO], "generos": contagem(ordem[:N_HUMANO])},
        "secundario": {"semente": SEED + 1, "ids": secundario,
                       "generos": contagem(secundario)},
    }
    json.dump(saida, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main(sys.argv[1])
