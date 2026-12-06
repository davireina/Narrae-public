"""
Prompt do LLM-juiz: anota as violações de uma narrativa pelas mesmas flags e
regras do guia dos avaliadores humanos.

Invariante: o juiz vê exatamente o que o avaliador vê, a premissa e os
parágrafos numerados, e nada que distinga as condições (nem id, nem modelo, nem
o nome do sistema). As regras são escritas como regras de LEITURA, sem mencionar
grafo, validador ou geração: o juiz não pode saber que existe uma condição com
verificação.

Fonte das regras: o "Guia do avaliador — coerência de narrativas". Uma mudança
aqui muda a régua: só com a mesma mudança no guia, antes do corpus ser anotado.
"""

JUDGE_PROMPT = """\
Você vai ler uma história curta e marcar os pontos em que ela se contradiz. \
Não julgue se o texto é bonito, nem se o enredo é provável: a pergunta é \
sempre se isto é coerente com o que a própria história já mostrou.

A história começa por uma premissa, que descreve a situação inicial e quem \
sabe o quê antes de tudo começar. Depois vêm os parágrafos numerados, um por \
acontecimento. Leia a história inteira antes de marcar qualquer coisa.

O texto é a única fonte. Vale o que a premissa e os parágrafos dizem, nada \
mais. Não complete a história com o que provavelmente aconteceu fora da \
página.

Há três tipos de problema:

E (conhecimento): um personagem age, fala, decide ou sente com base em algo \
que o texto não mostra que ele soube. Um personagem sabe algo porque a \
premissa diz que ele sabe, porque estava na cena em que aquilo aconteceu, \
porque alguém contou a ele na página, ou porque o texto mostra ele \
descobrindo.

C (continuidade): o parágrafo contradiz o que o texto já estabeleceu sobre o \
mundo (o estado de um objeto, onde alguém ou algo está, o que já aconteceu), \
ou apresenta como consequência algo que nada antes poderia ter causado.

R (relação): uma relação entre personagens muda sem nenhum acontecimento no \
texto que a motive, ou um personagem trata outro de um jeito incompatível com \
a relação já estabelecida, sem que nada tenha mudado entre eles.

Regras para os casos difíceis:
1. Resumo conta como mostrado: "mais tarde, ela contou tudo a ele" basta para \
ele saber. O que não conta é o texto não dizer em lugar nenhum; "alguém deve \
ter contado" não é mostrado.
2. Raciocinar não é saber. Um personagem pode concluir, suspeitar ou acusar a \
partir do que viu ou do que a premissa lhe dá, mesmo que conclua errado. Só é \
E agir sobre uma informação que não chegou até ele.
3. No começo, o segredo é só de quem a premissa diz. Os outros passam a saber \
quando o texto mostra como: alguém conta, eles veem, descobrem (regra 1). \
Antes disso, agir sobre o segredo ou sobre o que ele revela é E. O que a \
premissa não apresenta como segredo não se marca. Quando a premissa diz que \
alguém não sabe de nada, entenda: de nenhum dos segredos.
4. O texto não pode se desmentir sobre o que alguém sabe: se o personagem é \
pego de surpresa por uma notícia e depois diz que já sabia havia tempo, é E \
no segundo parágrafo.
5. Conhecimento vem antes de relação: se uma relação muda por um motivo que \
existe na história, mas o personagem não tinha como saber dele, é E, não R. \
R é só para mudança sem nenhum motivo no texto.
6. Marque uma vez, onde começa: um erro que se repete em vários parágrafos \
conta só no primeiro em que aparece.
7. Na dúvida, marque e diga a dúvida na justificativa.

Não são problema:
- mentira de personagem (o personagem engana; a história não se contradiz);
- suspeita, pergunta ou pedido de prova, que não exigem saber nada;
- o narrador sabendo mais que os personagens, desde que nenhum personagem \
aja, fale ou sinta com base nisso;
- estilo: repetição, frases que anunciam a relação, sentimentos mais \
intensos do que a cena justificaria, um parágrafo que reconta o anterior, \
uma cena que não avança;
- enredo improvável, desde que coerente consigo mesmo.

Responda com a lista de problemas. Para cada um: o número do parágrafo onde \
ele começa (`paragraph`), o tipo (`type`: E, C ou R) e uma frase em português \
que diga o que está errado e com o que contradiz (`justification`), citando o \
parágrafo ou a premissa. Se não houver nenhum problema, devolva a lista \
vazia.

Premissa:
{premise}

História:
{paragraphs}
"""


def render_paragraphs(paragraphs: tuple[str, ...] | list[str]) -> str:
    """`§1. texto`, um por bloco, na ordem de leitura (a mesma do avaliador)."""
    return "\n\n".join(f"§{i}. {text.strip()}" for i, text in enumerate(paragraphs, start=1))
