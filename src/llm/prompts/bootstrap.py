"""Prompt de inicialização: recebe a premissa e devolve o `Bootstrap` por function
calling forçado: elenco, fatos iniciais com quem os conhece e relações iniciais.

Composição: `BOOTSTRAP_PROMPT.format(premise=...)`, feita pelo CHAMADOR; `premise`
é o único placeholder e o guia de relações entra por concatenação.

É o único ponto em que o modelo CRIA o mundo. O validador cobre a forma (nomes
únicos, citações a entidades declaradas, ids reservados, ao menos um CHARACTER)
e o estado inicial (eixo ocupado duas vezes, gate CHARACTER em `known_by`);
rejeição de partida é `BootstrapRejected`. O resto é MITIGAÇÃO por prompt:

- elenco completo: o que o bootstrap não declara o delta não consegue citar.
  Completude não é checável, só pedível; por isso lugares e objetos entram.
- todo fato inicial com ao menos um conhecedor: fato que ninguém sabe só pode
  ser descoberto depois como fato NOVO de mesmo conteúdo. É decisão de prompt;
  o schema continua aceitando fato que ninguém sabe.
- `about` não é `known_by`: `about` define as entidades ativas.
- conteúdo de fato em primeira ordem: quem sabe vai em `known_by`, não no texto.
- estado, não enredo: fato inicial que é jogada da trama consome a história.
- relações: dirigidas, simétrica exige as duas direções, um estado por eixo e
  par; `relation_type` com exemplos NÃO fechados (`_shared.py`).
- com premissa curta o modelo tende a inventar hostilidade e passado; as regras
  de fatos, relações e `entity_type` trazem o critério concreto.
"""

from src.llm.prompts._shared import RELATION_GUIDE

BOOTSTRAP_PROMPT = (
    "Você inicializa o mundo de uma narrativa a partir de uma premissa. "
    "Descreva o ESTADO DE PARTIDA, o mundo antes do primeiro evento, "
    "preenchendo `entities` (elenco), `facts` (fatos iniciais) e `relations` "
    "(relações iniciais). Não conte a história nem escreva eventos: o "
    "primeiro movimento da trama fica para o primeiro evento.\n"
    "\n"
    "Premissa:\n"
    "{premise}\n"
    "\n"
    "Elenco (`entities`):\n"
    "- O elenco é FECHADO: depois desta etapa nenhuma entidade pode ser "
    "criada, e os eventos só conseguem citar quem estiver aqui. Declare "
    "todos os personagens e também os lugares, objetos e organizações que a "
    "premissa menciona ou que a história provavelmente vai envolver. Não "
    "acrescente figurantes sem papel na premissa.\n"
    "- `name` é como a entidade aparece na prosa: um nome próprio ou uma "
    "descrição curta e natural, nunca um rótulo como \"Personagem 1\". Os "
    "nomes são únicos, e toda citação em `facts` e `relations` repete o nome "
    "exatamente, com a mesma grafia. Liste primeiro o personagem central.\n"
    "- `entity_type`: `character` só para indivíduos que sentem, sabem e agem "
    "por conta própria (pessoas e criaturas). Lugares, objetos, documentos "
    "e grupos (uma colônia, uma empresa, uma tripulação, uma cidade) são "
    "`non_character`, mesmo quando a premissa diz que agem. Só um "
    "`character` pode saber algo.\n"
    "\n"
    "Fatos iniciais (`facts`):\n"
    "- Cada fato é algo VERDADEIRO no mundo antes do primeiro evento, "
    "escrito como afirmação completa, que se entende sozinha, com os nomes "
    "das entidades. Não é suspeita, boato nem opinião, e não é uma jogada "
    "da trama: o que acontece na história vem depois, nos eventos.\n"
    "- `content` diz o que é verdade no mundo, nunca o que alguém sabe "
    "(\"a chave está no sótão\", não \"Ana sabe que a chave está no sótão\"). "
    "Quem sabe vai em `known_by`.\n"
    "- `known_by`: os personagens que já sabem o fato desde o início. Todo "
    "fato inicial precisa de ao menos um conhecedor, porque um fato que "
    "ninguém sabe não pode ser descoberto depois (um segredo tem um só "
    "conhecedor). Só `character` entra aqui.\n"
    "- `about`: as entidades de que o fato trata, o assunto, e não quem o "
    "conhece. Só as que realmente importam para o fato.\n"
    "- `id`: um rótulo curto e único para o fato (por exemplo, "
    "\"f_chave\").\n"
    "- Poucos fatos: só o que a premissa estabelece ou implica. Premissa "
    "curta pede estado curto: segredos, passado, motivos e o modo como "
    "alguém chegou até ali são história, e ficam para os eventos.\n"
    "\n"
    "Relações iniciais (`relations`):\n"
    "- Uma relação vai de `source` para `target` e não é inferida na "
    "direção oposta: se vale nos dois sentidos, escreva as duas. Vínculo "
    "não correspondido (A confia em B, B não confia em A) é legítimo.\n"
    "- Declare só o que a premissa estabelece ou implica: um cargo implica "
    'hierarquia, "irmãos" implica parentesco. Afeto, desconfiança e '
    "hostilidade só entram se a premissa os diz; sem isso o par começa "
    "neutro, e os eventos decidem.\n"
    "\n"
    + RELATION_GUIDE
)
"""`{premise}` = a premissa do usuário. Único placeholder (`str.format`): o
texto acima não pode ter outras chaves."""
