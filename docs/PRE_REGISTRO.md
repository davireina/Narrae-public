# Pré-registro - Narrae

Nov 6, 2026

Este documento fixa hipóteses, condições, medidas e análises antes de qualquer narrativa do corpus ser lida. Mudanças depois do travamento são reportadas como desvios.

## Hipóteses e predições

- **H1.** A configuração com apenas as camadas causal e relacional (C2) produz menos violações de coerência do que a linha de base sem camadas estruturadas (C1).
- **H2.** A inclusão da camada epistêmica (C3) reduz as violações em relação à condição com apenas as camadas causal e relacional (C2).
- **Predição de concentração.** A redução de H2 se concentra nas violações de conhecimento (flag E).

As duas hipóteses são direcionais. Ambas são testadas **somente pela anotação** (humana e, se aceito, do juiz), nunca pelo analisador de invariantes: em C3 o validador já recusou todas as violações declaradas, então contar violações declaradas seria circular.

## Condições

| Condição | O que é | Papel |
| --- | --- | --- |
| C1 | Linha de base: geração evento a evento, com a mesma janela de continuidade de C2/C3 (3 prosas) e a mesma definição de evento do gerador de delta, sem camadas estruturadas | **Linha de base de H1**: humanos e juiz |
| C2 | Camadas causal e relacional; sem a camada epistêmica **como bloco**: estado mostrado ao gerador, campos do schema, regras de prompt e verificação (cortes listados em `src/llm/prompts/c2.py`) | H1 e H2 |
| C3 | Sistema completo: três camadas, 9 invariantes, retry informado e fallback | H2 |
| CU | Chamada única: a narrativa inteira numa chamada, sabendo o total de eventos | Exploratória: humanos e juiz, fora dos testes de H1/H2 |

Nos arquivos do corpus e no código, as condições aparecem como `c1i` (C1, geração incremental), `c1o` (CU, geração em chamada única), `c2` e `c3`.

O estilo da prosa é idêntico nas quatro variantes (recortado byte a byte do mesmo prompt). Entre C2 e C3 muda só a camada epistêmica. Por isso H2 mede a camada inteira (representação, prompt e verificação); a parcela da verificação é reportada à parte, de forma descritiva, pelas recusas epistêmicas no log de C3.

A CU sabe o total de eventos e escreve com o texto inteiro à vista, vantagem de planejamento que C1, C2 e C3 não têm.

## Modelos e configuração

| Papel | Modelo | Critério de escolha | Quando foi fixado |
| --- | --- | --- | --- |
| Gerador principal | `google/gemini-3.8-flash` | Técnico: entrega do delta pelo protocolo forçado, latência, custo | 17/10, antes do piloto |
| Gerador secundário | `deepseek/deepseek-v4.1-flash` | Comportamento do validador no piloto (os invariantes recusam deltas e o protocolo se cumpre sem fallback); só o log foi usado, nunca a coerência | 2/11, no piloto |
| Juiz | `openai/gpt-6.1-terra` | Família diferente dos dois geradores; cumpre o protocolo de saída estruturada | 6/11, antes do corpus |

- Todas as chamadas via OpenRouter, tier `flex`, raciocínio `low`, `require_parameters` nas chamadas estruturadas.
- **Temperatura:** o padrão do provedor, não fixada, como em todo o piloto. O padrão pode mudar do lado do provedor; o horário de cada rodada fica no `manifest.json`.
- O secundário nunca substitui o principal: divergência entre os dois é reportada, não escolhida.

## Corpus

**Premissas.** 40, em `corpus/premissas.json`: 14 de fantasia, 13 de drama e 13 de ficção científica, com 72 a 106 palavras, redigidas por Claude (Opus 5.5) e revisadas pelo autor só contra o critério. Todas atendem às quatro exigências de densidade epistêmica:

1. pelo menos dois segredos com conjuntos de conhecedores diferentes;
2. ao menos um segredo compartilhado e ao menos um de um só personagem;
3. saber parcial (alguém sabe parte de um segredo);
4. dependência plantada (alguém precisa saber de algo antes de agir, e a premissa não diz como vai saber).

Têm ainda pelo menos dois eixos relacionais, uma relação que um segredo mudaria, um prazo próximo, 4 a 6 personagens nomeados e um lugar nomeado. Nenhum nome se repete, nem com o piloto, e nenhum núcleo de conflito aparece mais de 3 vezes. A densidade é uniforme por desenho: o corpus testa a arquitetura sob carga epistêmica, não o efeito da carga. As premissas seguem um molde fixo (prazo, segredos, saber parcial, quem precisa saber) para controlar essa carga.

**Geração.** Cada premissa nas quatro variantes, com **10 eventos** por narrativa, por `scripts/run_corpus.py` (o comprimento foi fixado por desenho: espaço para escalonar dois segredos além da janela de 3, limitado pela carga de anotação). O gerador secundário roda as quatro variantes nas 8 premissas sorteadas.

**Tentativas.** Em C2 e C3: até 3 tentativas semânticas por evento (recusa do validador, formato, referência fora do elenco), com a mensagem de retry na seguinte; esgotadas, o evento é o fallback mínimo ("{nome} espera, sem agir."). A falha de entrega do provedor tem orçamento próprio (3 chamadas, esperas de 5 e 20 s); esgotada, a narrativa é interrompida. Em C1 há só retry de entrega e, na CU, também de contagem de parágrafos.

**Abortos e exclusões.** Narrativa interrompida é **regerada** com a mesma premissa, nunca substituída nem descartada; o log da tentativa abortada é guardado e os abortos são reportados. Eventos de fallback ficam no corpus e na anotação.

**Momento da geração.** A rodada começou em 6/11 às ~19h40, antes do travamento deste documento. Nenhuma narrativa do corpus foi lida até o travamento; o commit e o horário de cada rodada estão no `manifest.json`.

## Medidas

**Primária: violações de coerência por narrativa.** Número de pares (parágrafo, tipo) distintos entre as flags (E, C e R somadas) marcadas pela régua do guia dos avaliadores: cada problema conta uma vez, no parágrafo onde começa, e dois problemas do mesmo tipo no mesmo parágrafo contam uma vez, como no voto do juiz, de modo que as duas fontes medem a mesma coisa. As duplicatas são reportadas. Duas fontes:

- **Humana:** no subconjunto, a média das contagens dos dois avaliadores da narrativa.
- **Juiz:** em todas as narrativas, a contagem do voto de maioria.

**Por classe.** As mesmas contagens separadas por E, C e R, para a predição de concentração e a análise por classe. A flag C é mais larga que os invariantes causais do sistema: inclui continuidade de estado (objetos, lugares), que o grafo não modela, porque é a incoerência que H1 afirma.

**Secundária: peso dramático.** Um item de 1 a 5 por narrativa, só humano ("quanto acontece de relevante nesta história?"), na mesma passada da anotação. É a guarda contra uma condição ter menos violações por arriscar menos.

**Descritivas, sem teste:**

- em C3: recusas por classe de invariante e por tentativa, correções e fallbacks (o log);
- em C2 e C3: violações declaradas pelos invariantes sobre os grafos gravados e casos não verificáveis;
- custo, latência, falhas de entrega e abortos por condição e por modelo;
- ablação do acoplamento em C3 (exploratória): os **deltas recusados em C3**, reverificados sem `check_relational_epistemic_coupling`, e não os grafos finais, que o satisfazem por construção. As recusas que passariam sem o invariante são as atribuíveis só a ele. Não há rodada extra de geração.

## Anotação humana e cegamento

**Desenho.** 3 avaliadores (A, B e C), 2 por narrativa, 32 narrativas por pessoa. O subconjunto humano são as **12 primeiras premissas** da ordem sorteada em `corpus/sorteio.json` (semente 20261106, estratificada por gênero: 4 de fantasia, 4 de drama e 4 de ficção científica), nas **quatro variantes** (C1, CU, C2 e C3): 48 narrativas. Os pares (A,B), (A,C) e (B,C) recebem 4 premissas cada; cada pessoa entra em 2 pares, ou seja, 8 blocos de 4 narrativas. Dentro de cada par, as premissas alternam quem as tem na primeira metade da lista, de modo que a regra da anotação incompleta abaixo vale. As premissas 13 a 40 ficam só com o juiz. A chave é `corpus/chave.json`. A CU entra com os humanos porque é o texto mais fluente, onde um juiz leniente com fluência erraria mais, e porque o peso dramático só é medido por humanos.

**Material.** O guia do avaliador (definições, 7 regras, exemplos do piloto e uma história de treino com gabarito) e uma planilha por avaliador. A regra 3 do guia e do juiz esclarece que, quando a premissa diz que alguém não sabe de nada, isso vale para todos os segredos. Cada problema é uma linha: história, parágrafo, tipo e justificativa. Cada história tem ainda "sem problemas" e a nota de peso dramático. Estimativa: 10 a 14 minutos por narrativa, cerca de 5,5 a 7,5 horas por avaliador. Prazo: 13/11, com entrega parcial pedida em 10/11.

**Cegamento.** O avaliador vê as quatro versões de uma premissa num bloco, em ordem embaralhada, com códigos sem marca da condição, e o texto das quatro normalizado para o mesmo formato. Não sabe quais métodos existem nem qual é o do autor. O autor não avalia: conhece as assinaturas das condições e é autor das hipóteses; anotou o piloto como conjunto de desenvolvimento.

**Cegamento parcial, declarado.** C2 e C3 tendem a encerrar o parágrafo anunciando a relação (cerca de 6 em 8 parágrafos no piloto), o que pode distinguir C1 das outras duas. A correção por prompt não funcionou e foi revertida. C2 e C3 têm o mesmo tique, então o cegamento da comparação de H2 não é afetado.

**Concordância.** α de Krippendorff nominal entre os dois avaliadores, na unidade (narrativa, parágrafo, tipo): presença ou ausência da flag.

**Anotação incompleta.** Cada avaliador faz blocos inteiros, numa sessão só, então o que pode faltar são premissas inteiras, nunca uma condição solta, e a falta não favorece nenhuma condição. A ordem dos blocos é montada de modo que cada premissa esteja na primeira metade da lista de um dos seus dois avaliadores: se todos pararem na metade, cada premissa ainda tem uma leitura. Regras:

- premissa com um só avaliador: entra na análise com a contagem dele; sai da concordância humano × humano;
- premissa sem avaliador: sai do subconjunto humano, e o n é reportado;
- bloco incompleto: descartado para aquele avaliador;
- se menos da metade das narrativas do subconjunto tiver as duas leituras, o κ é reportado com intervalo de confiança e a validação do juiz é declarada fraca.

## LLM-juiz e critério de aceitação

**Configuração.** `openai/gpt-6.1-terra`, raciocínio `low`, prompt em `src/llm/prompts/judge.py` (as mesmas flags e regras do guia, como regras de leitura, sem id, condição, modelo ou mecanismo). O juiz vê só a premissa e os parágrafos numerados, igual ao avaliador. Cada narrativa é julgada em **3 rodadas independentes**, e o veredito é a **maioria**: uma marcação (parágrafo, tipo) entra se aparece em pelo menos 2 das 3 (`scripts/vote_judge.py`). O juiz julga todas as narrativas: as quatro variantes do principal e as do secundário.

**Por que maioria.** Na calibração, duas rodadas da mesma configuração concordaram em só cerca de 50% das marcações. Uma rodada só seria ruidosa demais. A maioria não depende de parâmetro do provedor.

**Calibração (conjunto de desenvolvimento, 16 narrativas do piloto, gabarito escrito por Claude).** Com a configuração travada, o voto teve precisão 0,83 e sensibilidade 0,71 contra o gabarito (0,79 contando só a presença de problema, sem o tipo); duas rodadas independentes concordaram em 0,71 das marcações, contra 0,50 com raciocínio `medium`. O juiz confunde o tipo num caso estável (marca R onde a regra 5 pede E). Por isso a **contagem total** pelo juiz é a medida das hipóteses, e a análise por classe usa a classificação humana como referência; a do juiz é reportada ao lado, como secundária.

**Critério de aceitação (relativo).** Na unidade (narrativa, parágrafo, tipo), nas 48 narrativas do subconjunto:

- κ humano × humano: κ de Cohen entre os dois avaliadores de cada narrativa, agregado.
- κ juiz × humano: média do κ de Cohen do juiz contra cada um dos dois avaliadores.

O juiz é aceito se **κ juiz × humano ≥ κ humano × humano**, isto é, se ele concorda com os avaliadores pelo menos tanto quanto eles concordam entre si. Aceito, H1 e H2 são testadas nas 40 premissas pelo juiz, e o subconjunto humano é reportado ao lado como confirmação. Não aceito, H1 e H2 ficam só no subconjunto humano (n = 12), declarado como de baixo poder.

**Por que relativo, e não o limiar de 0,75 previsto antes.** Um limiar fixo pode ser inalcançável se os próprios humanos concordarem menos que isso em flags sutis de conhecimento; então o juiz seria recusado mesmo sendo tão bom quanto um avaliador. A troca foi decidida em 6/11, antes de qualquer anotação e de qualquer leitura do corpus. Se o κ humano × humano ficar abaixo de 0,40, a medida inteira é declarada pouco confiável, qualquer que seja a fonte.

**Viés por condição.** Além do κ global, o κ juiz × humano é reportado por condição. Uma diferença grande entre condições indica erro sistemático do juiz, que enviesaria H1/H2 mesmo com κ global aceitável.

**Agregação do κ.** O κ humano × humano é agrupado sobre todas as unidades (narrativa, parágrafo, tipo) com duas leituras, com a leitura do avaliador de menor letra de um lado; o κ juiz × humano é agrupado sobre os pares formados pelo juiz e cada uma das leituras humanas. O agrupamento dispensa escolher qual avaliador é o "primeiro" de cada narrativa, já que os pares de avaliadores variam; o α, que não depende da ordem, sai ao lado. Intervalo de 95% por bootstrap sobre as premissas. Narrativa com uma só leitura sai do κ humano × humano e entra no κ juiz × humano com a leitura que tem.

## Análise estatística

**Testes principais.** Unidade: a premissa (pareamento das condições na mesma premissa). Medida: violações por narrativa.

| Hipótese | Comparação | Teste |
| --- | --- | --- |
| H1 | C2 < C1 | Wilcoxon pareado, unilateral |
| H2 | C3 < C2 | Wilcoxon pareado, unilateral |

Correção de Holm-Bonferroni sobre os dois testes, com α familiar de 0,05: o menor p é comparado a 0,025 e o outro a 0,05. Diferenças nulas são descartadas (procedimento de Wilcoxon), e o número de empates é reportado. Tamanho de efeito: correlação rank-biserial, calculada pela fórmula, e diferença de Hodges-Lehmann com intervalo de 95% por bootstrap sobre as premissas (2000 réplicas, percentis), o mesmo mecanismo do κ; o intervalo clássico, pela distribuição do Wilcoxon, fica impreciso com os empates da média de dois avaliadores.

**p do Wilcoxon.** Distribuição exata por troca de sinais quando há até 20 pares com diferença não nula (o subconjunto humano, onde a média de dois avaliadores produz muitos empates e a aproximação normal é ruim), e aproximação normal com correção de empates acima disso (o juiz, n = 40). O método de cada teste é reportado.

**Poder.** Com 40 premissas, o primeiro teste de Holm tem poder de cerca de 0,79 para d = 0,5 e 0,58 para d = 0,4 (aproximação por t pareado). Com 12 (só humanos), cerca de 0,24 para d = 0,5 e 0,58 para d = 0,8, na mesma aproximação: sem o juiz aceito, o teste só detectaria efeitos grandes. O desenho só detecta efeitos de d ≳ 0,5; muitos zeros e empates reduzem ainda mais o poder do Wilcoxon.

**Leitura com o peso dramático.** H1 e H2 valem em **sentido forte** só se a condição de menos violações não tiver peso dramático significativamente menor que a comparada (Wilcoxon pareado bilateral, α = 0,05, sobre as médias humanas). Se tiver, o resultado é reportado como "menos violações, com menos acontecimentos".

**Predição de concentração.** Para H2, a diferença C2 − C3 separada por classe (E, C, R), com o Wilcoxon de cada uma reportado fora da família de Holm. A predição se confirma se a maior redução for em E.

**Secundário (8 premissas, só juiz, exploratório):**

1. cada recusa do validador em C3, classificada pelo log como correção honesta, omissão ou declaração excessiva retirada;
2. a taxa de flags E em C2 × C3.

**Exploratórias, sem correção:** CU × C3 em violações (humanos no subconjunto, juiz nas 40) e em peso dramático (humanos), ambas bilaterais; estratificação por gênero; ablação do acoplamento. Classes que o sistema não detecta por construção (esquecimento, morte de personagem, ordem no mesmo instante) dão zero no analisador, e zero ali não é evidência.

**Software:** Python 3.13, com NetworkX 3.7 (grafos das camadas), Pydantic 2.13 (esquemas), SciPy 1.18 e statsmodels 0.15 (testes e correção de Holm) e krippendorff 0.9 (α); o código da análise é versionado no repositório. O `pingouin`, previsto no rascunho, foi substituído pelo `krippendorff`, porque nem o `scipy`, nem o `pingouin`, nem o `statsmodels` calculam o α de Krippendorff.

## Limitações

- as premissas e o gabarito de calibração foram escritos por um LLM (Claude), revisados pelo autor;
- um modelo principal; o secundário é exploratório, com 8 premissas;
- solidez não é completude: o validador verifica só o que o delta declara, e o que escapa por omissão é exatamente o que a anotação mede;
- a temperatura dos geradores é o padrão do provedor;
- com 3 avaliadores, o subconjunto humano tem 12 premissas e cada par de avaliadores é fixo (cada pessoa divide premissas com só duas outras).
