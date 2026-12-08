# Revisões da Banca — Proposta de Tese (Pré-defesa)

**Trabalho:** Uma abordagem com filtragem baseada em entropia, perda focal ordinal e ensemble de EfficientNet para classificação do grau ISUP em histopatologia da próstata
**Doutorando:** Washington
**Resultado:** Proposta **aprovada**. As sugestões devem ser incorporadas até a defesa final (previsão citada na banca: ~janeiro).
**Fonte:** transcrição integral da sessão de defesa (`defesa.txt`).
**Pendência:** os três avaliadores informaram que enviarão os PDFs com comentários/balões marcados no texto — este documento cobre o que foi verbalizado, e deve ser conferido contra esses PDFs.

> Observação sobre a transcrição: termos aparecem com erros de reconhecimento de fala. Neste documento foram normalizados: *"PET"* → **patch**, *"capa"* → **kappa**, *"Eficiente Net"* → **EfficientNet**, *"assemble/SEMO"* → **ensemble**, *"Chai/X-Plane"* → **XAI**, *"Graditana"* → **Grad-CAM**, *"clar"* → **CLAHE**, *"green search"* → **grid search**, *"restaiz/risais"* → **resize**, *"HID"* → **HED**, *"Densinete"* → **DenseNet**, *"marco tempo"* → **Macenko**, *"Red Bold"* → **Radboud**, *"Karolins"* → **Karolinska**.

---

## 1. Convergências entre os três avaliadores

Pontos levantados por dois ou mais membros — são os de maior prioridade.

| # | Ponto | Regina | João | Flávio |
|---|-------|:------:|:----:|:------:|
| C1 | Cortar a fundamentação teórica básica demais (pixel, neurônio, MLP, backpropagation, PDI, CNN) | ✔ | ✔ | ✔ |
| C2 | Explicar melhor Gleason × ISUP e a formação da imagem de entrada (conceitos clínicos e do método) | ✔ | ✔ | ✔ |
| C3 | Faltam ilustrações/fluxogramas/pseudocódigo — o que foi explicado bem na apresentação não está no texto | ✔ | ✔ | ✔ |
| C4 | Justificar a escolha da EfficientNet e avaliar outras arquiteturas (inclusive Transformers) | ✔ | ✔ | ✔ |
| C5 | Testar redimensionamento (resize) das imagens de entrada | ✔ | ✔ (via revisão da entrada) | ✔ |
| C6 | Ampliar as métricas reportadas (além de acurácia e kappa) | — | ✔ | ✔ |
| C7 | Trazer para o documento os resultados dos experimentos já feitos (existem 300+ e quase nada está documentado) | ✔ (implícito) | ✔ | ✔ |
| C8 | Fazer validação cruzada | ✔ | — | ✔ |
| C9 | Usar explicabilidade (Grad-CAM / XAI) | — | ✔ | ✔ |
| C10 | Testar data augmentation e balanceamento de fato (hoje só espelhamento) | — | ✔ | ✔ |
| C11 | Detalhar o ensemble (estratégias, desempate, exemplo numérico, ponderação) | ✔ | ✔ | — |

---

## 2. Profa. Regina

Avaliação geral: trabalho robusto, interessante e bem escrito (destacou não ter encontrado erros de português). Parabenizou o candidato e a orientação.

### 2.1 Escrita e conceitos

| # | Recomendação | Detalhe |
|---|---|---|
| R1 | Definir **WSI × patch** antes de usar os termos | Ao citar "trabalhos que usam WSI" e "trabalhos que usam patches", o leitor ainda não sabe a diferença; a distinção só ficou clara na metodologia (e porque ela pesquisou por fora). |
| R2 | Explicar corretamente o **escore de Gleason** e a **graduação ISUP** | O texto traz "a soma" sem explicar o que é somado. Deixar explícito: Gleason pontua **cada lesão** de 1 a 5 pela arquitetura tumoral; a graduação ISUP resulta da **soma dos dois padrões mais frequentes** na biópsia (soma até 10, grupos de 1 a 5, mais o grau 0 quando não há neoplasia). Lesões < 3 não são consideradas pela ISUP; ISUP 1 já é neoplásico (3+3), não apenas o grau 0. |
| R3 | Este é o ponto **crucial** de entendimento do trabalho | Quem vai ler é público de computação/IA, que não domina a parte clínica. Regra prática dada por ela: *"tira o que é básico demais e coloca o que é essencial para quem é da computação entender"*. |
| R4 | **Enxugar a Seção 3.3** (fundamentação) | Remover: processamento digital de imagens (formação da imagem, níveis de cinza), redes neurais artificiais, MLP, backpropagation. Também a definição de CNN (Seções 3.5.2 / 5). Argumento: ao explicar a EfficientNet e a função de perda, esses conceitos aparecem intrinsecamente. |

### 2.2 Método e experimentos

| # | Recomendação | Detalhe / resposta dada na banca |
|---|---|---|
| R5 | Informar os valores de **α e β** da perda combinada (p. 47) | Não constam no texto. Na banca foi informado α = β = 1 (mesmo peso). |
| R6 | Revisar a **escala da perda combinada** | Somar as duas perdas inteiras produz um valor final alto; o esperado seria dividir (média) para manter o valor próximo de 0. Ela aceitou que a tendência de decaimento se mantém, mas pediu que se verifique no código se realmente não há divisão. |
| R7 | Testar diferentes **ponderações** entre as duas perdas | Já está no plano como trabalho futuro (mecanismo bayesiano). Ela considerou promissor dar mais peso à focal loss. |
| R8 | **Testar a focal loss isoladamente** | Nunca foi testada sozinha — foi assumido empiricamente que não superaria a ordinal. Na experiência dela a focal loss sozinha é excepcional e piora quando combinada. É preciso o experimento para tirar a dúvida (hoje viável: ~meio dia por rodada). |
| R9 | Justificar a escolha da **EfficientNet** | Foi escolhida por eficiência de treino (2–3 dias por rodada nos primeiros modelos → hoje 15–20 min/época). Perguntou por que não Transformers ou outras arquiteturas. Já há avaliação em andamento (ex.: ConvNeXt, mas com custo maior). |
| R10 | Testar **redução do tamanho da imagem de entrada** | Nunca avaliado. Reduzir pela metade tende a cortar bastante o tempo com pouco impacto no resultado — e permitiria voltar ao arranjo **7×7**, que visualmente ela achou melhor que o 5×5/6×6 (no 5×5 sobram pedaços com pouca informação). |
| R11 | Fazer **validação cruzada** | Hoje há apenas divisão 85/15 (CV só no grid search de hiperparâmetros); não foi feita por causa do tempo de treino. Se o tempo cair (resize, novo hardware), fazer CV — *"dá mais confiança no teu resultado"*. |

### 2.3 Apresentação dos resultados

| # | Recomendação | Detalhe |
|---|---|---|
| R12 | Levar para o texto o **gráfico do slide 15** (comparação das variantes EfficientNet) | Está apenas como tabela no documento. *"A tabela nem se compara ao gráfico"* — incluir o gráfico **com a explicação verbal dada na apresentação**. |
| R13 | Detalhar o **ensemble por média** com exemplo numérico | Só com texto é impossível entender. Pediu explicitamente: mostrar o vetor de probabilidades, a média por classe (classe 1, classe 2, classe 3...) e como sai a classe final (maior média / > 0,5). |
| R14 | Explicitar o critério de escolha de **uma única estratégia** de ensemble | Ficou claro na fala que, para uso prático, uma estratégia precisa ser fixada a priori (hoje: média) — isso precisa estar escrito. |

---

## 3. Prof. João Otávio

Avaliação geral: gostou muito do trabalho, elogiou os slides e a apresentação (*"o entendimento que tive nos slides em relação ao manuscrito foi surpreendente"*). Confirmou que há ineditismo. Deixou muitos comentários em balões no PDF.

### 3.1 Elementos pré-textuais e escrita

| # | Recomendação |
|---|---|
| J1 | **Título muito extenso** — aceitável para artigo, não para tese; hoje parece um resumo. |
| J2 | **Palavras-chave**: no máximo 5; há cerca de 10 (praticamente todas as etapas do método). |
| J3 | Ajustes no **resumo/abstract** (anotados no PDF). |
| J4 | **Siglas e itálico**: toda palavra em inglês em itálico (ex.: *pipeline*); siglas definidas devem ser usadas — "inteligência artificial" aparece ~10 vezes por extenso, é abreviada e depois a sigla não é mais usada. |
| J5 | **XAI aparece só na lista de siglas** e em nenhum lugar do texto — ou remover da lista, ou (preferível) de fato incorporar explicabilidade ao trabalho. |
| J6 | Escrita **impessoal**: há trechos em primeira pessoa; padronizar ("percebe-se", etc.). |

### 3.2 Introdução, objetivos e lacunas

| # | Recomendação | Detalhe |
|---|---|---|
| J7 | O **primeiro objetivo específico** deve ser investigar/analisar a literatura | Nenhum objetivo específico existe sem observação prévia da literatura — é dela que sai o gap. |
| J8 | Deixar claro o **ineditismo** | A combinação ordinal + focal loss **já existe** (há citação de 2021 no próprio texto); a escrita atual sugere que é criação do candidato. O ineditismo está na **aplicação ao domínio** (câncer de próstata / graduação ISUP) e no conjunto do pipeline — escrever isso explicitamente. |
| J9 | **Trabalhos relacionados em ordem cronológica** | Hoje pula 2023 → 2018 → 2024. A ordem permite ver a evolução dos métodos. |
| J10 | Incluir trabalhos de **2025/2026** | Certamente há publicações recentes sobre a base. |
| J11 | Seção 2.3 (lacunas) — **detalhar ponto a ponto** | O parágrafo do gap está resumido demais: hoje apenas lista os componentes do pipeline. Para cada componente (filtragem por entropia, modelagem ordinal + focal loss, ensemble de EfficientNet), dizer **por que** foi adotado e **como** ele se sobressai frente aos trabalhos relacionados (vários já usaram EfficientNet, patches etc.). Não precisa confrontar artigo por artigo, mas precisa justificar cada escolha. |

### 3.3 Fundamentação teórica

| # | Recomendação |
|---|---|
| J12 | Concorda integralmente com a Profa. Regina: cortar pixel, matriz de pixels, MLP, backpropagation. |
| J13 | **EfficientNet é uma arquitetura de CNN** → deve ser **subseção** de CNN, não seção irmã. |
| J14 | A tabela comparativa das variantes EfficientNet (nº de parâmetros etc.) é boa, mas deve ser **citada como da literatura**, já que não é contribuição original. |

### 3.4 Ilustrações (crítica recorrente)

> *"Tu é o cara de processamento de imagem, tá trabalhando em processamento de imagem, e tu não abusa de ilustração."*

| # | Onde | O que fazer |
|---|---|---|
| J15 | **Filtragem por entropia** | Criar ilustração **ou pseudocódigo**; hoje é só texto e ficou confuso ("uma bagunça de entender"). |
| J16 | **Extração e montagem dos patches** | Mesma coisa: ilustração do processo. A explicação oral foi muito clara — replicar isso visualmente. |
| J17 | **Ensemble** | Há apenas dois parágrafos para uma das contribuições. Criar seção própria com ilustração: três vetores de probabilidade → operação (soft voting / voto majoritário / máximo) → resultado final. Isso resolveria diretamente a dúvida da Profa. Regina. |
| J18 | **Estudos de caso / classes ISUP** | Ilustração com exemplos reais de ISUP 0 a 5, com zoom e as máscaras coloridas — ficou explícito na banca que sem as máscaras é praticamente impossível distinguir visualmente. Usar isso para discutir por que o problema é difícil e a **variabilidade inter e intraobservador**. |
| J19 | **Estudos de caso do ensemble** | Justificar a escolha dos exemplos apresentados e ilustrá-los. |

### 3.5 Imagem de entrada — a crítica principal

| # | Ponto | Detalhe |
|---|---|---|
| J20 | A matriz de patches **destrói a informação geométrica** da WSI | Na transição de um patch para outro há mudança abrupta de morfologia; patches vizinhos na imagem montada podem ser ISUP 0 e ISUP 5 lado a lado — *"isso provavelmente está confundindo a rede"*. |
| J21 | O **preenchimento em branco** gera bordas artificiais | Transição tecido (rosado) → cinza → branco abrupto. As primeiras camadas da CNN, que extraem bordas e geometria, recebem informação inválida e podem tratá-la como determinante. |
| J22 | Alternativas sugeridas | (a) mudar a representação para considerar **apenas pixels válidos**; (b) abordagem de **segmentação antes da classificação** (referência citada: o trabalho que descarta o corte Karolinska); (c) recortar a WSI diretamente em **1536×1536**, aproveitando a imagem inteira sem usar os patches menores — viável agora que há GPU. |
| J23 | Consequência a assumir | Mexer na imagem de entrada **zera o baseline** (a configuração "ótima" da B0 é ótima *para o formato atual*). Ele reconheceu que o baseline atual já está publicado e validado por kappa — mas, para melhorar os resultados, é aí que se deve investir. **Ordem sugerida: primeiro esgotar redes e ensemble, depois mexer na entrada.** |
| J24 | **Grad-CAM / XAI** | Nem que seja só para o baseline: verificar se a rede está olhando o tecido ou as bordas artificiais e os patches excluídos. É o teste que sustenta (ou derruba) a decisão sobre a imagem de entrada, e tem valor para o leitor e para o médico. |
| J25 | **Data augmentation geométrico** tende a não ajudar no formato atual | Rotação/escala sobre "quadrados dentro de um quadrado" não agrega e pode piorar — mais um argumento para revisar a entrada. |
| J26 | **Representação de cor** | Testar espaços de cor além do RGB (HSV, HED, LAB). Citou trabalho recente em que aplicar **CLAHE apenas no canal L** (luminância) do LAB, e reinserir o canal, trouxe os melhores resultados — a luminância concentra a variação de aquisição. (O candidato informou já ter testado ~6–7 espaços em fases anteriores e HED no método atual, sem superar o resultado — isso precisa estar documentado.) |

### 3.6 Seleção de modelos e ensemble

| # | Recomendação | Detalhe |
|---|---|---|
| J27 | Não escolher os backbones **arbitrariamente** | Hoje B0/B3/B7 foram escolhidos sem critério documentado. Metodologia sugerida ("validação de baseline"): fixar hiperparâmetros com uma rede de referência → testar **todas as redes disponíveis (~10 ou mais)** → os melhores viram o ensemble. |
| J28 | Redes a testar | DenseNet, ResNet, Inception, Xception, VGG, **Transformers**. Argumento: os próprios trabalhos relacionados usam outras redes e obtêm bons resultados; e *"EfficientNet é de 2019 — qualquer revisor vai dizer que está defasada"*. |
| J29 | Três EfficientNets **não são complementares** | O que muda entre B0/B3/B7 é largura, profundidade e escala — mesma família, mesma arquitetura. A complementaridade é justamente o princípio do ensemble. Uma combinação ResNet + DenseNet + EfficientNet seria complementar. |
| J30 | Deixar o **experimento decidir** a composição | Teste de ablação; combinações de 2, 3, 5, 7 redes (ímpares para voto). Não é preciso "inventar" justificativa teórica se os testes mostram a melhor combinação. |
| J31 | **Ensemble ponderado** (pendente) | É a estratégia que provavelmente dará o melhor resultado e é barata: depois das predições, tudo é estatística sobre vetores. Atribuir pesos proporcionais ao desempenho individual (já está no plano de novos experimentos do candidato) **e** buscar os pesos por grid search (passos de 0,05) ou **Optuna**. Experiência dele: o grid search zerou o peso de uma das três redes — pode ser o caso aqui também. |
| J32 | Combinar classificadores **fortes e fracos** | Um classificador com acurácia global baixa mas muito bom em uma classe específica (ex.: classe 0) pode elevar o conjunto. Deixar o grid search escolher "os três" e não "os três melhores". |
| J33 | **Voto majoritário**: corrigir e explicitar | O texto explica por "moda" — retirar. Documentar o critério de desempate usado (maior confiança entre os três), reconhecendo que não há definição consolidada na literatura. |

### 3.7 Métricas e resultados

| # | Recomendação | Detalhe |
|---|---|---|
| J34 | **Mais métricas** | Só há três. Incluir F1-score, precisão, revocação, **sensibilidade e especificidade**. Acurácia isolada é "tiro no pé" (acurácia 0,7 com kappa alto). Sensibilidade/especificidade mostram *o que* está sendo acertado e *por que* está errando — e, no contexto clínico, mostram que "não se está matando ninguém". Um revisor do periódico já havia pedido essas métricas (incluídas na versão final do artigo, mas não na tese). |
| J35 | Criar seção com **tudo o que já foi testado** | Durante a arguição o candidato respondeu inúmeras vezes "isso eu já testei" — e nada disso está no documento. Trazer os resultados que validam o pipeline final e, em uma seção à parte, o histórico de experimentos (espaços de cor, backbones, augmentation...). *"Para quem pegar teu trabalho daqui a uns anos e ver que já testou tudo."* |
| J36 | Ampliar a **Tabela 4** (impacto incremental) | Incluir linhas com outras redes e com data augmentation, evidenciando que a base PANDA foi explorada exaustivamente. |
| J37 | **Matrizes de confusão** | A explicação dada oralmente (perda na diagonal compensada por concentração nos elementos adjacentes) precisa estar no texto e na legenda — lendo só a figura, a impressão é de que a perda ordinal piorou o resultado. |
| J38 | **Cronograma** | A tabela de atividades por trimestre está genérica demais ("não dá para dizer que vai reescrever a tese inteira nos três últimos meses") — reorganizar. |

---

## 4. Prof. Flávio

Avaliação geral: teve muitas dúvidas na leitura, boa parte sanada pela apresentação e pelas arguições anteriores. Enviará as anotações do PDF. Enfatizou que muitas sugestões são **possibilidades de investigação** (inclusive para artigos e para outros alunos), não exigências para a defesa final.

### 4.1 Introdução e objetivos

| # | Recomendação | Detalhe |
|---|---|---|
| F1 | Definir **questões de pesquisa** | Fortalece a introdução e ajuda a derivar o objetivo geral. |
| F2 | Tornar o **objetivo geral mensurável** | "Robustez, estabilidade e desempenho dos modelos" é subjetivo. Desempenho de quê — acurácia? redução de falsos negativos? melhora nas classes minoritárias ou nos graus mais altos? Robustez a quê — custo computacional? ruído? Usar termos verificáveis. |
| F3 | Separar **objetivos específicos** de **contribuições** | Os objetivos específicos hoje parecem contribuições. Além disso, as contribuições só aparecem na conclusão — devem estar também na introdução. |
| F4 | Enriquecer a introdução de modo geral (demais anotações no PDF). |

### 4.2 Trabalhos relacionados

| # | Recomendação | Detalhe |
|---|---|---|
| F5 | **Amarrar as duas abordagens** (WSI × patches) | Hoje são dois blocos desconectados: lista de trabalhos, subtópico, outra lista. Fechar a primeira com um resumo de vantagens/limitações, que já justifique a transição para a segunda; repetir na segunda. Toda abordagem tem vantagem e desvantagem — descrever. |
| F6 | Fortalecer **"Limitações da literatura e lacunas de pesquisa"** | Está enxuta demais. *"É onde tu dá o show"*: é ali que se destaca o que há de novo e melhor em relação aos demais. |
| F7 | Incluir **tabela-resumo dos trabalhos relacionados** | Colunas: base utilizada, técnica, **limitações** — **sem resultados** (os resultados ficam na tabela de comparação). Motivo: depois de 5–10 parágrafos o leitor não lembra quais bases e técnicas foram usadas; a tabela permite emendar direto no diferencial proposto. |
| F8 | Cuidado com a **tabela de comparação** | Nela aparecem trabalhos que usam a mesma base (PANDA), a mesma rede (EfficientNet), WSI e ensemble — e com resultado melhor. Sem a justificativa prévia bem feita, a pergunta natural é "qual é a contribuição, então?". A explicação (ex.: avaliação feita em nível de patch) precisa vir **antes**, nos trabalhos relacionados. |

### 4.3 Fundamentação teórica

| # | Recomendação |
|---|---|
| F9 | Concorda com os colegas: não precisa falar de pixel e de neurônio. *"Quem não sabe o que é um pixel não vai conseguir ler esta tese de qualquer forma."* Usar o espaço para detalhar os diferenciais — as funções de perda e o método. |

### 4.4 Filtragem por entropia (ponto que ele mais explorou)

| # | Recomendação | Detalhe |
|---|---|---|
| F10 | **Justificar teoricamente** a filtragem no método e **validar** nos resultados | Hoje há a tabela com as remoções (0/20/50/100%) e a escolha dos 20%, mas sem sustentação. |
| F11 | Alta incerteza **não é necessariamente ruído** | Pode ser caso raro / de baixa frequência / próximo à fronteira de decisão. Em contexto médico, esses são justamente os **casos críticos** — aqueles em que o próprio patologista tem dificuldade. O risco não é remover ruído, é remover informação importante. |
| F12 | Análise amostral das imagens removidas | Hoje há **um único exemplo** (marca de caneta). Pegar ~10% das removidas aleatoriamente e analisar: há artefato visível na lâmina? Apresentar vários exemplos, **com as máscaras pintadas**. |
| F13 | Argumento já disponível a favor | Foi levantado na banca: se todos os casos removidos fossem ruído, remover 100% daria o melhor resultado — e não dá. Isso é evidência de que parte deles é informação legítima e **deve ser discutido no texto**. |
| F14 | Limite reconhecido | A validação por especialista esbarra na variabilidade interobservador; discutir isso explicitamente. Erros discrepantes (0 ↔ 5) são o alvo relevante da análise, não 0 ↔ 1. |

### 4.5 Patches e imagem de entrada

| # | Recomendação | Detalhe |
|---|---|---|
| F15 | Concorda com a crítica do Prof. João sobre o **preenchimento** (zeros/branco) criar bordas. |
| F16 | Conversar com o **Daniel** (mesmo grupo) sobre **overlap** | Ele teve exatamente o mesmo problema de borda ao recortar patches 256×256 sem sobreposição; resolveu com overlap + janela de ponderação por distância ao centro, com ganho relevante. |
| F17 | Explicar/justificar decisões que faltam no texto | Como foi definida a **quantidade de patches**; o que acontece quando a lâmina tem mais ou menos patches do que o padrão; **qual é o tamanho de entrada da rede** (não está no texto — ele chegou a supor que a imagem completa fosse usada). |
| F18 | Testar **redimensionamento** | Se o custo computacional é uma queixa recorrente do trabalho, avaliar entradas menores (mesma sugestão da Profa. Regina). |
| F19 | Validar melhor o que é elencado como **contribuição** | Ex.: a concatenação dos patches em uma imagem 2D deu certo — mas e se fossem empilhados como um **volume** (3D)? Comparar antes de afirmar que a escolha é a melhor. |
| F20 | Justificar a escolha da **EfficientNet** frente a modelos mais atuais, incluindo Transformers. |

### 4.6 Resultados, discussão e conclusão

| # | Recomendação | Detalhe |
|---|---|---|
| F21 | **Posicionamento das tabelas** | As métricas aparecem no texto e a tabela correspondente está duas–três páginas adiante. Aproximar e incorporar melhor ao texto. |
| F22 | **Mais métricas e mais comparações** nas tabelas de resultado (converge com J34). |
| F23 | **Mais exemplos visuais** | Não só na discussão final: incluir exemplos de **sucesso e falha** antes dela, no formato dos estudos de caso (que ficaram bons), e exemplos das imagens **removidas pela filtragem**, com máscara. |
| F24 | Testar **balanceamento clássico** e augmentation | Hoje o balanceamento é tratado só pela função de perda e o augmentation é só espelhamento. Rodar: baseline + balanceamento comum; baseline + focal loss; e **os dois combinados**. Referência da própria banca: baseline kappa ≈ 0,826 e focal ≈ 0,856 — vale ver onde o balanceamento simples chega. |
| F25 | **Coerência na crítica aos outros trabalhos** (dois "tiros no pé") | (a) Critica-se o custo computacional de arquiteturas piramidais com múltiplas CNNs — mas o trabalho também usa múltiplas CNNs e **não apresenta análise de custo**. (b) Critica-se a exclusão do corte Karolinska por "reduzir variabilidade e superestimar resultados" — mas o trabalho também reduz dados, via filtragem. Ajustar o tom e/ou explicitar a diferença (o caso citado elimina a variabilidade **institucional**: treina e valida na mesma instituição). Explicar no texto o que é o corte Karolinska — não está claro para o leitor. |
| F26 | **Análise de custo computacional** | Já que o custo é argumento recorrente do trabalho, medi-lo e reportá-lo. |
| F27 | **Normalização de cor para histopatologia** | Linha de investigação (possivelmente pós-tese / artigo): além da troca de espaço de cor (LUV, HSV), técnicas específicas de normalização de coloração — **Macenko**, **Reinhard**. Reduzem a influência do scanner/protocolo de coloração da instituição, um dos principais fatores de queda de desempenho em imagens não vistas no treino. O Daniel obteve bons resultados com isso. |
| F28 | **Generalização cross-institucional** | Treinar em uma instituição (Radboud) e testar na outra (Karolinska) — a base permite. É uma contribuição forte, mesmo com resultado absoluto baixo: sair de 60% para 65% vale mais do que ir de 89% para 90% fazendo o que todos fazem. Já existem trabalhos que tentam isso na mesma base, com resultados ruins. Hipótese levantada pelo candidato: o fator limitante seria a **ampliação** — investigar técnicas invariantes a escala. |
| F29 | **Discussão em contexto clínico** | Na discussão final (pensando na versão final da tese), ir além das métricas: o que os resultados significam clinicamente — em particular, por que errar de 0 para 1 é diferente de errar de 0 para 5 (que é a razão de ser da modelagem ordinal). |
| F30 | **Ampliar as limitações** na conclusão | Hoje há apenas uma (uso de um único dataset). Acrescentar: ausência de aumento de dados, ausência de validação cruzada, falta de interpretabilidade, risco de a filtragem remover imagens importantes. Elencar limitações não enfraquece o trabalho — mostra ciência delas e abre caminho para trabalhos futuros. |
| F31 | **Fortalecer as contribuições** | As duas primeiras estão ok. As duas últimas — "avaliar diferentes variantes da EfficientNet" e "testar ensemble" — não são contribuições (praticamente todo mundo faz isso): fundir com as demais ou reformular. |

---

## 5. Plano de ação consolidado

### 5.1 Revisão de texto (sem custo computacional — começar por aqui)

- [ ] Reduzir o título; limitar palavras-chave a 5; revisar resumo/abstract. *(J1, J2, J3)*
- [ ] Padronizar itálico em termos em inglês e uso consistente de siglas; remover XAI da lista se não for usada. *(J4, J5)*
- [ ] Converter trechos em 1ª pessoa para escrita impessoal. *(J6)*
- [ ] Definir WSI × patch antes do primeiro uso. *(R1)*
- [ ] Reescrever a explicação de Gleason × ISUP (pontuação da lesão × grupo de graduação; grau 0; ISUP 1 já é neoplasia). *(R2, R3)*
- [ ] Cortar da fundamentação: PDI, pixel, neurônio artificial, MLP, backpropagation, CNN básica. *(R4, J12, F9)*
- [ ] Tornar EfficientNet subseção de CNN; citar a tabela de variantes como da literatura. *(J13, J14)*
- [ ] Introdução: questões de pesquisa; objetivo geral mensurável; separar objetivos específicos de contribuições; trazer contribuições para a introdução. *(F1, F2, F3)*
- [ ] Primeiro objetivo específico = investigar a literatura. *(J7)*
- [ ] Trabalhos relacionados: ordem cronológica, incluir 2025/2026, transições entre as abordagens, tabela-resumo (base/técnica/limitações, sem resultados). *(J9, J10, F5, F7)*
- [ ] Reescrever a seção de lacunas justificando componente por componente e explicitando o diferencial frente a cada limitação. *(J11, F6, F8)*
- [ ] Explicitar o ineditismo real (aplicação da combinação ao domínio), citando que a técnica já existe. *(J8)*
- [ ] Revisar o tom das críticas aos trabalhos relacionados (custo computacional; corte Karolinska) e explicar o que é o corte Karolinska. *(F25)*
- [ ] Documentar α = β = 1 e verificar no código se há normalização da soma das perdas. *(R5, R6)*
- [ ] Documentar o critério de desempate do voto majoritário e remover a explicação por "moda". *(J33)*
- [ ] Documentar como foram definidos o número de patches e o tamanho de entrada da rede. *(F17)*
- [ ] Explicar as matrizes de confusão no texto como foram explicadas oralmente. *(J37)*
- [ ] Reorganizar o cronograma de atividades. *(J38)*
- [ ] Ampliar limitações na conclusão e fortalecer/fundir as contribuições fracas. *(F30, F31)*
- [ ] Acrescentar discussão em contexto clínico. *(F29)*

### 5.2 Ilustrações e figuras

- [ ] Fluxograma ou pseudocódigo da filtragem por entropia. *(J15)*
- [ ] Ilustração da extração e montagem dos patches. *(J16)*
- [ ] Seção de ensemble com ilustração das três estratégias + exemplo numérico dos vetores de probabilidade. *(J17, R13)*
- [ ] Figura com exemplos de ISUP 0–5, com zoom e máscaras. *(J18)*
- [ ] Trazer o gráfico do slide 15 (variantes EfficientNet) com a explicação da apresentação. *(R12)*
- [ ] Exemplos visuais de acerto e erro antes da discussão; exemplos de imagens removidas pela filtragem, com máscara. *(F23, F12)*
- [ ] Aproximar tabelas de resultado do texto correspondente. *(F21)*

### 5.3 Experimentos (nova infraestrutura: 4× L4 24 GB, liberada no departamento)

Prioridade sugerida — na ordem indicada pelo Prof. João, redes e ensemble **antes** de mexer na imagem de entrada:

1. [ ] **Focal loss isolada** (experimento simples e cobrado explicitamente). *(R8)*
2. [ ] **Ponderação α/β** entre as duas perdas (grid search / bayesiano / Optuna). *(R7)*
3. [ ] **Validação de baseline com ~10+ arquiteturas**: DenseNet, ResNet, Inception, Xception, VGG, ConvNeXt, Transformers. *(J27, J28, R9, F20)*
4. [ ] **Ensemble a partir dos resultados**: combinações de 2/3/5/7 redes, incluindo redes complementares (não só EfficientNet), definidas por ablação/grid search. *(J29, J30, J32)*
5. [ ] **Ensemble ponderado** com pesos por desempenho individual e por grid search/Optuna. *(J31)*
6. [ ] **Resize da entrada** (inclusive dentro do grid search) — avaliar tempo × desempenho e a possibilidade de voltar ao arranjo 7×7. *(R10, F18)*
7. [ ] **Data augmentation** além do espelhamento + **balanceamento clássico**, comparado e combinado com a focal loss. *(J25, F24)*
8. [ ] **Grad-CAM / XAI**, ao menos no baseline, para verificar o efeito das bordas artificiais e dos patches. *(J24, F23)*
9. [ ] **Validação cruzada**, viável assim que o tempo de treino cair. *(R11, F10)*
10. [ ] **Análise de custo computacional** do método completo. *(F26)*
11. [ ] **Validação da filtragem por entropia**: análise amostral das removidas, discussão dos casos difíceis × ruído, argumento dos 100%. *(F10–F14)*
12. [ ] **Representação de cor**: espaços alternativos, CLAHE no canal L, normalização Macenko/Reinhard (recuperar e documentar também os testes antigos). *(J26, F27)*
13. [ ] **Revisão da imagem de entrada**: pixels válidos, overlap com janela ponderada, segmentação prévia, ou recorte direto em 1536×1536 — cientes de que isso zera o baseline. *(J20–J23, F15, F16, F19)*
14. [ ] **Generalização cross-institucional**: treinar em Radboud, testar em Karolinska. *(F28)*
15. [ ] **Seção com o histórico de experimentos** já realizados (300+) e tabela de ablação ampliada. *(J35, J36)*
16. [ ] **Métricas adicionais** em todos os resultados: F1, precisão, revocação, sensibilidade, especificidade. *(J34, F22)*

### 5.4 Compromissos assumidos na sessão

- Todas as sugestões foram anotadas e a sessão está gravada; os três avaliadores enviarão os PDFs comentados.
- A nova infraestrutura do departamento (4× L4 24 GB) viabiliza os experimentos; o cadastro de acesso estava pendente junto à TI.
- Conversar com o **Daniel** sobre overlap/janela ponderada e sobre normalização de cor.
