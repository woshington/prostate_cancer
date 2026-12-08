# Resultados — notas de apresentação

## 01. Do estudo preliminar à campanha principal

Apresentação restrita aos resultados. Os valores do estudo preliminar e da campanha principal foram obtidos sob protocolos distintos; as diferenças são descritivas, não estimativas causais de ganho. Não há análise de tempo ou recursos computacionais.

Fonte na tese: Capítulo 5 · Estudo preliminar, campanha principal e estudos de caso

## 02. O que pode ser comparado entre as duas fases?

Não apresentar o contraste entre fases como uma ablação. A filtragem e a formulação de perda foram avaliadas com EfficientNet-B0 no estudo preliminar. A campanha principal selecionou arquitetura e hiperparâmetros em validação e avaliou o teste independente.

Fonte na tese: Seções 5.2–5.4 · Estudo preliminar e otimização por família

## 03. Remover mais amostras difíceis reduziu o QWK

Os percentuais incidem sobre as hard samples, e não sobre todas as lâminas. Nesta triagem a remoção foi aplicada apenas aos folds de ajuste, com 707 hard samples. Os cenários 0% e 20% tiveram resultados próximos; 50% e 100% foram descartados. No treinamento completo, 20% superou 0% em valores pontuais.

Fonte na tese: Tabela: QWK de validação por cenário de remoção

## 04. A formulação híbrida obteve o melhor resultado preliminar

Não interpretar a ordenação das linhas como isolamento causal de cada efeito. Os intervalos da tabela original se sobrepõem. Na BCE com remoção, o ganho pontual de accuracy foi de 4,6 pontos percentuais em relação ao baseline. A híbrida atingiu QWK 0,856 e accuracy 0,669.

Fonte na tese: Tabela: impacto incremental das estratégias na EfficientNet-B0

## 05. A perda ordinal concentrou os erros em graus vizinhos

A redistribuição das confusões explica por que o QWK pode aumentar mesmo quando a accuracy cai. A diagonal isolada não resume a gravidade ordinal dos erros. A imagem foi reutilizada da tese, sem alterar seus valores.

Fonte na tese: Figura: matrizes de confusão dos modelos com BCE e perda ordinal

## 06. Duas escolhas preliminares chegaram à campanha principal

Na campanha principal, a filtragem removeu 180 lâminas, aproximadamente 2% do treinamento completo: 142 dos folds de ajuste e 38 da validação. A proporção de remoção não foi otimizada por arquitetura. A ativação do termo ordinal passou a integrar a busca.

Fonte na tese: Seções: conclusões do estudo preliminar e análise transversal da perda

## 07. EfficientNet-B1 teve o maior QWK pontual no teste

Seleção por validação, não por teste. Sobreposição dos intervalos não demonstra equivalência. Os resultados não estabelecem uma separação clara entre os melhores modelos das famílias. EfficientNet-B1 também liderou a validação com QWK 0,893.

Fonte na tese: Tabela: desempenho da melhor arquitetura de cada família

## 08. Seis métricas descrevem a EfficientNet-B1

QWK: IC 95% [0,872; 0,909]. Accuracy: 0,731. Adjacent accuracy: 0,945. As métricas macro atribuem o mesmo peso aos seis graus ISUP. Erros não adjacentes correspondem a 1 − adjacent accuracy: 5,5% das lâminas.

Fonte na tese: Tabelas: teste da EfficientNet e comparação entre famílias

## 09. A busca manteve o termo ordinal em 11 de 24 arquiteturas

A análise de erros não adjacentes na validação, excluindo colapsos, foi semelhante entre configurações com e sem o termo: 6,3% versus 6,4%. A codificação cumulativa é comum às configurações. A atribuição do efeito ao termo de distância requer ablação controlada. A busca limitada e a semente compartilhada restringem a conclusão.

Fonte na tese: Tabela: frequência de seleção do termo ordinal

## 10. Os graus intermediários concentram a dificuldade

Valores extraídos das matrizes da seção de comparação entre famílias. A EfficientNet-B1 tem recall 0,455 no ISUP 2. As matrizes usam três casas decimais na tese; a apresentação arredonda para duas. A distribuição das confusões é semelhante entre famílias.

Fonte na tese: Figura: matrizes de confusão das melhores arquiteturas no teste

## 11. Os limiares clínicos mostram compromissos diferentes

A EfficientNet-B1 combina sensitivity 0,866 com specificity 0,941. DenseNet-201 apresenta sensitivity 0,901 e specificity 0,907. Os intervalos se sobrepõem; a escolha clínica depende da consequência dos falsos negativos e falsos positivos. O estudo preliminar não reportou estas métricas.

Fonte na tese: Tabela: sensitivity e specificity das melhores variantes nos limiares clínicos

## 12. As alternativas de cor não mostraram ganho consistente

Quatro famílias avaliadas; Swin não foi incluída. As cores alternativas reutilizam hiperparâmetros selecionados em RGB e pesos pré-treinados em imagens naturais. Não afirmar que RGB venceu cada comparação pontual: ConvNeXt-Tiny teve HED 0,876 versus RGB 0,869. Não houve ganho consistente; 16 das 20 alternativas foram significativamente inferiores conforme a análise do capítulo.

Fonte na tese: Tabela: desempenho sob diferentes codificações de cor

## 13. Reduzir a resolução prejudicou a graduação

As três variantes usam grade 6 × 6. A sobreposição disponível veio de execução anterior com busca própria que selecionou os mesmos hiperparâmetros de referência. O intervalo pareado da sobreposição inclui zero; o do redimensionamento é inteiramente negativo. A variante redimensionada mantém 36 regiões selecionadas de 49 candidatas; não representa 49 regiões na entrada.

Fonte na tese: Tabela: desempenho sob diferentes composições da entrada

## 14. O ensemble intrafamília reúne EfficientNet-B1, B7 e B6

Intrafamília = três melhores variantes da família de melhor desempenho, escolhidas pelo kappa de validação. Cada membro produz as cinco probabilidades cumulativas P(ISUP ≥ k); a média é feita limiar a limiar e decodificada pela soma das probabilidades acima de 0,5. Os pesos derivados do kappa de validação ficam entre 0,332 e 0,335, por isso weighted mean produz as mesmas predições que mean. Os membros compartilham família, pipeline, dados e perda; diferem em escala da rede e hiperparâmetros, o que limita a diversidade.

Fonte na tese: Tabela: membros do ensemble e pesos de ponderação

## 15. O ensemble interfamílias reúne a melhor variante de cada família

Interfamílias = melhor variante de cada uma das cinco famílias pelo kappa de validação: EfficientNet-B1, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201. A B1 é o único membro comum às duas composições. Pesos entre 0,199 e 0,202: weighted mean difere de mean em uma única lâmina de teste. Na validação, inter (0,899) e intra (0,898) diferem em 0,001; a tese adotou a intrafamília por usar três redes em vez de cinco. A comparação inter × intra que segue é descritiva.

Fonte na tese: Tabela: membros do ensemble e pesos de ponderação

## 16. Combinar modelos trouxe melhorias pontuais pequenas

Intrafamília: EfficientNet-B1, B7 e B6. Interfamílias: B1, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201. A seleção foi feita pela validação. O QWK pontual de 0,896 da composição interfamílias não demonstra superioridade estatística. A composição intrafamília foi adotada com três membros.

Fonte na tese: Tabela: desempenho das composições de ensemble no teste

## 17. O melhor valor de teste não pode definir a estratégia

A média foi selecionada como estratégia de operação; a escolha não deve usar o maior valor observado no teste. Weighted vote foi a pior regra fixa sem viés na validação e teve ΔQWK positivo no teste; selecioná-la por esse resultado usaria o teste para seleção. A validação de meta-aprendizes foi estimada por validação cruzada em cinco folds. O stacking não deve ser comparado como se seu kappa de validação fosse estimado do mesmo modo das regras fixas.

Fonte na tese: Tabela: desempenho das oito estratégias de combinação

## 18. 116 correções e 102 novos erros: saldo de 14 lâminas

A média corrigiu 116 erros da B1, mas errou 102 lâminas que a B1 acertava. Nas 883 lâminas em que os três membros acertavam não introduziu erro. Os erros não adjacentes passaram de 88 para 81; este contraste descritivo não substitui o intervalo pareado. ΔQWK = −0,001 [−0,011; 0,009]. Diferenças por arredondamento explicam QWK 0,892 nos dois modelos.

Fonte na tese: Seção: análise de complementaridade do ensemble

## 19. 883 lâminas com acerto unânime, 216 com erro unânime

Nos extremos o ensemble apenas repete os membros: nas 883 lâminas de acerto unânime não introduziu erro; nas 216 de erro unânime acertou apenas 3. O efeito da média aparece nas 488 lâminas disputadas (1 ou 2 membros corretos). Quando dois acertam, a média acerta 88%; quando apenas um acerta, recupera 21,6%.

Fonte na tese: Seção: análise de complementaridade do ensemble; predições de teste

## 20. Erros unânimes concentram-se nos graus intermediários

Acerto unânime domina ISUP 0 e 1 (80,6% e 64,7%) e cai para cerca de um quarto no ISUP 2. O erro unânime é máximo no ISUP 2 (28%) e fica entre 17% e 22% nos graus 3 a 5. Nas 216 lâminas de erro unânime, 102 são Karolinska e 114 Radboud; nas 883 de acerto unânime, 506 e 377. Na interfamílias o padrão se repete: erro unânime máximo no ISUP 2 (22%) e acerto unânime dominante no ISUP 0 (76%).

Fonte na tese: Predições de teste dos membros do ensemble intrafamília

## 21. Os 216 erros unânimes não podem ser corrigidos pela média

Em 145 das 216 lâminas os três membros predizem o mesmo grau errado. Essas lâminas respondem por 68 dos 81 erros não adjacentes do ensemble (84%). Em 137 o ensemble subestima o grau e em 76 superestima. Em 66, uma lâmina clinicamente significativa (ISUP ≥ 2) recebe ISUP ≤ 1. Nenhuma regra de agregação sobre esses três membros recupera um sinal que nenhum deles produz.

Fonte na tese: Predições de teste dos membros do ensemble intrafamília

## 22. Mais famílias reduzem o erro unânime, não o saldo

Com cinco famílias, o erro unânime cai de 216 para 161 lâminas e o mesmo grau errado em todos cai de 145 para 74: a diversidade de arquitetura existe. Mas o acerto unânime também cai (883 para 723), e o saldo de correções sobre a B1 fica semelhante (+14 e +11). Os erros não adjacentes passam de 88 (B1) para 81 (intra) e 77 (inter). Os grupos unânimes não são comparáveis em tamanho, pois ter cinco membros torna a unanimidade mais difícil.

Fonte na tese: Predições de teste das composições intrafamília e interfamílias

## 23. 119 lâminas são erradas por todos os sete modelos

Das 216 lâminas com erro unânime na intrafamília, a média interfamílias acerta 34: trocar de composição recupera parte delas. Mas 119 lâminas são erradas por todos os sete modelos distintos das duas composições (B1, B7, B6, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201). As médias intra e inter divergem em 265 lâminas; a intra acerta sozinha 114 e a inter 111, por isso o efeito líquido é quase nulo. No grupo de erro unânime da inter, 46 lâminas ISUP ≥ 2 recebem ISUP ≤ 1.

Fonte na tese: Predições de teste das composições intrafamília e interfamílias

## 24. Dois extremos examinados com Grad-CAM e oclusão

Os casos são ilustrativos, não uma amostra representativa do desempenho. Caso 1 representa o grupo de 216 erros unânimes: ISUP 5 (Gleason 5+5) predito como 0 por todos. Caso 3 representa o grupo de 883 acertos unânimes: ISUP 1 (Gleason 3+3). Os outros dois casos da tese (erro adjacente corrigido pela média e discordância) ficam como apoio; o caso 4 aparece adiante. Na interfamílias: o caso 1 continua errado (ResNet-18 e DenseNet-201 sobem só para ISUP 1); o caso 4 passa a ser acertado, porque ConvNeXt-Tiny, Swin-Base e DenseNet-201 predizem ISUP 5. O Grad-CAM existente cobre apenas os membros da intrafamília.

Fonte na tese: Tabela: predições nos estudos de caso

## 25. ISUP 5 foi classificado como ISUP 0 por todos os membros

P(ISUP ≥ 1) = 0,18 (B1), 0,21 (B7), 0,03 (B6); P(ISUP ≥ 5) entre 0,00 e 0,06. Os três membros acendem poucos focos glandulares na coluna esquerda; o recorte mais à esquerda da segunda linha é o que mais sustenta o grau esperado nos três (oclusão em azul escuro). Nenhum dos 36 recortes muda o grau de qualquer membro quando ocluído; a maior queda do grau esperado do ensemble é 0,081 sobre base 0,236 e a maior alta, 0,029. Se houvesse um foco de padrão 5 diluído por tecido benigno, ocluir o benigno elevaria o grau. A hipótese mais compatível é que os focos de alto grau não estão nos 36 recortes selecionados ou não são reconhecidos. Isso não confirma erro de anotação.

Fonte na tese: Seção: caso 1 — erro clinicamente grave; figura XAI do caso 1

## 26. ISUP 1 foi classificado corretamente pelos três membros

P(ISUP ≥ 1) = 0,81 (B1), 0,98 (B7), 0,93 (B6); P(ISUP ≥ 2) = 0,25, 0,17, 0,13: longe do ponto de decisão. Os três membros destacam o mesmo recorte no canto superior direito, nos dois limiares, e a oclusão dele é a que mais reduz o grau esperado do ensemble (−0,099). Ainda assim, nenhum dos 36 recortes muda o grau de algum membro: a evidência de Gleason 3 está distribuída em muitos recortes, como mostra a máscara de anotação (lesão extensa e homogênea).

Fonte na tese: Seção: caso 3 — concordância unânime; figura XAI do caso 3

## 27. Os membros olham para as mesmas regiões — no acerto e no erro

O ponto comum dos dois casos é que a atenção dos três membros coincide, o que é coerente com a baixa diversidade medida pela dupla falha. No acerto unânime isso gera uma decisão robusta; no erro unânime, gera um erro robusto. A diferença não está na regra de agregação, mas na presença de evidência de alto grau nos recortes. Grad-CAM é evidência de atribuição, não validação causal.

Fonte na tese: Seções: casos 1 e 3; tabela de oclusão

## 28. Mesma região, probabilidades diferentes no último limiar

O limiar ISUP ≥ 5 tem probabilidades aproximadas de 0,45 na B1, 0,07 na B7 e 0,54 na B6; na média é 0,354. A tese interpreta a discordância como diferença na probabilidade do último limiar, apesar de atenção à mesma região. Isso motiva estudar calibração; o estudo de caso não valida uma estratégia de calibração.

Fonte na tese: Seção: caso 4 — discordância entre modelos; figura XAI do caso 4

## 29. A atribuição Grad-CAM se concentrou no tecido

A razão atribuição/área no tecido ficou entre aproximadamente 1,40 e 1,45. Junções ficaram abaixo de 1; isso não constitui garantia geral de ausência de atalhos. Nenhuma lâmina da amostra tinha posições de padding, por isso esse componente não sustenta inferência. Grad-CAM oferece evidência de atribuição, não validação causal nem diagnóstico clínico.

Fonte na tese: Figura: atribuição Grad-CAM relativa à área das regiões do mosaico

## 30. Os resultados são competitivos, com protocolos diferentes

Valores reproduzidos do capítulo de resultados, sem nova revisão bibliográfica. Xiang et al.: 0,931 no conjunto interno e 0,801 na avaliação externa. Kabir et al. usa anotações em nível de pixel e a coorte Radboud. Bhattacharyya 2024 equilibra classes antes da divisão, alterando o cenário de avaliação. PANDA/SICAPv2 e protocolos distintos impedem atribuir as diferenças somente ao método.

Fonte na tese: Tabela: comparação do método com trabalhos recentes

## 31. O avanço observado não equivale a um efeito isolado

O QWK e a accuracy do estudo preliminar não foram obtidos sob o mesmo protocolo da campanha. Descritivamente, B1 menos baseline BCE: +0,066 em QWK e +13,9 pontos percentuais em accuracy; B1 menos híbrida preliminar: +0,036 e +6,2 pontos percentuais. Esses deltas não são estimativas causais. As métricas ausentes não foram reconstruídas nem imputadas.

Fonte na tese: Estudo preliminar; tabelas de teste individual e ensemble

## 32. O que a campanha confirmou — e o que revisou

Encerrar com as decisões apoiadas pelos resultados: remoção moderada, EfficientNet-B1 como melhor individual pontual, RGB e resolução nativa, média como agregação simples sem ganho demonstrado em QWK. Diferenciar codificação ordinal do termo de distância na perda. O estudo de caso grave mostra que selecionar evidência representativa da lâmina permanece uma limitação.

Fonte na tese: Síntese do capítulo 5 · Comparação com o estudo preliminar

