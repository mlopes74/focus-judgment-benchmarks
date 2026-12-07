<!-- Copia do registro do projeto (hipoteses e desenho de cada etapa, com adendos datados). Unica alteracao em relacao ao original: na linha do nowcast (etapa P1) foi retirada uma comparacao com um manuscrito nao publicado. Nenhuma hipotese, amostra ou criterio foi alterado. As datas citadas sao as dos commits do repositorio de trabalho dos autores, que nao e publico; o historico esta disponivel com o autor correspondente. -->

# Pré-registro — viés do Focus

Cada seção é fixada **antes** de ver os resultados da etapa. Desvios posteriores ficam em `DECISOES.md` e são marcados como exploratórios.

---

## Etapa P1 — Piloto IPCA anual (fixado em 2026-11-25, antes de qualquer M calculado)

**Pergunta.** Quanto do viés do Focus para o IPCA anual vem do julgamento do mercado (o afastamento do caminho mecânico), e quanto desse julgamento se materializa (β)?

**Previsão avaliada.** Mediana do Focus anual do IPCA (`focus_anual.parquet`, todos os respondentes, base de 30 dias) para o ano A, no snapshot t.

**Snapshots.** Último dia com Focus em cada mês m, de jan/2002 a dez/2025. Anos-alvo A ∈ {Y, Y+1}, onde Y é o ano de t: h_A = A − Y ∈ {0, 1}. Só entram alvos com A ≤ 2025.

**Informação em t (tempo real).**
- IPCA mensal (SGS 433) de jan/1996 até m−1. O IPCA de m−1 sai no mês m, antes do fim do mês. O IPCA não é revisado.
- Nowcast: mediana do Focus mensal (`focus_mensal_ipca.parquet`) para o mês m, no mesmo dia t. A história é estendida com ela.

**Contrafactuais.** Cada modelo prevê as variações mensais de m+1 até dez/A, partindo da história ancorada.
- `chronos2`: amazon/chronos-2, zero-shot, mediana.
- `timesfm25`: google/timesfm-2.5-200m-pytorch, zero-shot, mediana (configuração-padrão do model card).
- **M** = média de `chronos2` e `timesfm25`.
- `naive`: a variação mensal média dos 12 meses até m (com o nowcast), repetida em todo o horizonte. Equivale a prever a inflação de 12 meses que está correndo.
- `ar1`: AR(1) com médias sazonais (dummies de mês), estimado por OLS em janela móvel de 120 meses até m.
- O IPCA anual previsto é ∏(1 + π_mês/100) − 1 sobre jan–dez de A, usando o realizado nos meses conhecidos, o nowcast em m e a previsão nos meses seguintes. Compor as medianas mensais é uma aproximação, aceita para o piloto.

**Realizado.** y = IPCA de jan–dez de A, composto do SGS 433.

**Sinal.** s = −1: no IPCA, prever abaixo do realizado é otimista. Otimismo = s(F − y) = y − F. J = s(F − M) = M − F.

**Estimativas.**
1. Decomposição: média de y − F = média de y − M + média de J, por h_A e por modelo.
2. β em y − M = β(F − M) + u, sem intercepto, por h_A, para M e para cada contrafactual isolado.
3. β separado para J > 0 e J ≤ 0 (h_A = 1).
4. Correção em tempo real: λ = 0,5 fixo e λ̂_t estimado com alvos já realizados em t (janela crescente, mínimo de 36 observações, limitado a [0, 1]). Compara o MAE com o do Focus.

**Inferência.** As previsões para o mesmo ano-alvo se sobrepõem (até 24 snapshots por alvo). Erro-padrão principal: cluster por ano-alvo (cerca de 24 clusters). Conferência: Newey-West com 24 defasagens na série ordenada por t. Regressão conservadora: uma observação por (ano-alvo, h_A), a média dos snapshots. Reportar o n de linhas e o n de anos-alvo.

**Hipóteses.**
- H1: β < 1 contra M em h_A = 1 (teste unilateral, 5%).
- H2: média de J > 0 em h_A = 1, ou seja, o julgamento aumenta o otimismo.
- H3: β < 1 também contra `naive` e `ar1`, os contrafactuais que não podem estar contaminados.

**Contaminação.** Erro do contrafactual nos anos de choque (A = 2002, 2015, 2021) para cada modelo contra `naive` e `ar1`. Um modelo fundacional que "acerte" muito melhor esses anos é suspeito.

**Exploratório já previsto.** Recortes por gestão do BC, por h em meses, e a versão sem ancoragem no nowcast.

**Fora do piloto.** Selic, câmbio, Top-5, outros modelos fundacionais, "volta à meta".

### P1 — revisão v2 (2026-11-25, decisão do PI depois da rodada-teste; ver DECISOES.md)

Estas mudanças foram feitas **depois** de ver a rodada-teste. Por isso o texto as declara assim, e a versão original fica como comparação.
- **β principal:** y − M = α + β(F − M) + u. α é o viés constante; β = 1 significa que o afastamento do Focus em relação a M se realiza por inteiro. **Comparação:** a especificação sem intercepto do artigo (o β original acima).
- **H1 v2:** β < 1 na especificação com intercepto, contra M, em h_A = 1. **H3 v2:** idem contra `naive` e `ar1`. **H4 (nova):** α > 0, ou seja, um viés constante que o julgamento não explica.
- **Inferência de β:** wild cluster bootstrap por ano-alvo, com pesos de Webb (6 pontos), restrito sob H0 β = 1, 9.999 réplicas e semente 0. O EP por cluster com t(G−1) é reportado junto.
- **H2:** teste unilateral de J > 0, com t(G−1).
- **Corte por sinal de J:** só com pelo menos 10 anos-alvo; caso contrário, "n.d.". É reportado como instabilidade, não como evidência.
- **Robustez da janela:** tudo de novo com snapshots desde jan/2006, quando o AR(1) já tem os 120 meses de janela.
- **Choques:** erro médio e erro absoluto médio. A célula 2002/h_A=1 não existe por construção, porque os snapshots começam em 2002.

---

## Etapa P2 — Selic de fim de ano: Focus × curva DI × contrafactual mecânico (fixado em 2026-11-25, antes de qualquer M, D ou resultado calculado)

**Pergunta.** O viés do Focus para a Selic de fim de ano vem do julgamento do mercado, ou seja, do afastamento do caminho mecânico M? Esse julgamento se materializa (β)? E o Focus acrescenta informação além da curva DI (D), que também é precificada pelo mercado?

**Previsão avaliada.** F = mediana do Focus anual da Selic (`focus_anual.parquet`, indicador Selic: meta de fim de ano, todos os respondentes) para o ano A no snapshot t.

**Snapshots.** t = último dia com Focus anual da Selic no mês m, de jan/2002 a dez/2025. A ∈ {Y, Y+1}, h_A = A − Y, com A ≤ 2025. Ficam de fora as células com h_meses = 12(A−Y) + 12 − mês(t) = 0 (dezembro para o próprio ano), porque nelas o valor já está conhecido.

**Realizado.** y = meta Selic (SGS 432) em 31/dez/A.

**Informação em t (tempo real).** Meta Selic (SGS 432), que não é revisada. Contexto mensal: a meta no último dia de cada mês, de jan/2000 a m−1, mais a meta no dia t, que entra como valor de m.

**Contrafactuais mecânicos** (prevêem o nível de fim de mês e tomam o passo h_meses, que corresponde a dez/A):
- `chronos2` (amazon/chronos-2) e `timesfm25` (google/timesfm-2.5-200m-pytorch, configuração do model card): zero-shot, mediana. **M** é a média dos dois.
- `naive`: sem mudança, ou seja, a meta em t.
- `ar1`: AR(1) nas variações mensais da meta, com intercepto, por OLS em janela de 120 meses até m, acumulado até dez/A.

**Benchmark de mercado: curva DI (D).**
- Fonte: arquivo de taxas referenciais da B3 (`TS{aammdd}`, pesquisa por pregão), curva `PRE` (DI × pré). Os vértices vêm em dias corridos, dias úteis e taxa ao ano em base 252, na data t; se o arquivo de t estiver vazio, usa-se o pregão útil anterior.
- Interpolação flat-forward: log do fator de desconto linear em dias úteis. Os dias úteis de uma data são interpolados linearmente nos pares (dias corridos, dias úteis) dos vértices.
- D_bruto = taxa a termo nos últimos 10 dias úteis de A, isto é, entre du(31/dez/A) − 10 e du(31/dez/A).
- **D = D_bruto + (meta_t − r_1,t)**, onde r_1,t é a taxa do vértice mais curto. Esse termo converte CDI em meta usando o spread observado em t.
- O prêmio de prazo **não** é removido: o viés de D é um resultado a reportar, e não um ajuste a fazer.
- Robustez: termo nos 21 dias úteis seguintes a 31/dez/A.

**Sinal.** Por convenção s = −1, como no IPCA: prever a Selic abaixo do realizado é ser "otimista/dovish". Erro do Focus: y − F. Para um benchmark B ∈ {M, D, naive, ar1, chronos2, timesfm25}: J_B = B − F, com a decomposição exata y − F = (y − B) + J_B.

**Estimativas** (por h_A, amostras de 2002 em diante e de 2006 em diante, inferência como na revisão v2 do P1):
1. Decomposição y − F = (y − B) + J_B para cada B.
2. β principal: y − B = α + β(F − B) + u para B ∈ {M, D, naive, ar1, chronos2, timesfm25}. Comparação: a versão sem intercepto. O EP é por cluster de ano-alvo com t(G−1), junto com o wild cluster bootstrap (Webb, 9.999 réplicas, semente 0, restrito sob β = 1).
3. Encompassing: y − D = α + β_F(F − D) + β_M(M − D) + u, com EP por cluster.
4. Acurácia: MAE e RMSE de F, D, M, naive e ar1. Teste de diferença de erro absoluto contra F: média por ano-alvo e t(G−1).
5. Corte por sinal de J_M, só com pelo menos 10 anos-alvo. Correção λ (0,5 e λ̂ em tempo real, com alvos A < ano(t)), como no P1.

**Hipóteses** (h_A = 1, 5%):
- H1: β < 1 contra M (unilateral, wild).
- H2: média de J_M ≠ 0 (bilateral; não há prior de direção para a Selic).
- H3: média de J_D = D − F > 0 (unilateral): a curva fica acima do Focus por causa do prêmio de prazo.
- H4: β_F > 0 no encompassing (unilateral): o Focus tem informação além da curva.
- H5: MAE(F) < MAE(M) (unilateral).

**Contaminação.** Erro médio e erro absoluto médio de cada modelo nos anos de virada: A = 2008, 2016, 2020, 2021, 2022. Um modelo fundacional que acerte essas viradas muito melhor que `naive` e `ar1` é suspeito.

**Exploratório já previsto.** Recorte por gestão do BC, Top-5, h em meses, e D sem o ajuste de spread.

---

## Etapa P2b: câmbio de fim de ano, Focus × dólar a termo × contrafactual mecânico (fixado em 2026-11-25, antes de calcular qualquer M, D ou resultado)

**Pergunta.** O viés do Focus para o câmbio de fim de ano vem do julgamento do mercado, isto é, do afastamento em relação ao caminho mecânico M? Esse julgamento se realiza (β)? O Focus acrescenta informação além do dólar a termo (D) e ganha do passeio aleatório?

**Previsão avaliada.** F é a mediana do Focus anual do câmbio, em R$/US$ de fim de ano, de todos os respondentes (`focus_anual.parquet`, indicador `Cambio`), para o ano A no snapshot t. Que é fim de ano, e não média do ano, foi conferido nas medianas de dezembro contra a PTAX de 31/dez.

**Snapshots.** t é o último dia do mês m com Focus anual do câmbio, de jan/2002 a dez/2025. A ∈ {Y, Y+1}, com h_A = A − Y e A ≤ 2025. Saem as células com h_meses = 0, como no P2.

**Realizado.** y é a PTAX de venda (SGS 1) do último dia útil de A. A série não é revisada.

**Informação disponível em t (tempo real).** O contexto mensal é a PTAX de venda do último dia útil de cada mês, de jan/2000 a m−1, mais a PTAX do dia t como valor de m. A PTAX de t sai por volta das 13h de t. O naive e a âncora de D usam esse mesmo valor, como a meta de t no P2.

**Contrafactuais mecânicos.** Todos preveem o nível de fim de mês e usam o passo h_meses, que corresponde a dez/A:
- `chronos2` (amazon/chronos-2@29ec376) e `timesfm25` (google/timesfm-2.5-200m-pytorch@1d95242, configuração do model card): zero-shot, mediana. **M** é a média dos dois.
- `naive`: a PTAX de t, ou seja, passeio aleatório.
- `ar1`: AR(1) com intercepto nas variações mensais do nível, estimado por OLS numa janela de **até** 120 pares até m. Como a série começa em jan/2000, a janela tem menos de 120 pares até jan/2010. Isso fica declarado aqui, para não se repetir o desvio do P2. Daí a amostra de 2010 em diante na robustez.

**Benchmark de mercado: dólar a termo (D).**
- Fonte: o mesmo arquivo de taxas referenciais da B3 do P2 (`TS{aammdd}`), curva `PTX` (PTAX a termo, em R$/US$ por vértice de dias corridos e dias úteis), na data t. Se o arquivo de t vier vazio, usa-se o pregão útil anterior.
- Interpolação: log da PTAX a termo linear em dias úteis, o que equivale a um diferencial de juros flat-forward. Os dias úteis de uma data são interpolados linearmente nos pares (dias corridos, dias úteis) dos vértices. Além do último vértice, extrapola-se com a última inclinação.
- D_bruto é a PTX interpolada em du(31/dez/A).
- **D = PTAX_t × D_bruto / PTX(v₁)**, em que v₁ é o vértice mais curto. Assim o prêmio a termo da curva fica ancorado na PTAX observada em t, no mesmo espírito do ajuste de spread do P2.
- O prêmio a termo (carry) **não** é removido. O viés de D é um resultado a reportar.
- Robustez: D_bruto sem a âncora.

**Sinal.** s = −1, como no P1 e no P2. Prever um câmbio abaixo do realizado, com o real mais forte, conta como "otimista". O erro do Focus é y − F. Para B ∈ {M, D, naive, ar1, chronos2, timesfm25}, J_B = B − F, e y − F = (y − B) + J_B exatamente.

**Estimativas.** Por h_A, nas amostras de 2002 em diante, de 2006 em diante e de 2010 em diante (esta última com o AR(1) já com 120 pares). A inferência é a do P2:
1. Decomposição de y − F para cada B.
2. β principal: y − B = α + β(F − B) + u, para cada B. Para comparação, a versão sem intercepto. EP por cluster de ano-alvo com t(G−1), mais wild cluster bootstrap (Webb, 9.999 réplicas, semente 0, restrito sob β = 1).
3. Encompassing: y − D = α + β_F(F − D) + β_M(M − D) + u, com EP por cluster.
4. Acurácia: MAE e RMSE de F, D, M, naive e ar1. A diferença de erro absoluto contra F é a média por ano-alvo com t(G−1).
5. Corte por sinal de J_M (mínimo de 10 anos-alvo) e correção λ (0,5 e λ̂ em tempo real com alvos A < ano(t)), como no P2.

**Hipóteses** (h_A = 1, 5%):
- H1: β < 1 contra M (unilateral, wild).
- H2: média de J_M ≠ 0 (bilateral; não há prior de direção).
- H3: média de J_D = D − F > 0 (unilateral). O termo embute o carry, e o Focus não o projeta (o *forward premium puzzle*).
- H4: β_F > 0 no encompassing (unilateral).
- H5: MAE(F) < MAE(M) (unilateral).
- H6: MAE(F) < MAE(naive) (unilateral). É a questão de Meese–Rogoff: o mercado bate o passeio aleatório?

**Contaminação.** Erro médio e erro absoluto médio de cada modelo nos anos de choque cambial A = 2002, 2008, 2015, 2020 e 2024. Um modelo fundacional que acerte muito melhor que `naive` e `ar1` é suspeito.

**Exploratório já previsto.** Top-5, h em meses, recorte por gestão do BC e D por paridade coberta (curvas PRE e DOC).

---

## Etapa P4a: MACROCAST, um contrafactual fundacional sem contaminação por construção (fixado em 2026-11-30, antes de rodar o modelo em qualquer dado do projeto)

**Origem.** Sugestão do prof. Danny (2026-11-30). Esta etapa adianta parte do P4 (mais modelos fundacionais).

**Pergunta.** As conclusões de P1, P2 e P2b contra M (Chronos-2 + TimesFM 2.5) se mantêm contra um modelo fundacional que, por construção, não viu os dados posteriores à data da previsão?

**Modelo.**
- MACROCAST (Carriero, Pettenuzzo e Shekhar, 2026, arXiv:2606.28670): uma rede recorrente linear de cerca de 1,2M de parâmetros (TempoPFN).
- Pré-treino só com dados sintéticos. Ajuste fino em safras do FRED-MD (EUA), em janela expansiva.
- Repositório `shubhranshu/MacroCast` no Hugging Face, fixado no commit `424674f69b7bdf1b8d9d5933969544bf0b1de4cb` via `snapshot_download(revision=...)`. O SHA-256 de cada checkpoint usado é gravado.
- Inferência pelo `forecast.py` do repositório, sem alterações:
  - `MacroCastForecaster.from_pretrained(local, year=safra)`;
  - `predict(historia, horizon=24, freq="M", start=<primeiro mês da história>)`;
  - previsão pontual = quantil 0,5 de cada passo.
- Roda em GPU (Colab), num notebook próprio, porque as dependências conflitam com as do Chronos e do TimesFM.

**Regra de safra (tempo real).** Um snapshot feito no ano Y usa o checkpoint com corte em dez/(Y−1). De 2024 em diante usa o de 2023, o último disponível. Assim, nenhum checkpoint viu dados posteriores a t.
- Limite declarado: a arquitetura e os geradores sintéticos foram desenhados em 2025–26. Não há dado brasileiro no treino, até onde a documentação informa.

**Snapshots, alvos, F e y.** Os mesmos de P1, P2 e P2b, lidos dos arquivos de entradas já gravados (`p1_entradas.parquet`, `p2_entradas.csv`, `p2b_entradas.csv`). O contexto é reconstruído com as funções de cada etapa e conferido pelos mesmos `n_ctx` e `soma_ctx`.

**Entradas estacionárias.** O model card pede séries transformadas. O modelo recebe uma série univariada por snapshot (N = 1).
- **IPCA:** o mesmo contexto do P1 (variações mensais de jan/1996 a m−1, mais o nowcast do Focus para m), com `start = 1996-01`. O IPCA anual de A é composto como no P1.
- **Selic:** primeiras diferenças, em p.p., da meta de fim de mês do contexto do P2, com `start = 2000-02`. O nível previsto é meta_t + soma acumulada das diferenças previstas.
- **Câmbio:** 100 × diferença do log da PTAX de fim de mês do contexto do P2b, com `start = 2000-02`. O nível previsto é PTAX_t × exp(soma acumulada / 100).
- Acumular medianas passo a passo é uma aproximação, a mesma aceita no P1.
- Em todos os casos, a previsão para dez/A é o passo h_meses.

**Regra fixada antes de rodar (Selic).** Em 8 snapshots de 2002, as diferenças da meta no contexto têm IQR igual a 0. O normalizador do modelo então cai no piso de 0,001 e satura. Isso foi verificado só nas entradas, sem rodar o modelo.
- A análise principal da Selic exclui os snapshots cujo contexto tem IQR das diferenças < 0,01 p.p.
- A versão com todos os snapshots é a robustez.

**Benchmarks novos.**
- `macrocast`: o modelo acima.
- `M3`: média de `chronos2`, `timesfm25` e `macrocast` (robustez).
- O **M principal continua sendo** a média de `chronos2` e `timesfm25`, com os resultados já auditados. Ele é reportado ao lado, sem alteração.

**Estimativas.** Para B ∈ {macrocast, M3}, por variável e por h_A, com as amostras de cada etapa: IPCA e Selic com 2002+ e 2006+; câmbio com 2002+, 2006+ e 2010+. A amostra principal é a de 2002 em diante.
1. Decomposição y − F = (y − B) + J_B.
2. β principal: y − B = α + β(F − B) + u. Comparação: a versão sem intercepto. EP por cluster de ano-alvo com t(G−1), mais wild cluster bootstrap (Webb, 9.999 réplicas, semente 0, restrito sob β = 1).
3. Acurácia: MAE e RMSE, e diferença de erro absoluto contra F (média por ano-alvo, t(G−1)).
4. Anos de choque de cada etapa: IPCA 2002, 2015 e 2021; Selic 2008, 2016, 2020, 2021 e 2022; câmbio 2002, 2008, 2015, 2020 e 2024. Para cada um, o erro médio e o erro absoluto de `macrocast` contra `chronos2`, `timesfm25`, `naive` e `ar1`.

**Hipóteses** (h_A = 1, amostra 2002+, 5%; testadas para cada variável):
- HM1: β < 1 contra `macrocast` (unilateral, wild).
- HM2: média de J_macrocast > 0 no IPCA (unilateral, como H2 do P1); ≠ 0 na Selic e no câmbio (bilateral).
- HM3: MAE(F) < MAE(macrocast) (unilateral).
- **Critério de robustez, fixado agora.** A conclusão de uma etapa "se mantém sem contaminação" se, contra `macrocast`:
  - a decisão de HM1 coincidir com a de H1 contra M;
  - o sinal de J coincidir com o de J_M.
  Caso contrário, o texto diz que a conclusão depende do benchmark.
- **Leitura da contaminação.** Se, nos anos de choque, `chronos2` e `timesfm25` tiverem erro absoluto muito menor que o de `macrocast` (menos da metade), isso é indício de memorização. Se forem parecidos, reforça a ausência de contaminação.

**Limites declarados.**
- O artigo original avalia o MACROCAST só até 12 meses. Aqui o horizonte vai até 23.
- O modelo foi ajustado em dados dos EUA, e aqui é aplicado a séries brasileiras em zero-shot.
- O MACROCAST é feito para painéis. O uso univariado é uma escolha nossa, para manter comparabilidade com M.

**Exploratório já previsto.** Painel conjunto (IPCA, Selic e câmbio no mesmo `predict`), entradas em nível, e o checkpoint de 2023 em todos os snapshots (para medir o efeito da safra).

### P4a, adendo de 2026-11-30 (depois dos resultados, por apontamento do revisor)

A regra da Selic descreve mal os 8 snapshots excluídos. Eles não são todos do início de 2002: são jan, fev, jun, out, nov e dez/2002 e jun e jul/2003. A história também não é "plana": a maioria das variações mensais é zero, e por isso o IQR dá zero. A regra em si (IQR < 0,01) não muda.

---

## Etapa P5: robustez pedida pelo parecer simulado da FRL (registrada em 2026-12-07, **depois** dos resultados de P1 a P4a; tudo aqui é exploratório)

**Origem.** Parecer simulado `pesquisa/pareceres/2026-12-07-parecer-simulado-frl.md`. O parecerista já calculou parte destes números a partir de `p4a_painel_largo.csv`, e o coordenador os conferiu. Por isso nada desta etapa é teste confirmatório: o texto apresenta tudo como análise feita depois dos resultados.

**Dados.** O painel já auditado `dados/resultados/p4a_painel.parquet` (h_A = 1, snapshots de 2002 em diante, versão principal: Selic sem os 8 snapshots com IQR zero; D com todos os snapshots). Nenhum modelo é rodado de novo. Única série nova: a meta de inflação do ano-alvo (SGS 13521), gravada em `dados/contrafactual/meta_inflacao_sgs13521.csv`.

**Análises, fixadas antes de rodar o script `scripts/p5_robustez.py`:**

1. **Incerteza do viés do Focus.** Para cada variável: média de y − F, erro-padrão por cluster de ano-alvo, p bilateral com t(G − 1), mediana das médias por ano-alvo, e o intervalo da média ao retirar um ano-alvo de cada vez.
2. **Influência de um ano-alvo em β.** Para cada variável e B ∈ {M, macrocast, M3, ar1, naive, D}: β com intercepto ao retirar um ano-alvo de cada vez (mínimo, máximo e o ano retirado). Erro-padrão por cluster, sem bootstrap.
3. **Câmbio sem a crise de 2002.** β com e sem intercepto contra cada B, retirando (a) os snapshots feitos em 2002 e (b) os feitos em 2002 e 2003. Inferência igual à do P4a (cluster por ano-alvo, t(G − 1), wild bootstrap de Webb, 9.999 réplicas, semente 0). Também a parcela da variância de F − B que vem dos snapshots de 2002–2003.
4. **Meta de inflação como benchmark.** B = meta do ano-alvo A (benchmark "volta à meta", previsto no desenho original do projeto e não usado até aqui). Decomposição, β com e sem intercepto e EAM, como no P4a. Limite declarado: usamos a meta oficial final de cada ano; as metas de 2003 e 2004 foram alteradas depois de fixadas, então para esses dois alvos a meta usada pode não ser a que valia na data do snapshot. A análise 2 mostra o efeito de retirar cada um.
5. **Múltiplos testes.** Família declarada agora: os testes unilaterais de β < 1 (p do wild bootstrap) das Tabelas 2 e 2b do paper v1, isto é, 3 variáveis × 5 benchmarks mecânicos (M, macrocast, M3, ar1, naive) × 2 especificações = 30 testes. Correção de Holm a 5%. Reporta-se quantos sobrevivem e quais.

**Leitura combinada antes de rodar.** Se o β do câmbio contra o MACROCAST sem 2002 ficar longe de 1 ou com intervalo largo, o texto deixa de falar em "intervalo estreito" e passa a apoiar a fragilidade do resultado contra M também no AR(1) e no preço de mercado. Se nenhuma rejeição sobreviver a Holm, o texto diz isso.

**Sem mudança** em hipóteses, amostras ou números de P1 a P4a.

### P5, adendo de 2026-12-07 (depois de ver as saídas das análises 1 a 5)

6. **Ordem de β e acurácia do benchmark.** Ao conferir as saídas, o coordenador notou que, no câmbio, β cresce junto com o erro absoluto médio do benchmark. Análise acrescentada: para cada variável, a correlação de postos (Spearman) entre β com intercepto e o EAM do benchmark, nos oito benchmarks com resultados (M, macrocast, M3, chronos2, timesfm25, ar1, naive e D; sete no IPCA, que não tem D). É descritiva, com 7 ou 8 pontos que não são independentes (M e M3 são médias dos outros); o texto a apresenta assim, sem teste formal.

### P5, segundo adendo de 2026-12-07 (depois do parecer do revisor metodológico, `pesquisa/pareceres/2026-12-07-p5-paper-v2.md`: REPROVADO por look-ahead na meta)

7. **Meta de inflação em tempo real (correção de erro).** A série SGS 13521 traz a meta final de cada ano. Para os alvos 2003 e 2004 ela foi alterada depois de fixada: a de 2003 era 3,25% (Res. CMN 2.842, 28/06/2001) até a Res. 2.972, de 27/06/2002, que a levou a 4,0%; a de 2004 era 3,75% (Res. 2.972) até a Res. 3.108, de 25/06/2003, que a levou a 5,5%. A análise principal passa a usar a meta vigente na data do snapshot: 3,25 para o alvo 2003 nos snapshots anteriores a 27/06/2002 e 3,75 para o alvo 2004 nos anteriores a 25/06/2003 (10 snapshots). A versão com a meta final do SGS fica como robustez (`meta_sgs_final`). As datas das resoluções vêm de fontes secundárias e precisam ser conferidas na tabela de metas do BCB antes da submissão.
8. **Holm com o ano corrente.** Além da família de 30 testes do ano seguinte, reporta-se a família de 60 (os mesmos testes nos dois horizontes, h_A = 0 e 1).
9. **Ordem de β e acurácia em outras amostras.** A correlação de postos da análise 6 passa a ser reportada também por amostra (2002+, 2006+, 2010+ no câmbio), por horizonte e com a raiz do erro quadrático médio, a partir dos CSVs já auditados (`p4a_beta`, `p4a_acuracia`, `p2*_beta`, `p2*_acuracia`). Saída: `p5_ordem_amostras.csv`.
10. Na análise 1, o script grava também os três anos-alvo com maior erro médio e a parcela deles no total (não listados antes).

---

## Etapa P6: segunda pesquisa, a do Banco do México (fixado em 2026-12-07, antes de baixar ou abrir qualquer dado da pesquisa mexicana)

**Origem.** O parecer simulado da FRL (duas rodadas) aponta que o artigo é um estudo de um único país. Decisão do PI em 2026-12-07: incluir uma segunda pesquisa antes de submeter, e que ela seja a do Banxico, porque tem as mesmas três variáveis do Focus, inclusive o câmbio.

**Por que esta etapa é confirmatória.** As hipóteses abaixo vêm dos resultados do Brasil (P1 a P5) e são escritas antes de ver qualquer número do México. O que se conhece até aqui é só o manual dos microdados (estrutura do arquivo e questionário).

**Pesquisa.** *Encuesta sobre las Expectativas de los Especialistas en Economía del Sector Privado* (Banxico), mensal, microdados por analista desde jan/1999. F = mediana entre os analistas, por mês de pesquisa e variável, exigindo pelo menos 5 respostas.

**Variáveis e alvos** (A = ano-alvo; Y = ano da pesquisa; h_A = A − Y ∈ {0, 1}; alvos com A ≤ 2025):
- **Inflação:** inflação geral dez/dez do ano A ("Inflación general al cierre del año"). Realizado: variação do INPC de dezembro de A sobre dezembro de A − 1.
- **Câmbio:** peso por dólar no fechamento do ano A. Realizado: FIX do último dia útil de A.
- **Juros:** taxa de fondeo interbancário no fechamento do 4º trimestre de A. Realizado: a taxa de fondeo bancário do último dia útil de A. Se a série da pesquisa começar depois de 2002, a amostra dos juros começa no primeiro mês disponível.
- As séries realizadas vêm da API SIE do Banxico; os identificadores e a data do download são gravados.

**Snapshots.** Uma pesquisa por mês m, de jan/2002 a dez/2025 (a mesma janela do Brasil), quando a variável existir.

**Data da informação (tempo real).** O arquivo só traz o mês da pesquisa; a coleta ocorre ao longo do mês, em dias que variam (em dezembro costuma ser mais cedo). Por isso há duas datas, que delimitam a verdade:
- **t0 (principal): último dia útil do mês m − 1.** Nenhum analista respondeu antes dela, então não há look-ahead possível. O custo: os analistas sabem até algumas semanas a mais que o benchmark, e essa informação entra em F − B. Isso tende a levar β para cima no câmbio e nos juros, isto é, contra as hipóteses HB1 e HB2.
- **t1 (limite oposto, robustez): último dia útil do mês m.** Todos os analistas já tinham respondido; o benchmark sabe mais que eles. Tende a levar β para baixo.
- Uma conclusão só é dita robusta se valer nas duas datas.
- **Inflação:** INPC mensal de jan/1996 até m − 1 (publicado por volta do dia 9 de m), estendido com a mediana da própria pesquisa para a inflação do mês m, como no P1. Limite declarado: nas pesquisas coletadas antes do dia 9, parte dos analistas pode não ter visto o INPC de m − 1. Em t1 nada muda para a inflação.
- **Câmbio e juros:** valores de fim de mês desde jan/1996 (câmbio; o peso flutua desde dez/1994) e desde jan/2000 (juros), até t0 ou t1.

**Benchmarks.** Os mesmos do Brasil, com as mesmas funções e os mesmos checkpoints fixados: `chronos2`, `timesfm25`, **M** (média dos dois), `macrocast` (checkpoint com dados até dez/(Y − 1); o de 2023 de 2024 em diante), **M3**, `naive` (sem mudança; na inflação, como no P1) e `ar1` (como em P1, P2 e P2b). Na inflação, também a **meta** (3% para A ≥ 2003; 4,5% para 2002), a conferir na fonte. Não há benchmark de preço de mercado nesta etapa (limite declarado). Nos juros vale a regra do P4a: snapshots cujo contexto tem IQR das diferenças < 0,01 p.p. saem da análise principal, para todos os benchmarks.

**Estimativas.** Para cada variável, horizonte e benchmark: decomposição y − F = (y − B) + J_B; β em y − B = α + β(F − B) + u (principal) e sem intercepto (comparação); EAM e REQM do benchmark e da pesquisa. Inferência igual à do P4a: cluster por ano-alvo, t(G − 1), wild cluster bootstrap de Webb com 9.999 réplicas e semente 0, restrito sob β = 1. Além disso: β ao retirar um ano-alvo de cada vez.

**Hipóteses confirmatórias** (5%, unilaterais, wild bootstrap, data t0; as duas formam uma família, corrigida por Holm):
- **HB1:** no câmbio, ano corrente (h_A = 0), β < 1 contra `naive`.
- **HB2:** no câmbio, ano seguinte (h_A = 1), β < 1 contra `naive`.

**Previsões secundárias** (descritivas, sem teste formal; o texto diz se cada uma se confirmou):
- **PB3 (ordem):** no câmbio, a correlação de postos entre β e a REQM do benchmark, nos sete benchmarks mecânicos, é positiva nos dois horizontes. "Replica" se for ≥ 0,5; "não replica" se for < 0,5. O resultado do Brasil a um ano à frente (0,90 em 2002+, mas 0,21 em 2006+) já mostrou que essa ordem é instável; por isso a previsão é reportada também para a amostra 2006+.
- **PB4 (inflação):** a pesquisa subestima a inflação do ano seguinte (média de y − F > 0) e fica acima da meta (média de F − meta > 0).
- **PB5 (inflação e juros):** com intercepto, β = 1 não é rejeitado contra nenhum benchmark mecânico no ano seguinte.
- **PB6 (dependência do benchmark):** no câmbio, a decisão sobre β < 1 contra M difere da decisão contra `macrocast` ou contra `ar1` em pelo menos um horizonte.

**Múltiplos testes.** Além de HB1 e HB2, reporta-se Holm na família de 30 testes com intercepto (3 variáveis × 5 benchmarks mecânicos × 2 horizontes), como informação.

**Contaminação.** Anos de choque fixados agora: câmbio 2008, 2016 e 2020; inflação 2017, 2021 e 2022; juros 2008, 2009 e 2022. Mesma leitura do P4a (erro absoluto de `chronos2` ou `timesfm25` menor que a metade do de `macrocast` é sinal de alerta).

**O que entra no artigo.** Os resultados entram quaisquer que sejam, inclusive se HB1 e HB2 falharem. Se falharem, o texto diz que o resultado do câmbio não se repetiu no México.

**Limites declarados.** A data exata de cada resposta não é conhecida (daí t0 e t1). A mediana é calculada por nós a partir dos microdados e pode diferir da publicada por arredondamento ou por respostas revisadas. O MACROCAST é usado fora do domínio em que foi avaliado, como no Brasil. A taxa de fondeo antes de 2008 não tinha meta explícita.

**Exploratório já previsto.** Dispersão entre analistas (os microdados permitem β por analista); CETES de 28 dias como alternativa de juros; data de informação no dia 15 do mês.

### P6, adendo de 2026-12-07 (depois dos resultados, por apontamento do revisor: `pesquisa/pareceres/2026-12-07-p6-banxico.md`)

Desvios e lacunas da seção P6 que só apareceram ao rodar. Nenhum muda as hipóteses nem os números.
- **Inflação, dezembro do ano corrente:** é descartado (24 snapshots), porque o contexto da inflação já vai até o mês da pesquisa e o benchmark não tem passo a prever.
- **Câmbio, ano corrente:** a pergunta sobre o fechamento do ano corrente não existe nas pesquisas de dezembro até 2012. Por isso há 277 snapshots em t0 e 264 em t1, e não 288.
- **Juros:** a pergunta sobre a taxa de fondeo só existe desde ago/2010. Os anos de choque pré-registrados de 2008 e 2009 ficam fora da amostra; o teste de contaminação dos juros tem um ano só (2022).
- **Juros, realizado:** a taxa de fondeo bancário do último dia útil fica, em média, cerca de 0,10 p.p. acima da taxa-objetivo, e as medianas da pesquisa de dezembro se concentram na taxa-objetivo. O erro médio dos juros no México não é interpretado no texto. Robustez exploratória prevista: taxa-objetivo (SIE SF61745) como realizado e como histórico.
- **MACROCAST em janeiro, t0:** o checkpoint usa dados até dezembro do ano anterior, o mesmo mês da data da informação. Não é look-ahead, mas a folga é zero.
- **Pré-registro:** está no repositório local do projeto, sem carimbo externo. O texto diz "pre-registered in the project repository" e não alega registro público.
- **Robustez dos juros (exploratória, definida em 2026-12-07 depois dos resultados):** troca-se só o realizado, que passa a ser a taxa-objetivo (SIE SF61745) do último dia útil do ano. As previsões dos benchmarks não são refeitas (continuam partindo do histórico do fondeo); refazê-las com o histórico da taxa-objetivo exigiria rodar os modelos de novo e a série só existe desde 2008. Script `scripts/p6_extra.py`, que grava também o erro-padrão do erro médio da pesquisa mexicana e sua sensibilidade a anos-alvo isolados.

### Adendos de 2026-12-07 pedidos pelos pareceres da v3 (`2026-12-07-paper-v3.md`, `2026-12-07-parecer-simulado-frl-rodada3.md` e `2026-12-07-referencias-paper-v3.md`); tudo descritivo ou exploratório
- **P5, meta ajustada:** a Carta Aberta do BCB de 21/01/2003 fixou metas ajustadas de 8,5% para 2003 e 5,5% para 2004. Variante `meta_ajustada_2003` em `p5_meta.csv`: o alvo 2004 usa 5,5% nos snapshots de 21/01/2003 a 24/06/2003 (5 snapshots). A análise principal continua com a meta oficial do CMN vigente na data.
- **Momentos da fórmula do peso** (`scripts/p6_momentos.py` → `p6_momentos.csv`): desvio-padrão do erro de cada benchmark e da pesquisa, correlação entre os dois e a razão covariância/variância do erro da pesquisa, para os dois países. Substituem a correlação de postos como evidência principal no texto.
- **Menor razão de erro nos anos de choque do México** (`p6_choques_razao.csv`) e **placar das hipóteses e previsões do P6** (`p6_placar.csv`), gerados pelo mesmo script a partir dos CSVs já auditados.
