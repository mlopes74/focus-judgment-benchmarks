# Over-Adjustment or a Weak Benchmark? Replication package

Data and code for *Over-Adjustment or a Weak Benchmark? Survey Forecasts Against Foundation-Model Benchmarks*, by Maycon Douglas de Miranda Silva, Alexander Andrade Leite, Marcos Lopes Meira and Danny de Castro Soares (IDP University, Brasília). The paper was prepared for submission to *Finance Research Letters*.

The study asks what a regression of outcomes on a forecaster's departures from a mechanical benchmark, y − B = α + β(F − B) + u, measures when the researcher has to build the benchmark. It uses two monthly surveys of market forecasters, Brazil's Focus and Banco de México's survey of private-sector specialists, for year-end inflation, the policy rate and the exchange rate, 2002–2025.

## Contents

| Folder | What it holds |
|---|---|
| `dados/focus/` | Focus survey medians (BCB Olinda) and realized values for Brazil |
| `dados/mercado/` | B3 reference curves: DI × pre (Selic) and PTAX forward (exchange rate) |
| `dados/contrafactual/` | Brazil: model inputs on each survey date, foundation-model forecasts, MACROCAST paths, pinned checkpoint revisions (`*_versoes.json`), and the inflation target series |
| `dados/banxico/` | Mexico: realized series from Banco de México's SIE, survey medians and model inputs (`p6_entradas*.parquet`), model paths and versions |
| `dados/resultados/` | Every estimate reported in the paper (CSV), for both countries |
| `scripts/` | Data collection, benchmark construction and econometrics |
| `colab/` | Notebooks that run the foundation models on a GPU (Google Colab) |
| `figuras/` | Figures 1 and 2 of the paper (`fig1_beta_rmse`, `fig2_beta_v3`) and earlier figures |
| `pesquisa/PREREGISTRO.md` | The registration of each stage (in Portuguese): hypotheses and design, with dated addenda |

Code comments and file names are in Portuguese. Key terms: *contrafactual* = mechanical benchmark; *realizado* = outcome; *alvo* = target year; *safra* = vintage; *pesquisa* = survey; *câmbio* = exchange rate; *juros* = policy rate.

The Mexican survey microdata (individual answers) are not redistributed here. They can be downloaded from Banco de México at https://www.banxico.org.mx/EncuestaExpectativasWeb/ and placed in `dados/banxico/bruto/`; the medians computed from them are in `dados/banxico/p6_entradas.parquet`.

## Where each result comes from

| Paper | File | Script |
|---|---|---|
| Table 1 (survey error and mean departures) | `p4a_decomposicao.csv`, `p5_vies.csv`, `p5_meta.csv`, `p6_beta.csv`, `p6_vies.csv` | `p4a_beta_macrocast.py`, `p5_robustez.py`, `p6_beta.py`, `p6_extra.py` |
| Table 2, Fig. 2 (Brazil, slopes) | `p4a_beta.csv`, `p2_beta.csv`, `p2b_beta.csv`, `p5_meta.csv`, `p5_cambio.csv` | `p4a_beta_macrocast.py`, `p2_beta_selic.py`, `p2b_beta_cambio.py`, `p5_robustez.py`, `p5_figura2.py` |
| Table 3 (Mexico, slopes and registered hypotheses) | `p6_beta.csv`, `p6_hipoteses.csv`, `p6_placar.csv` | `p6_beta.py`, `p6_momentos.py` |
| Table 4, Fig. 1 (benchmark error, correlation and slope) | `p6_momentos.csv`, `p6_figura_dados.csv` | `p6_momentos.py`, `p6_figura.py` |
| Rank correlations between slope and benchmark error | `p5_ordem_amostras.csv`, `p6_ordem.csv` | `p5_robustez.py`, `p6_beta.py` |
| Multiple testing | `p5_holm.csv`, `p6_holm.csv` | `p5_robustez.py`, `p6_beta.py` |
| Shock years (memorization check) | `p4a_choques.csv`, `p6_choques.csv`, `p6_choques_razao.csv` | `p4a_beta_macrocast.py`, `p6_beta.py`, `p6_momentos.py` |
| Slopes without intercept (registered comparison) | `p4a_beta.csv` (`beta_sem_int`), `p6_beta.csv` (`beta_sem_int`) | as above |
| Mexican funding rate with the target rate as outcome | `p6_juros_objetivo.csv` | `p6_extra.py` |

Brazil: the main sample is `amostra == "2002+"`, `versao == "principal"`, with year-ahead horizon `hA == 1`. Mexico: `info == "t0"` is the main information date (data to the last business day of the month before the survey) and `info == "t1"` the alternative (to the last business day of the survey month).

## Pipeline

```
# Brazil
python scripts/coletar_focus.py
python scripts/coletar_focus_mensal_top5.py
python scripts/coletar_curva_b3.py
python scripts/coletar_ptx_b3.py
#   foundation models on a GPU: notebooks colab/letter_p1_ipca, letter_p2_selic, letter_p2b_cambio, letter_p4a_macrocast
python scripts/p1_beta_ipca_v2.py
python scripts/p2_beta_selic.py
python scripts/p2b_beta_cambio.py
python scripts/p4a_beta_macrocast.py
python scripts/p5_robustez.py
python scripts/p5_figura2.py

# Mexico
python scripts/p6_banxico.py --etapa coletar     # needs a free SIE token in .env (BANXICO_TOKEN=...)
python scripts/p6_banxico.py --etapa entradas    # needs the microdata zip in dados/banxico/bruto/
#   foundation models on a GPU: notebooks colab/letter_p6_banxico (T4) and letter_p6_macrocast (L4)
python scripts/p6_banxico.py --etapa painel
python scripts/p6_beta.py
python scripts/p6_extra.py
python scripts/p6_momentos.py
python scripts/p6_figura.py
```

The outputs of every step are already in the repository, so any step can be run on its own. The wild cluster bootstrap (Webb weights, 9,999 replications, seed 0) takes 5 to 25 minutes per script on a laptop.

Model checkpoints are pinned to fixed Hugging Face revisions; see `CKPT` in the scripts and the `*_versoes.json` files. MACROCAST uses the checkpoint whose data end in December of the year before the survey, or the latest available (December 2023) from 2024.

## Registration

`pesquisa/PREREGISTRO.md` records the hypotheses and design of each stage, with addenda that say what was decided after seeing results. The dates in it are those of the commits in the authors' working repository, which is not public; its history is available from the corresponding author. The Mexican stage (P6) was registered before the survey data were downloaded. The commits show registration before results from the exchange-rate stage (P2b) on; the first two stages (inflation and the policy rate) entered the working repository together with their first results.

## Requirements

Python 3.13; see `requirements.txt`. The notebooks install their own dependencies on Colab.

## Data sources

- **Central Bank of Brazil:** Focus market expectations survey (Olinda API); SGS series 433 (IPCA), 432 (Selic target), 1 (PTAX) and 13521 (inflation target).
- **B3:** reference rate curves (DI × pre and PTAX forward).
- **Banco de México:** *Encuesta sobre las Expectativas de los Especialistas en Economía del Sector Privado* (microdata) and SIE series SP1 (INPC), SF43718 (FIX exchange rate), SF43773 (bank funding rate) and SF61745 (target rate).

These data are public and are redistributed here only for replication; their terms of use are those of the original publishers.

## License

The code is released under the MIT License (see `LICENSE`).
