"""P6: econometria da segunda pesquisa (Banxico), como pre-registrado (pesquisa/PREREGISTRO.md, etapa P6).

Le dados/resultados/p6_painel.parquet (scripts/p6_banxico.py --etapa painel). Mesma inferencia do P4a: cluster por
ano-alvo, t(G-1), wild cluster bootstrap de Webb (9.999 replicas, semente 0, restrito sob beta = 1).

Saidas em dados/resultados/:
  p6_beta.csv        decomposicao, beta com e sem intercepto, EAM e REQM, por variavel, info (t0/t1), h_A e benchmark
  p6_loo_beta.csv    beta com intercepto ao retirar um ano-alvo de cada vez
  p6_hipoteses.csv   HB1 e HB2 (cambio contra naive, t0), com Holm entre as duas, e o mesmo em t1
  p6_holm.csv        Holm na familia de 30 testes com intercepto (3 variaveis x 5 benchmarks x 2 horizontes), por info
  p6_ordem.csv       correlacao de postos entre beta e REQM (e EAM) nos sete benchmarks mecanicos; amostras 2002+ e 2006+
  p6_choques.csv     erro absoluto nos anos de choque pre-registrados

Uso: .venv/Scripts/python scripts/p6_beta.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_beta_ipca_v2 import SEED, fit_cluster, regs  # noqa: E402
from p2b_beta_cambio import t_media  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "dados" / "resultados"
MEC5 = ["M", "macrocast", "M3", "ar1", "naive"]
MEC7 = MEC5 + ["chronos2", "timesfm25"]
CHOQUES = {"cambio": (2008, 2016, 2020), "inflacao": (2017, 2021, 2022), "juros": (2008, 2009, 2022)}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def beta_int(g):
    (a, b), (sa, sb) = fit_cluster(g.yM.values, sm.add_constant(g.FM.values), g.A.values)
    return b, sb


def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(RES / "p6_painel.parquet")
    # a inflacao so tem uma data de informacao; repete-se em t1 para as tabelas
    p = pd.concat([p, p[p.variavel == "inflacao"].assign(info="t1")], ignore_index=True)
    p = p[~p.flag_iqr].assign(yM=p.y - p.prev, FM=p.focus - p.prev, eF=p.y - p.focus, eB=p.y - p.prev)
    p = p.sort_values(["variavel", "info", "hA", "modelo", "mes", "A"])
    beta, loo, ordem, choq = [], [], [], []
    for (var, info, hA, mod), g in p.groupby(["variavel", "info", "hA", "modelo"]):
        if var == "inflacao" and info == "t1":
            continue  # identico a t0; copiado no fim
        G, cl = g.A.nunique(), g.A.values
        chave = dict(variavel=var, info=info, hA=hA, modelo=mod, n=len(g), n_alvos=G)
        jm, pj2, pj1 = t_media(g.prev - g.focus, cl)
        ef, pef2, pef1 = t_media(g.eF, cl)
        md, pm2, pm1 = t_media(g.eB.abs() - g.eF.abs(), cl)
        r = regs(g, rng)
        q = stats.t.ppf(0.975, G - 1)
        beta.append(dict(**chave, erro_focus=ef, p_erro_focus_bilat=pef2, p_erro_focus_gt0=pef1, erro_bench=g.eB.mean(),
                         J=jm, p_J_bilat=pj2, **r, ic_lo=r["beta"] - q * r["se_beta"], ic_hi=r["beta"] + q * r["se_beta"],
                         mae_focus=g.eF.abs().mean(), mae_bench=g.eB.abs().mean(),
                         rmse_focus=np.sqrt((g.eF ** 2).mean()), rmse_bench=np.sqrt((g.eB ** 2).mean()),
                         p_focus_melhor=pm1))
        l = pd.Series({A: beta_int(g[g.A != A])[0] for A in sorted(g.A.unique())})
        loo.append(dict(**chave, beta=r["beta"], loo_min=l.min(), loo_min_A=l.idxmin(), loo_max=l.max(),
                        loo_max_A=l.idxmax()))
        for A in CHOQUES[var]:
            ga = g[g.A == A]
            if len(ga):
                choq.append(dict(variavel=var, info=info, hA=hA, modelo=mod, A=A, n=len(ga), erro=ga.eB.mean(),
                                 erro_abs=ga.eB.abs().mean(), erro_focus=ga.eF.mean()))
        print(var, info, hA, mod, round(r["beta"], 3), round(r["p_beta_lt1_wild"], 4), flush=True)
    b = pd.DataFrame(beta)
    b = pd.concat([b, b[b.variavel == "inflacao"].assign(info="t1")], ignore_index=True)
    # ordem: beta x erro do benchmark, sete mecanicos; 2002+ (tabela acima) e 2006+ (sem bootstrap)
    for am, pp in [("2002+", p), ("2006+", p[p.mes >= "2006-01"])]:
        for (var, info, hA), g in pp[pp.modelo.isin(MEC7)].groupby(["variavel", "info", "hA"]):
            t = pd.DataFrame([dict(modelo=m, beta=beta_int(gm)[0], mae=gm.eB.abs().mean(),
                                   rmse=np.sqrt((gm.eB ** 2).mean())) for m, gm in g.groupby("modelo")])
            ordem.append(dict(variavel=var, info=info, hA=hA, amostra=am, n_bench=len(t), n_alvos=g.A.nunique(),
                              spearman_beta_rmse=stats.spearmanr(t.beta, t.rmse)[0],
                              spearman_beta_mae=stats.spearmanr(t.beta, t.mae)[0],
                              beta_naive=t.set_index("modelo").beta["naive"], rmse_min=t.rmse.min(), rmse_max=t.rmse.max()))
    # hipoteses confirmatorias: cambio contra naive, com intercepto
    hip = b[(b.variavel == "cambio") & (b.modelo == "naive")][
        ["info", "hA", "n", "n_alvos", "beta", "se_beta", "ic_lo", "ic_hi", "p_beta_lt1_wild"]].copy()
    hip["hipotese"] = hip.hA.map({0: "HB1", 1: "HB2"})
    hip["p_holm"] = hip.groupby("info").p_beta_lt1_wild.transform(holm)
    hip["rejeita_5pct"] = hip.p_holm < 0.05
    fam = b[b.modelo.isin(MEC5)][["variavel", "info", "hA", "modelo", "beta", "p_beta_lt1_wild"]].copy()
    fam["p_holm"] = fam.groupby("info").p_beta_lt1_wild.transform(holm)
    fam["n_testes"] = fam.groupby("info").p_beta_lt1_wild.transform("size")
    fam["rejeita_sem_correcao"] = fam.p_beta_lt1_wild < 0.05
    fam["rejeita_holm"] = fam.p_holm < 0.05
    saidas = dict(beta=b, loo_beta=pd.DataFrame(loo), hipoteses=hip.sort_values(["info", "hA"]),
                  holm=fam.sort_values(["info", "p_beta_lt1_wild"]), ordem=pd.DataFrame(ordem), choques=pd.DataFrame(choq))
    for nome, df in saidas.items():
        df.round(4).to_csv(RES / f"p6_{nome}.csv", index=False)
    print(saidas["hipoteses"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
