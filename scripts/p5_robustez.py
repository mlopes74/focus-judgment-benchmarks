"""P5: robustez pedida pelo parecer simulado da FRL (pre-registro: pesquisa/PREREGISTRO.md, etapa P5).

Tudo aqui e exploratorio (feito depois dos resultados de P1 a P4a). Le o painel auditado
dados/resultados/p4a_painel.parquet (h_A = 1, snapshots 2002+, versao principal) e p4a_beta.csv.
Nenhum modelo e rodado de novo.

Saidas em dados/resultados/:
  p5_vies.csv      incerteza do vies do Focus (media de y - F, EP por cluster, retirada de um ano-alvo)
  p5_loo_beta.csv  beta com intercepto ao retirar um ano-alvo de cada vez
  p5_cambio.csv    cambio sem os snapshots de 2002 e de 2002-2003 (com wild bootstrap)
  p5_meta.csv      meta de inflacao como benchmark (decomposicao, beta, EAM)
  p5_holm.csv      correcao de Holm na familia de 30 testes das Tabelas 2 e 2b
  p5_ordem_amostras.csv  a mesma correlacao por amostra e horizonte, com EAM e REQM (segundo adendo)
  p5_ordem.csv     beta e EAM de cada benchmark, com a correlacao de postos por variavel (adendo do P5)

Uso: .venv/Scripts/python scripts/p5_robustez.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_beta_ipca_v2 import SEED, fit_cluster, regs  # noqa: E402
from p2b_beta_cambio import t_media  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "dados" / "resultados"
META = RAIZ / "dados" / "contrafactual" / "meta_inflacao_sgs13521.csv"
VARS = ["ipca", "selic", "cambio"]
MODS = ["M", "macrocast", "M3", "ar1", "naive"]


def meta_inflacao():
    if not META.exists():
        r = requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.13521/dados?formato=json", timeout=120,
                         headers={"User-Agent": "pesquisa-academica"})
        r.raise_for_status()
        m = pd.DataFrame(r.json())
        m = pd.DataFrame({"A": m.data.str[-4:].astype(int), "meta": m.valor.astype(float)})
        m.to_csv(META, index=False)
    return pd.read_csv(META).set_index("A")["meta"]


def painel():
    p = pd.read_parquet(RES / "p4a_painel.parquet")
    p["t"] = pd.to_datetime(p.t)
    # como nas tabelas do paper: modelos na versao principal; D com todos os snapshots
    p = p[(p.hA == 1) & (p.t >= "2002-01-01") & (~p.flag_iqr | (p.modelo == "D"))]
    return p.assign(yM=p.y - p.prev, FM=p.focus - p.prev).sort_values(["variavel", "modelo", "t", "A"])


def beta_int(g):
    (a, b), (sa, sb) = fit_cluster(g.yM.values, sm.add_constant(g.FM.values), g.A.values)
    return b, sb


def vies(p):
    out = []
    for var in VARS:
        g = p[(p.variavel == var) & (p.modelo == "M")]
        e, G = g.y - g.focus, g.A.nunique()
        (m,), (se,) = fit_cluster(e.values, np.ones((len(e), 1)), g.A.values)
        por_alvo = e.groupby(g.A).mean()
        loo = pd.Series({A: e[g.A != A].mean() for A in por_alvo.index})
        tres = por_alvo.sort_values(ascending=False).head(3)
        out.append(dict(variavel=var, n=len(g), n_alvos=G, erro_focus=m, se=se, t=m / se,
                        p_bilat=2 * stats.t.sf(abs(m / se), G - 1), mediana_por_alvo=por_alvo.median(),
                        loo_min=loo.min(), loo_min_A=loo.idxmin(), loo_max=loo.max(), loo_max_A=loo.idxmax(),
                        tres_maiores=" ".join(str(a) for a in tres.index),
                        parcela_tres_maiores=tres.sum() / por_alvo.sum()))
    return pd.DataFrame(out)


def loo_beta(p):
    out = []
    for (var, mod), g in p[p.modelo.isin(MODS + ["D"])].groupby(["variavel", "modelo"]):
        b, sb = beta_int(g)
        loo = pd.Series({A: beta_int(g[g.A != A])[0] for A in sorted(g.A.unique())})
        out.append(dict(variavel=var, modelo=mod, n_alvos=g.A.nunique(), beta=b, se_beta=sb, loo_min=loo.min(),
                        loo_min_A=loo.idxmin(), loo_max=loo.max(), loo_max_A=loo.idxmax()))
    return pd.DataFrame(out)


def cambio(p, rng):
    out = []
    c = p[(p.variavel == "cambio") & p.modelo.isin(MODS + ["D"])]
    for corte, nome in [(2002, "sem_2002"), (2003, "sem_2002_2003")]:
        for mod, g in c.groupby("modelo"):
            gs = g[g.t.dt.year > corte]
            G = gs.A.nunique()
            r = regs(gs, rng)
            q = stats.t.ppf(0.975, G - 1)
            dev = (g.FM - g.FM.mean()) ** 2
            out.append(dict(amostra=nome, modelo=mod, n=len(gs), n_alvos=G, **r,
                            ic_lo=r["beta"] - q * r["se_beta"], ic_hi=r["beta"] + q * r["se_beta"],
                            parcela_var_FB_2002_2003=dev[g.t.dt.year <= 2003].sum() / dev.sum()))
    return pd.DataFrame(out)


def meta(p, rng):
    g = p[(p.variavel == "ipca") & (p.modelo == "M")].copy()
    g["prev"] = g.A.map(meta_inflacao())
    assert g.prev.notna().all()
    final = g.assign(yM=g.y - g.prev, FM=g.focus - g.prev)
    # meta vigente em t: as de 2003 e 2004 foram elevadas pelas Res. CMN 2.972 (27/06/2002) e 3.108 (25/06/2003)
    g.loc[(g.A == 2003) & (g.t < "2002-06-27"), "prev"] = 3.25
    g.loc[(g.A == 2004) & (g.t < "2003-06-25"), "prev"] = 3.75
    assert (g.prev != final.prev).sum() == 10, (g.prev != final.prev).sum()
    g = g.assign(yM=g.y - g.prev, FM=g.focus - g.prev)
    # variante: metas ajustadas da Carta Aberta de 21/01/2003 (8,5% para 2003 e 5,5% para 2004); so muda o alvo
    # 2004 nos snapshots de 21/01/2003 a 24/06/2003 (os snapshots com alvo 2003 sao todos de 2002)
    aj = g.copy()
    aj.loc[(aj.A == 2004) & (aj.t >= "2003-01-21") & (aj.t < "2003-06-25"), "prev"] = 5.5
    assert (aj.prev != g.prev).sum() == 5, (aj.prev != g.prev).sum()
    aj = aj.assign(yM=aj.y - aj.prev, FM=aj.focus - aj.prev)
    out = []
    for nome, gs in [("2002+", g), ("meta_sgs_final", final), ("meta_ajustada_2003", aj),
                     ("sem_alvos_2003_2004", g[~g.A.isin([2003, 2004])])]:
        G, cl = gs.A.nunique(), gs.A.values
        jm, pj2, pj1 = t_media(gs.prev - gs.focus, cl)
        eB, eF = gs.y - gs.prev, gs.y - gs.focus
        md, p2, p1 = t_media(eB.abs() - eF.abs(), cl)
        out.append(dict(amostra=nome, modelo="meta", n=len(gs), n_alvos=G, erro_focus=eF.mean(),
                        erro_bench=eB.mean(), J=jm, p_J_bilat=pj2, focus_menos_meta=-jm, **regs(gs, rng),
                        mae_focus=eF.abs().mean(), mae_bench=eB.abs().mean(), p_focus_melhor=p1))
    return pd.DataFrame(out)


def holm():
    b = pd.read_csv(RES / "p4a_beta.csv")
    b = b[(b.versao == "principal") & (b.amostra == "2002+") & b.modelo.isin(MODS)]
    out = []
    for familia, hs in [("ano_seguinte", [1]), ("dois_horizontes", [0, 1])]:
        bb = b[b.hA.isin(hs)]
        f = pd.concat([bb.assign(espec="com_intercepto", coef=bb.beta, p=bb.p_beta_lt1_wild),
                       bb.assign(espec="sem_intercepto", coef=bb.beta_sem_int, p=bb.p_lt1_sem_int_wild)])
        f = f[["variavel", "modelo", "hA", "espec", "coef", "p"]].sort_values("p").reset_index(drop=True)
        m = len(f)
        assert m == 30 * len(hs), m
        f["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * f.p.values))
        f["rejeita_5pct_sem_correcao"] = f.p < 0.05
        f["rejeita_5pct_holm"] = f.p_holm < 0.05
        out.append(f.assign(familia=familia, n_testes=m))
    return pd.concat(out, ignore_index=True)


def ordem_amostras():
    """correlacao de postos entre beta e erro do benchmark, por variavel, amostra e horizonte (CSVs auditados)."""
    k = ["variavel", "versao", "amostra", "modelo", "hA"]
    m = pd.read_csv(RES / "p4a_acuracia.csv").merge(pd.read_csv(RES / "p4a_beta.csv"), on=k)
    m = m[m.versao == "principal"][["variavel", "amostra", "modelo", "hA", "beta", "mae_bench", "rmse_bench"]]
    for var, pre in [("selic", "p2"), ("cambio", "p2b")]:
        kk = ["amostra", "modelo", "hA"]
        d = pd.read_csv(RES / f"{pre}_beta.csv").merge(pd.read_csv(RES / f"{pre}_acuracia.csv"), on=kk)
        d = d[d.modelo == "D"].assign(variavel=var)
        m = pd.concat([m, d[m.columns]])
    out = []
    for (var, am, hA), g in m.groupby(["variavel", "amostra", "hA"]):
        out.append(dict(variavel=var, amostra=am, hA=hA, n_bench=len(g),
                        spearman_beta_mae=stats.spearmanr(g.beta, g.mae_bench)[0],
                        spearman_beta_rmse=stats.spearmanr(g.beta, g.rmse_bench)[0],
                        mae_min=g.mae_bench.min(), mae_max=g.mae_bench.max(),
                        beta_naive=g[g.modelo == "naive"].beta.iloc[0]))
    return pd.DataFrame(out)


def ordem(p):
    out = []
    for (var, mod), g in p.groupby(["variavel", "modelo"]):
        out.append(dict(variavel=var, modelo=mod, n=len(g), beta=beta_int(g)[0], mae_bench=(g.y - g.prev).abs().mean(),
                        mae_focus=(g.y - g.focus).abs().mean()))
    o = pd.DataFrame(out)
    o["n_bench"] = o.groupby("variavel").modelo.transform("size")
    rho = {v: stats.spearmanr(g.beta, g.mae_bench)[0] for v, g in o.groupby("variavel")}
    o["spearman_beta_mae"] = o.variavel.map(rho)
    return o.sort_values(["variavel", "mae_bench"])


def main():
    rng = np.random.default_rng(SEED)
    p = painel()
    res = dict(ordem=ordem(p), ordem_amostras=ordem_amostras(), vies=vies(p), loo_beta=loo_beta(p), cambio=cambio(p, rng), meta=meta(p, rng), holm=holm())
    for nome, df in res.items():
        df.round(4).to_csv(RES / f"p5_{nome}.csv", index=False)
        print(f"\n== p5_{nome}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
