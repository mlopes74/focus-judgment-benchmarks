"""P2b (cambio): decomposicao, beta, encompassing, acuracia, corte por sinal, correcao e choques (PREREGISTRO.md, etapa P2b).

s = -1: erro do Focus = y - F; J_B = B - F; y - F = (y - B) + J_B, para B em BENCH.
beta principal: y - B = a + b (F - B) (wild cluster Webb, restrito sob b = 1); comparacao sem intercepto.
Encompassing: y - D = a + bF (F - D) + bM (M - D). Acuracia: |e_B| - |e_F| por ano-alvo, t(G-1).

Amostras: 2002+, 2006+ e 2010+ (AR(1) com 120 pares). H6 (Focus x passeio aleatorio) = linha naive de acuracia.

Uso: .venv/Scripts/python scripts/p2b_beta_cambio.py   (le dados/contrafactual/p2b_cambio.parquet)
Saidas: dados/resultados/p2b_{decomposicao,beta,encompassing,acuracia,beta_sinal,correcao,viradas,d_robustez}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_beta_ipca_v2 import MIN_ALVOS_SINAL, SEED, fit_cluster, regs  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "dados" / "contrafactual" / "p2b_cambio.parquet"
SAIDA = RAIZ / "dados" / "resultados"
BENCH = ["M", "D", "naive", "ar1", "chronos2", "timesfm25"]
VIRADAS = (2002, 2008, 2015, 2020, 2024)  # choques cambiais (pre-registro P2b)


def t_media(v, g):
    """media com EP cluster por ano-alvo; p bilateral e unilateral (> 0) com t(G-1)."""
    G = pd.Series(g).nunique()
    (m,), (s,) = fit_cluster(np.asarray(v, float), np.ones(len(v)), g)
    return m, 2 * stats.t.sf(abs(m / s), G - 1), stats.t.sf(m / s, G - 1)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(ENTRADA)
    d["t"] = pd.to_datetime(d["t"])
    d = d.sort_values(["t", "A"]).assign(eF=d.y - d.focus, eB=d.y - d.prev, J=d.prev - d.focus,
                                         FM=d.focus - d.prev)
    d["yM"] = d.eB
    amostras = {"2002+": d, "2006+": d[d.t >= "2006-01-01"], "2010+": d[d.t >= "2010-01-01"]}
    out = {k: [] for k in ["decomposicao", "beta", "encompassing", "acuracia", "beta_sinal", "correcao",
                           "viradas", "d_robustez"]}

    for nome_am, da in amostras.items():
        for (mod, hA), g in da[da.modelo.isin(BENCH)].groupby(["modelo", "hA"]):
            G, cl = g.A.nunique(), g.A.values
            jm, pj2, pj1 = t_media(g.J, cl)
            out["decomposicao"].append(dict(amostra=nome_am, modelo=mod, hA=hA, n=len(g), n_alvos=G,
                                            erro_focus=g.eF.mean(), erro_bench=g.eB.mean(), J=jm,
                                            p_J_bilat=pj2, p_J_gt0=pj1))
            out["beta"].append(dict(amostra=nome_am, modelo=mod, hA=hA, n=len(g), n_alvos=G, **regs(g, rng)))
            dif = g.eB.abs() - g.eF.abs()
            md, p2, p1 = t_media(dif, cl)
            out["acuracia"].append(dict(amostra=nome_am, modelo=mod, hA=hA, n=len(g), mae_focus=g.eF.abs().mean(),
                                        mae_bench=g.eB.abs().mean(), rmse_focus=np.sqrt((g.eF ** 2).mean()),
                                        rmse_bench=np.sqrt((g.eB ** 2).mean()), dif_mae=md, p_bilat=p2,
                                        p_focus_melhor=p1))
            for s_nome, gs in [("J>0", g[g.J > 0]), ("J<=0", g[g.J <= 0])]:
                Gs = gs.A.nunique()
                linha = dict(amostra=nome_am, modelo=mod, hA=hA, sinal=s_nome, n=len(gs), n_alvos=Gs,
                             beta_sem_int=np.nan, se=np.nan, p_lt1=np.nan)
                if Gs >= MIN_ALVOS_SINAL:
                    (bs,), (ss,) = fit_cluster(gs.yM.values, gs.FM.values[:, None], gs.A.values)
                    linha.update(beta_sem_int=bs, se=ss, p_lt1=stats.t.cdf((bs - 1) / ss, Gs - 1))
                out["beta_sinal"].append(linha)
            if nome_am == "2002+":
                for A in VIRADAS:
                    ga = g[g.A == A]
                    out["viradas"].append(dict(modelo=mod, hA=hA, A=A, n=len(ga), erro=ga.eB.mean(),
                                               erro_abs=ga.eB.abs().mean(), erro_focus=ga.eF.mean(),
                                               erro_abs_focus=ga.eF.abs().mean()))
            lam_hat = []
            for t in g.t:
                tr = g[g.A < t.year]
                lam_hat.append(np.nan if len(tr) < 36 else float(np.clip((tr.yM * tr.FM).sum() / (tr.FM ** 2).sum(), 0, 1)))
            gg = g.assign(lam_hat=lam_hat).dropna(subset=["lam_hat"])
            if gg.A.nunique() >= 3:
                e_f = (gg.y - gg.focus).abs()
                for regra, lam in [("lambda_0.5", 0.5), ("lambda_hat", gg.lam_hat), ("lambda_0", 0.0)]:
                    e_c = (gg.y - (gg.prev + lam * gg.FM)).abs()
                    mdc, pc, _ = t_media(e_c - e_f, gg.A.values)
                    out["correcao"].append(dict(amostra=nome_am, modelo=mod, hA=hA, regra=regra, n=len(gg),
                                                n_alvos=gg.A.nunique(), mae_ratio=e_c.mean() / e_f.mean(),
                                                dif=mdc, p=pc))

        # encompassing: uma linha por (t, A) com F, D, M
        w = da[da.modelo.isin(["M", "D"])].pivot_table(index=["t", "A", "hA", "y", "focus"], columns="modelo",
                                                         values="prev").reset_index()
        for hA, g in w.groupby("hA"):
            G = g.A.nunique()
            X = sm.add_constant(np.column_stack([g.focus - g.D, g.M - g.D]))
            f = sm.OLS((g.y - g.D).values, X).fit(cov_type="cluster", cov_kwds={"groups": g.A.values})
            out["encompassing"].append(dict(amostra=nome_am, hA=hA, n=len(g), n_alvos=G, alfa=f.params[0],
                                            beta_F=f.params[1], se_F=f.bse[1], p_F_gt0=stats.t.sf(f.tvalues[1], G - 1),
                                            beta_M=f.params[2], se_M=f.bse[2], p_M_bilat=2 * stats.t.sf(abs(f.tvalues[2]), G - 1)))
        # robustez de D: PTX sem a ancora na PTAX de t; premio a termo medio = D / PTAX_t - 1
        b = da[da.modelo == "D"]
        for hA, g in b.groupby("hA"):
            for nome_d, col in [("D", "D"), ("D_bruto", "D_bruto")]:
                jm, pj2, pj1 = t_media(g[col] - g.focus, g.A.values)
                out["d_robustez"].append(dict(amostra=nome_am, versao=nome_d, hA=hA, n=len(g), J=jm, p_J_gt0=pj1,
                                              mae=(g.y - g[col]).abs().mean(),
                                              premio_medio=(g[col] / g.ptax_t - 1).mean()))

    for nome, x in out.items():
        df = pd.DataFrame(x).round(4)
        df.to_csv(SAIDA / f"p2b_{nome}.csv", index=False)
        print(f"\n== {nome}\n" + df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
