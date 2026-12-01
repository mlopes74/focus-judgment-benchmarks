"""P1 v2: beta com intercepto (principal) e sem intercepto (comparacao do artigo). Pre-registro: P1 revisao v2.

s = -1 (IPCA): otimismo = y - F; J = M - F; decomposicao y - F = (y - M) + J.
Principal:   y - M = a + b (F - M) + u     (a = vies constante; H1/H3: b < 1; H4: a > 0)
Comparacao:  y - M =     b (F - M) + u     (artigo)
Inferencia: EP cluster por ano-alvo com t(G-1); wild cluster bootstrap (Webb, 9999, seed 0), restrito sob b = 1.
J: teste unilateral J > 0 com t(G-1). Corte por sinal de J so com >= 10 anos-alvo.
Amostras: completa (snapshots 2002+) e robustez desde 2006 (janela cheia do AR(1)).
Correcao em tempo real e choques como na v1 (choques com erro medio e absoluto).

Uso: .venv/Scripts/python scripts/p1_beta_ipca_v2.py   (local; le dados/contrafactual/p1_ipca.parquet)
Saidas: dados/resultados/p1v2_{decomposicao,beta,beta_sinal,correcao,choques}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "dados" / "contrafactual" / "p1_ipca.parquet"
SAIDA = RAIZ / "dados" / "resultados"
MODELOS = ["M", "chronos2", "timesfm25", "naive", "ar1"]
B_REPS, SEED, MIN_ALVOS_SINAL = 9999, 0, 10
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def fit_cluster(y, X, g):
    f = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    return f.params, f.bse


def wild_p_beta_lt1(y, x, g, intercepto, rng):
    """p unilateral (b < 1) por wild cluster bootstrap restrito sob b = 1 (Webb)."""
    X = np.column_stack([np.ones_like(x), x]) if intercepto else x[:, None]
    k = 1 if intercepto else 0
    b, se = fit_cluster(y, X, g)
    t_obs = (b[k] - 1) / se[k]
    # modelo restrito: y - x = a + e  (ou e, sem intercepto)
    yr = y - x
    if intercepto:
        a_r = yr.mean()
        fitted, res = a_r + x, yr - a_r
    else:
        fitted, res = x.copy(), yr
    grupos, idx = np.unique(g, return_inverse=True)
    ts = np.empty(B_REPS)
    for r in range(B_REPS):
        w = rng.choice(WEBB, size=len(grupos))[idx]
        yb = fitted + res * w
        bb, seb = fit_cluster(yb, X, g)
        ts[r] = (bb[k] - 1) / seb[k]
    return float((ts <= t_obs).mean())


def regs(g, rng):
    y, x, cl = g.yM.values, g.FM.values, g.A.values
    G = g.A.nunique()
    out = {}
    (a, b), (sa, sb) = fit_cluster(y, sm.add_constant(x), cl)
    out.update(alfa=a, se_alfa=sa, p_alfa_gt0=stats.t.sf(a / sa, G - 1),
               beta=b, se_beta=sb, p_beta_lt1=stats.t.cdf((b - 1) / sb, G - 1),
               p_beta_lt1_wild=wild_p_beta_lt1(y, x, cl, True, rng))
    (b0,), (s0,) = fit_cluster(y, x[:, None], cl)
    out.update(beta_sem_int=b0, se_sem_int=s0, p_lt1_sem_int=stats.t.cdf((b0 - 1) / s0, G - 1),
               p_lt1_sem_int_wild=wild_p_beta_lt1(y, x, cl, False, rng))
    return out


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(ENTRADA).sort_values(["t", "A"])
    d["t"] = pd.to_datetime(d["t"])
    d = d.assign(otim_F=d.y - d.focus, otim_M=d.y - d.prev, J=d.prev - d.focus, yM=d.y - d.prev, FM=d.focus - d.prev)
    amostras = {"2002+": d, "2006+": d[d.t >= "2006-01-01"]}

    dec, bet, sinal, corr, choq = [], [], [], [], []
    for nome_am, da in amostras.items():
        for (mod, hA), g in da[da.modelo.isin(MODELOS)].groupby(["modelo", "hA"]):
            G = g.A.nunique()
            jm, js = fit_cluster(g.J.values, np.ones(len(g)), g.A.values)
            dec.append(dict(amostra=nome_am, modelo=mod, hA=hA, n=len(g), n_alvos=G, otim_focus=g.otim_F.mean(),
                            otim_mec=g.otim_M.mean(), J=jm[0], p_J_gt0=stats.t.sf(jm[0] / js[0], G - 1),
                            share_J=jm[0] / g.otim_F.mean(), mae_focus=g.otim_F.abs().mean(), mae_mec=g.otim_M.abs().mean()))
            bet.append(dict(amostra=nome_am, modelo=mod, hA=hA, n=len(g), n_alvos=G, **regs(g, rng)))
            for s_nome, gs in [("J>0", g[g.J > 0]), ("J<=0", g[g.J <= 0])]:
                Gs = gs.A.nunique()
                if Gs >= MIN_ALVOS_SINAL:
                    (bs,), (ss,) = fit_cluster(gs.yM.values, gs.FM.values[:, None], gs.A.values)
                    sinal.append(dict(amostra=nome_am, modelo=mod, hA=hA, sinal=s_nome, n=len(gs), n_alvos=Gs,
                                      beta_sem_int=bs, se=ss, p_lt1=stats.t.cdf((bs - 1) / ss, Gs - 1)))
                else:
                    sinal.append(dict(amostra=nome_am, modelo=mod, hA=hA, sinal=s_nome, n=len(gs), n_alvos=Gs,
                                      beta_sem_int=np.nan, se=np.nan, p_lt1=np.nan))
            if nome_am == "2002+":
                for A in (2002, 2015, 2021):
                    ga = g[g.A == A]
                    choq.append(dict(modelo=mod, hA=hA, A=A, n=len(ga), erro_mec=ga.otim_M.mean(),
                                     erro_abs_mec=ga.otim_M.abs().mean(), erro_focus=ga.otim_F.mean(),
                                     erro_abs_focus=ga.otim_F.abs().mean()))
            # correcao em tempo real (alvos ja realizados: A < ano(t))
            lam_hat = []
            for t in g.t:
                tr = g[g.A < t.year]
                lam_hat.append(np.nan if len(tr) < 36 else float(np.clip((tr.yM * tr.FM).sum() / (tr.FM ** 2).sum(), 0, 1)))
            gg = g.assign(lam_hat=lam_hat).dropna(subset=["lam_hat"])
            e_f = (gg.y - gg.focus).abs()
            for regra, lam in [("lambda_0.5", 0.5), ("lambda_hat", gg.lam_hat), ("lambda_0", 0.0)]:
                e_c = (gg.y - (gg.prev + lam * gg.FM)).abs()
                dl = (e_c - e_f).groupby(gg.A).mean()
                tt = dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl)))
                corr.append(dict(amostra=nome_am, modelo=mod, hA=hA, regra=regra, n=len(gg), n_alvos=gg.A.nunique(),
                                 mae_ratio=e_c.mean() / e_f.mean(), t_dif=tt, p=2 * stats.t.sf(abs(tt), len(dl) - 1)))

    for nome, x in [("decomposicao", dec), ("beta", bet), ("beta_sinal", sinal), ("correcao", corr), ("choques", choq)]:
        df = pd.DataFrame(x).round(4)
        df.to_csv(SAIDA / f"p1v2_{nome}.csv", index=False)
        print(f"\n== {nome}\n" + df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
