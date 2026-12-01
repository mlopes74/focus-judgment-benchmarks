"""P1: decomposicao do otimismo, pass-through beta e correcao em tempo real (pre-registro P1).

s = -1 (IPCA): otimismo = y - F; julgamento J = M - F; decomposicao y - F = (y - M) + J.
beta: y - M = beta (F - M) + u, sem intercepto.
  EP principal: cluster por ano-alvo A. Conferencia: Newey-West (24 defasagens, serie ordenada por t).
  Conservadora: uma observacao por (A, hA) = media dos snapshots.
Correcao: F_c = M + lambda (F - M); lambda = 0.5 fixo ou estimado em t com alvos ja realizados
(A tal que o IPCA de dez/A saiu antes de t, ou seja, A < ano(t)), min 36 obs, limitado a [0, 1].

Uso: .venv/Scripts/python scripts/p1_beta_ipca.py
Saidas: dados/resultados/p1_decomposicao.csv, p1_beta.csv, p1_beta_sinal.csv, p1_correcao.csv, p1_choques.csv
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


def beta_ols(y, x, cluster=None, nw_lags=None):
    r = sm.OLS(y, x[:, None])
    if cluster is not None:
        f = r.fit(cov_type="cluster", cov_kwds={"groups": cluster})
    else:
        f = r.fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    b, se = f.params[0], f.bse[0]
    g = len(np.unique(cluster)) if cluster is not None else len(y)
    dof = g - 1
    p1 = stats.t.cdf((b - 1) / se, dof)  # H0 beta = 1 contra beta < 1
    p0 = 2 * stats.t.sf(abs(b / se), dof)
    return b, se, p1, p0


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(ENTRADA).sort_values(["t", "A"])
    d["otim_F"] = d.y - d.focus
    d["otim_M"] = d.y - d.prev
    d["J"] = d.prev - d.focus
    d["yM"] = d.y - d.prev
    d["FM"] = d.focus - d.prev

    dec, bet, sinal, choq = [], [], [], []
    for (mod, hA), g in d.groupby(["modelo", "hA"]):
        if mod not in MODELOS:
            continue
        # media de J com EP cluster por alvo
        jm = sm.OLS(g.J.values, np.ones(len(g))).fit(cov_type="cluster", cov_kwds={"groups": g.A.values})
        dec.append(dict(modelo=mod, hA=hA, n=len(g), n_alvos=g.A.nunique(), otim_focus=g.otim_F.mean(),
                        otim_mec=g.otim_M.mean(), J=g.J.mean(), p_J=jm.pvalues[0],
                        share_J=g.J.mean() / g.otim_F.mean(),
                        mae_focus=g.otim_F.abs().mean(), mae_mec=g.otim_M.abs().mean()))
        b, se, p1, p0 = beta_ols(g.yM.values, g.FM.values, cluster=g.A.values)
        bnw, senw, p1nw, _ = beta_ols(g.yM.values, g.FM.values, nw_lags=24)
        a = g.groupby("A")[["yM", "FM"]].mean()
        ba, sea, p1a, _ = beta_ols(a.yM.values, a.FM.values, nw_lags=1)
        bet.append(dict(modelo=mod, hA=hA, n=len(g), n_alvos=g.A.nunique(), beta=b, se_cluster=se, p_beta_lt1=p1,
                        p_beta_eq0=p0, se_nw24=senw, p_beta_lt1_nw=p1nw, beta_media_alvo=ba, se_media_alvo=sea,
                        p_beta_lt1_media_alvo=p1a))
        for nome, gs in [("J>0", g[g.J > 0]), ("J<=0", g[g.J <= 0])]:
            if gs.A.nunique() >= 5:
                b, se, p1, _ = beta_ols(gs.yM.values, gs.FM.values, cluster=gs.A.values)
                sinal.append(dict(modelo=mod, hA=hA, sinal=nome, n=len(gs), n_alvos=gs.A.nunique(), beta=b, se=se, p_beta_lt1=p1))
        for A in (2002, 2015, 2021):
            ga = g[g.A == A]
            choq.append(dict(modelo=mod, hA=hA, A=A, erro_mec=ga.otim_M.mean(), erro_focus=ga.otim_F.mean()))

    # correcao em tempo real (expanding window)
    corr = []
    for (mod, hA), g in d.groupby(["modelo", "hA"]):
        if mod not in MODELOS:
            continue
        lam_hat = []
        for t, A in zip(g.t, g.A):
            treino = g[g.A < t.year]
            if len(treino) < 36:
                lam_hat.append(np.nan); continue
            lam = (treino.yM * treino.FM).sum() / (treino.FM ** 2).sum()
            lam_hat.append(float(np.clip(lam, 0, 1)))
        g = g.assign(lam_hat=lam_hat).dropna(subset=["lam_hat"])
        e_f = (g.y - g.focus).abs()
        for nome, lam in [("lambda_0.5", 0.5), ("lambda_hat", g.lam_hat), ("lambda_0", 0.0)]:
            fc = g.prev + lam * g.FM
            e_c = (g.y - fc).abs()
            dl = (e_c - e_f).groupby(g.A).mean()  # uma diferenca por alvo (evita sobreposicao)
            tt = dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl)))
            corr.append(dict(modelo=mod, hA=hA, regra=nome, n=len(g), n_alvos=g.A.nunique(),
                             mae_ratio=e_c.mean() / e_f.mean(), t_dif=tt, p=2 * stats.t.sf(abs(tt), len(dl) - 1)))

    for nome, x in [("decomposicao", dec), ("beta", bet), ("beta_sinal", sinal), ("correcao", corr), ("choques", choq)]:
        pd.DataFrame(x).round(4).to_csv(SAIDA / f"p1_{nome}.csv", index=False)
        print(f"\n== {nome}\n" + pd.DataFrame(x).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
