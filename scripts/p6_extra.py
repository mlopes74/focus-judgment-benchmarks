"""P6, analises auxiliares (exploratorias; adendo do pre-registro P6):

  p6_vies.csv            erro medio da pesquisa mexicana (y - F) por variavel e horizonte, com EP por cluster de
                         ano-alvo, p bilateral, mediana por alvo, retirada de um alvo e parcela dos tres maiores
  p6_juros_objetivo.csv  juros com a taxa-objetivo (SIE SF61745) como realizado, no lugar do fondeo bancario;
                         as previsoes dos benchmarks nao mudam

Uso: .venv/Scripts/python scripts/p6_extra.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_banxico as p6  # noqa: E402
from p1_beta_ipca_v2 import SEED, fit_cluster, regs  # noqa: E402
from p2b_beta_cambio import t_media  # noqa: E402

RES = p6.RES
MODS = ["M", "macrocast", "M3", "ar1", "naive", "chronos2", "timesfm25"]


def objetivo():
    arq = p6.BX / "sie_tasa_objetivo.parquet"
    if not arq.exists():
        d = pd.DataFrame(p6.sie("SF61745/datos/2008-01-01/2026-12-31")[0]["datos"])
        d = d[~d.dato.isin(["N/E", ""])]
        pd.DataFrame({"data": pd.to_datetime(d.fecha, format="%d/%m/%Y"),
                      "valor": d.dato.astype(float)}).to_parquet(arq, index=False)
    return pd.read_parquet(arq).set_index("data")["valor"].sort_index()


def vies(p):
    out = []
    g0 = p[(p.modelo == "naive") & (p["info"] == "t0")]
    for (var, hA), g in g0.groupby(["variavel", "hA"]):
        e, G = g.y - g.focus, g.A.nunique()
        (m,), (se,) = fit_cluster(e.values, np.ones((len(e), 1)), g.A.values)
        por_alvo = e.groupby(g.A).mean()
        loo = pd.Series({A: e[g.A != A].mean() for A in por_alvo.index})
        tres = por_alvo.sort_values(ascending=False).head(3)
        sem = g[~g.A.isin(tres.index)]
        m3, p3, _ = t_media(sem.y - sem.focus, sem.A.values)
        out.append(dict(variavel=var, hA=hA, n=len(g), n_alvos=G, erro_focus=m, se=se,
                        p_bilat=2 * stats.t.sf(abs(m / se), G - 1), mediana_por_alvo=por_alvo.median(),
                        loo_min=loo.min(), loo_min_A=loo.idxmin(), loo_max=loo.max(), loo_max_A=loo.idxmax(),
                        tres_maiores=" ".join(str(a) for a in sorted(tres.index)),
                        parcela_tres_maiores=tres.sum() / por_alvo.sum(), erro_sem_tres=m3, p_sem_tres_bilat=p3))
    return pd.DataFrame(out)


def juros(p, rng):
    alvo = objetivo()
    g0 = p[(p.variavel == "juros") & p.modelo.isin(MODS) & ~p.flag_iqr].copy()
    g0["y_fondeo"] = g0.y
    g0["y"] = [p6.valor_em(alvo, pd.Timestamp(int(A), 12, 31)) for A in g0.A]
    g0 = g0.assign(yM=g0.y - g0.prev, FM=g0.focus - g0.prev)
    out = []
    for (info, hA, mod), g in g0.groupby(["info", "hA", "modelo"]):
        G = g.A.nunique()
        ef, pef, _ = t_media(g.y - g.focus, g.A.values)
        r = regs(g, rng) if info == "t0" else {}
        (a, b), (sa, sb) = fit_cluster(g.yM.values, np.column_stack([np.ones(len(g)), g.FM.values]), g.A.values)
        out.append(dict(info=info, hA=hA, modelo=mod, n=len(g), n_alvos=G, erro_focus=ef, p_erro_focus_bilat=pef,
                        fondeo_menos_objetivo=(g.y_fondeo - g.y).groupby(g.A).first().mean(), beta=b, se_beta=sb,
                        p_beta_lt1_wild=r.get("p_beta_lt1_wild", np.nan)))
    return pd.DataFrame(out)


def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(RES / "p6_painel.parquet")
    v = vies(p)
    v.round(4).to_csv(RES / "p6_vies.csv", index=False)
    print(v.round(3).to_string(index=False))
    j = juros(p, rng)
    j.round(4).to_csv(RES / "p6_juros_objetivo.csv", index=False)
    print(j.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
