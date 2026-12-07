"""Momentos da formula do peso de combinacao, por benchmark (descritivo; pedido pelo parecer simulado, rodada 3).

beta = (s2_B - s_FB) / (s2_B + s2_F - 2 s_FB), com e_B = y - B, e_F = y - F (variancias e covariancia amostrais).
Para cada pais, variavel, horizonte e benchmark grava: desvio-padrao de e_B e de e_F, correlacao entre os dois,
razao s_FB / s2_F (o peso sobe com s2_B se a razao for < 1 e passa de um se for > 1), beta pela formula e beta da
regressao (conferencia).

Brasil: dados/resultados/p4a_painel.parquet (snapshots 2002+, versao principal; D com todos os snapshots).
Mexico: dados/resultados/p6_painel.parquet (t0 e t1).
Saidas: dados/resultados/p6_momentos.csv, p6_choques_razao.csv (menor razao de erro nos anos de choque) e
        p6_placar.csv (veredito de cada hipotese e previsao registrada do P6)

Uso: .venv/Scripts/python scripts/p6_momentos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "dados" / "resultados"
NOME = {"ipca": "inflacao", "selic": "juros", "cambio": "cambio"}


def momentos(g):
    eB, eF = (g.y - g.prev).values, (g.y - g.focus).values
    c = np.cov(eB, eF)
    sB2, sF2, sFB = c[0, 0], c[1, 1], c[0, 1]
    b_reg = np.polyfit(g.focus - g.prev, g.y - g.prev, 1)[0]
    return dict(n=len(g), dp_eB=np.sqrt(sB2), dp_eF=np.sqrt(sF2), corr=sFB / np.sqrt(sB2 * sF2), razao_cov_varF=sFB / sF2,
                beta_formula=(sB2 - sFB) / (sB2 + sF2 - 2 * sFB), beta_regressao=b_reg)


def main():
    br = pd.read_parquet(RES / "p4a_painel.parquet")
    br["t"] = pd.to_datetime(br.t)
    br = br[(br.t >= "2002-01-01") & (~br.flag_iqr | (br.modelo == "D"))]
    br = br.assign(pais="Brasil", info="t", variavel=br.variavel.map(NOME))
    mx = pd.read_parquet(RES / "p6_painel.parquet")
    mx = mx[~mx.flag_iqr].assign(pais="Mexico")
    cols = ["pais", "info", "variavel", "hA", "modelo", "focus", "y", "prev"]
    p = pd.concat([br[cols], mx[cols]], ignore_index=True)
    out = [dict(pais=pa, info=i, variavel=v, hA=h, modelo=m, **momentos(g))
           for (pa, i, v, h, m), g in p.groupby(["pais", "info", "variavel", "hA", "modelo"])]
    t = pd.DataFrame(out)
    assert np.allclose(t.beta_formula, t.beta_regressao, atol=1e-8)
    t.round(4).to_csv(RES / "p6_momentos.csv", index=False)
    # contaminacao no Mexico: menor razao entre o erro absoluto de chronos2/timesfm25 e o do macrocast nos anos
    # de choque registrados (alerta se < 0,5)
    c = pd.read_csv(RES / "p6_choques.csv")
    k = ["variavel", "info", "hA", "A"]
    mc = c[c.modelo == "macrocast"].set_index(k).erro_abs
    r = c[c.modelo.isin(["chronos2", "timesfm25"])].set_index(k)
    r = r.assign(razao=r.erro_abs / mc.reindex(r.index).values).reset_index()
    r = r.sort_values("razao")[k + ["modelo", "erro_abs", "razao"]]
    r.round(4).to_csv(RES / "p6_choques_razao.csv", index=False)
    print(r.groupby("info").head(2).round(3).to_string(index=False), "| celulas:", r.groupby(k).ngroups)
    # placar das hipoteses e previsoes registradas do P6 (criterios da secao P6 do pre-registro)
    h = pd.read_csv(RES / "p6_hipoteses.csv").set_index(["info", "hA"])
    o = pd.read_csv(RES / "p6_ordem.csv")
    o = o[(o.variavel == "cambio") & (o.amostra == "2002+")].set_index(["info", "hA"]).spearman_beta_rmse
    b = pd.read_csv(RES / "p6_beta.csv").set_index(["variavel", "info", "hA", "modelo"])
    v = pd.read_csv(RES / "p6_vies.csv").set_index(["variavel", "hA"])
    mec = ["M", "macrocast", "M3", "ar1", "naive", "chronos2", "timesfm25"]
    rej = lambda i, hh, m: bool(b.loc[("cambio", i, hh, m), "p_beta_lt1_wild"] < 0.05)
    pb6 = {i: any(rej(i, hh, "M") != rej(i, hh, m) for hh in (0, 1) for m in ("macrocast", "ar1")) for i in ("t0", "t1")}
    pb5 = all(b.loc[(var, "t0", 1, m), "p_beta_lt1_wild"] >= 0.05 for var in ("inflacao", "juros") for m in mec)
    pl = [dict(item="HB1", criterio="cambio, ano corrente, beta < 1 contra naive, t0, Holm entre HB1 e HB2, 5%",
               valor=h.loc[("t0", 0), "p_holm"], confirmada=bool(h.loc[("t0", 0), "rejeita_5pct"])),
          dict(item="HB2", criterio="cambio, ano seguinte, idem", valor=h.loc[("t0", 1), "p_holm"],
               confirmada=bool(h.loc[("t0", 1), "rejeita_5pct"])),
          dict(item="PB3 ano seguinte", criterio="Spearman beta x REQM >= 0,5 (t0)", valor=o[("t0", 1)],
               confirmada=bool(o[("t0", 1)] >= 0.5)),
          dict(item="PB3 ano corrente", criterio="Spearman beta x REQM >= 0,5 (t0)", valor=o[("t0", 0)],
               confirmada=bool(o[("t0", 0)] >= 0.5)),
          dict(item="PB4", criterio="inflacao do ano seguinte: media de y - F > 0 e F acima da meta",
               valor=v.loc[("inflacao", 1), "erro_focus"],
               confirmada=bool(v.loc[("inflacao", 1), "erro_focus"] > 0 and b.loc[("inflacao", "t0", 1, "meta"), "J"] < 0)),
          dict(item="PB5", criterio="inflacao e juros, ano seguinte: beta = 1 nao rejeitado contra nenhum mecanico",
               valor=np.nan, confirmada=pb5),
          dict(item="PB6 em t0", criterio="cambio: decisao contra M difere da decisao contra macrocast ou ar1",
               valor=np.nan, confirmada=pb6["t0"]),
          dict(item="PB6 em t1", criterio="idem, data t1", valor=np.nan, confirmada=pb6["t1"])]
    pd.DataFrame(pl).round(4).to_csv(RES / "p6_placar.csv", index=False)
    print(pd.DataFrame(pl).to_string(index=False))
    s = t[(t.variavel == "cambio") & (t.hA == 1) & t["info"].isin(["t", "t0"])]
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
