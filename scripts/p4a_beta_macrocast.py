"""P4a: MACROCAST contra o Focus nas tres variaveis (pre-registro: PREREGISTRO.md, etapa P4a). Roda local.

Converte os caminhos do MACROCAST (dados/contrafactual/p4a_caminhos.parquet) em previsoes de fim de ano:
  IPCA   anual de A composto como no P1 (realizado < m, nowcast em m, previsao depois)
  Selic  meta_t + soma acumulada das diferencas previstas ate o passo h_meses
  cambio PTAX_t x exp(soma acumulada / 100) ate o passo h_meses
Junta aos parquets de P1, P2 e P2b como modelo "macrocast" e "M3" = media(chronos2, timesfm25, macrocast).
Selic: analise principal sem os snapshots com flag_iqr (todos os benchmarks na mesma amostra); "todos" = robustez.

Estimativas para B em BENCH (decomposicao, beta com e sem intercepto + wild, acuracia, anos de choque) e
o criterio de robustez pre-registrado (decisao de H1 e sinal de J: macrocast x M).

Uso: .venv/Scripts/python scripts/p4a_beta_macrocast.py [--caminhos ARQ] [--saida DIR]
Saidas: dados/resultados/p4a_{decomposicao,beta,acuracia,choques,criterio}.csv e p4a_painel.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_beta_ipca_v2 import SEED, regs  # noqa: E402
from p1_contrafactual_ipca import anual  # noqa: E402
from p2b_beta_cambio import t_media  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
CF = RAIZ / "dados" / "contrafactual"
BENCH = ["M", "macrocast", "M3", "chronos2", "timesfm25", "naive", "ar1"]
ETAPAS = {"ipca": ("p1_ipca.parquet", ["2002+", "2006+"], (2002, 2015, 2021)),
          "selic": ("p2_selic.parquet", ["2002+", "2006+"], (2008, 2016, 2020, 2021, 2022)),
          "cambio": ("p2b_cambio.parquet", ["2002+", "2006+", "2010+"], (2002, 2008, 2015, 2020, 2024))}


def prev_macrocast(var, base, cam, ent, ipca_p):
    out = []
    for r in base.itertuples():
        c = cam[(var, r.mes)]
        hm = int(r.h_meses)
        if var == "ipca":
            out.append(anual(ipca_p, pd.Period(r.mes, "M"), r.nowcast, c, int(r.A)))
        elif var == "selic":
            out.append(ent[(var, r.mes)] + np.cumsum(c)[hm - 1])
        else:
            out.append(ent[(var, r.mes)] * np.exp(np.cumsum(c)[hm - 1] / 100))
    return np.array(out)


def painel(caminhos):
    cam_df = pd.read_parquet(caminhos).sort_values(["variavel", "mes", "passo"])
    cam = {k: g.q50.values for k, g in cam_df.groupby(["variavel", "mes"])}
    assert all(len(v) == 24 for v in cam.values())
    e = pd.read_parquet(CF / "p4a_entradas.parquet")
    ent = {(r.variavel, r.mes): r.ancora for r in e.itertuples()}
    flag = {r.mes for r in e.itertuples() if r.flag_iqr}
    ipca = pd.read_parquet(CF / "ipca_mensal_sgs433.parquet").set_index("mes")["ipca"]
    ipca.index = pd.PeriodIndex(ipca.index, freq="M")
    partes = []
    for var, (arq, _, _) in ETAPAS.items():
        d = pd.read_parquet(CF / arq)
        base = d[d.modelo == "naive"].copy()
        # ancora do MACROCAST = a mesma de naive na etapa (meta_t / PTAX_t / nowcast)
        col = {"ipca": "nowcast", "selic": "meta_t", "cambio": "ptax_t"}[var]
        assert np.allclose(base[col].values, [ent[(var, m)] for m in base.mes]), f"ancora divergente: {var}"
        mc = base.assign(modelo="macrocast", prev=prev_macrocast(var, base, cam, ent, ipca))
        d = pd.concat([d, mc], ignore_index=True)
        m3 = (d[d.modelo.isin(["chronos2", "timesfm25", "macrocast"])].groupby(["t", "A"]).prev
              .agg(["mean", "size"]).reset_index())
        assert (m3["size"] == 3).all()
        d = pd.concat([d, base.drop(columns="prev").merge(m3[["t", "A", "mean"]].rename(columns={"mean": "prev"}),
                                                          on=["t", "A"]).assign(modelo="M3")], ignore_index=True)
        d["variavel"] = var
        d["flag_iqr"] = (var == "selic") & d.mes.isin(flag)
        partes.append(d[["variavel", "t", "mes", "A", "hA", "h_meses", "focus", "y", "modelo", "prev", "flag_iqr"]])
    return pd.concat(partes, ignore_index=True)


def painel_de_largo(arq):
    """painel ja montado, em formato largo (uma coluna por modelo; usado para rodar o bootstrap no Colab)."""
    w = pd.read_csv(arq)
    ids = ["variavel", "t", "A", "hA", "focus", "y", "flag_iqr"]
    return w.melt(id_vars=ids, var_name="modelo", value_name="prev")


def main(caminhos, saida, largo=None):
    saida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    p = painel(caminhos) if largo is None else painel_de_largo(largo)
    p["t"] = pd.to_datetime(p.t)
    if largo is None:
        p.to_parquet(saida / "p4a_painel.parquet", index=False)
    p = p.sort_values(["variavel", "t", "A"]).assign(eF=p.y - p.focus, eB=p.y - p.prev, J=p.prev - p.focus,
                                                    yM=p.y - p.prev, FM=p.focus - p.prev)
    out = {k: [] for k in ["decomposicao", "beta", "acuracia", "choques"]}
    for var, (_, ams, choques) in ETAPAS.items():
        dv = p[p.variavel == var]
        versoes = {"principal": dv[~dv.flag_iqr]}
        if var == "selic":
            versoes["todos"] = dv
        for versao, dvv in versoes.items():
            for am in ams:
                da = dvv[dvv.t >= f"{am[:4]}-01-01"]
                for (mod, hA), g in da[da.modelo.isin(BENCH)].groupby(["modelo", "hA"]):
                    G, cl = g.A.nunique(), g.A.values
                    chave = dict(variavel=var, versao=versao, amostra=am, modelo=mod, hA=hA, n=len(g), n_alvos=G)
                    jm, pj2, pj1 = t_media(g.J, cl)
                    out["decomposicao"].append(dict(**chave, erro_focus=g.eF.mean(), erro_bench=g.eB.mean(), J=jm,
                                                    p_J_bilat=pj2, p_J_gt0=pj1))
                    out["beta"].append(dict(**chave, **regs(g, rng)))
                    md, p2, p1 = t_media(g.eB.abs() - g.eF.abs(), cl)
                    out["acuracia"].append(dict(**chave, mae_focus=g.eF.abs().mean(), mae_bench=g.eB.abs().mean(),
                                                rmse_focus=np.sqrt((g.eF ** 2).mean()),
                                                rmse_bench=np.sqrt((g.eB ** 2).mean()), dif_mae=md, p_bilat=p2,
                                                p_focus_melhor=p1))
                    if am == "2002+":
                        for A in choques:
                            ga = g[g.A == A]
                            out["choques"].append(dict(variavel=var, versao=versao, modelo=mod, hA=hA, A=A, n=len(ga),
                                                       erro=ga.eB.mean(), erro_abs=ga.eB.abs().mean(),
                                                       erro_focus=ga.eF.mean()))
    res = {k: pd.DataFrame(v) for k, v in out.items()}
    # criterio pre-registrado: h_A = 1, 2002+, versao principal; macrocast x M
    b, dec = res["beta"], res["decomposicao"]
    sel = lambda df, mod: df[(df.versao == "principal") & (df.amostra == "2002+") & (df.hA == 1) & (df.modelo == mod)].set_index("variavel")
    crit = []
    for var in ETAPAS:
        bM, bC = sel(b, "M").loc[var], sel(b, "macrocast").loc[var]
        jM, jC = sel(dec, "M").loc[var], sel(dec, "macrocast").loc[var]
        rej = lambda x: bool(x.p_beta_lt1_wild < 0.05)
        crit.append(dict(variavel=var, beta_M=bM.beta, p_wild_M=bM.p_beta_lt1_wild, beta_mc=bC.beta,
                         p_wild_mc=bC.p_beta_lt1_wild, J_M=jM.J, J_mc=jC.J,
                         mesma_decisao_H1=rej(bM) == rej(bC), mesmo_sinal_J=np.sign(jM.J) == np.sign(jC.J),
                         se_mantem=(rej(bM) == rej(bC)) and (np.sign(jM.J) == np.sign(jC.J))))
    res["criterio"] = pd.DataFrame(crit)
    for nome, df in res.items():
        df.round(4).to_csv(saida / f"p4a_{nome}.csv", index=False)
    show = res["beta"]
    show = show[(show.amostra == "2002+") & (show.hA == 1) & show.modelo.isin(["M", "macrocast", "M3", "naive"])]
    print(show[["variavel", "versao", "modelo", "n_alvos", "alfa", "beta", "p_beta_lt1_wild", "beta_sem_int"]].round(3).to_string(index=False))
    print(res["criterio"].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--caminhos", default=str(CF / "p4a_caminhos.parquet"))
    ap.add_argument("--saida", default=str(RAIZ / "dados" / "resultados"))
    ap.add_argument("--largo", default=None, help="CSV largo do painel ja montado (pula a montagem)")
    a = ap.parse_args()
    main(Path(a.caminhos), Path(a.saida), a.largo)
