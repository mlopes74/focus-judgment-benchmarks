"""P4a: entradas do MACROCAST (pre-registro: PREREGISTRO.md, etapa P4a). Roda local.

Reconstroi o contexto de cada snapshot de P1 (IPCA), P2 (Selic) e P2b (cambio) com as funcoes de cada etapa,
confere com n_ctx e soma_ctx gravados e aplica a transformacao estacionaria pre-registrada:
  IPCA   x = contexto do P1 (variacoes mensais %, jan/1996..m-1 + nowcast de m), start 1996-01
  Selic  x = diff(meta de fim de mes, jan/2000..m-1, + meta em t), em p.p., start 2000-02
  cambio x = 100 * diff(log PTAX de fim de mes, jan/2000..m-1, + PTAX em t), start 2000-02
Safra do checkpoint = min(ano(t) - 1, 2023). Selic: flag_iqr = IQR(x) < 0,01 (excluidos da analise principal).

Saida: dados/contrafactual/p4a_entradas.parquet (variavel, mes, t, start, safra, ancora, iqr, flag_iqr, x)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_contrafactual_ipca as p1  # noqa: E402
import p2_contrafactual_selic as p2  # noqa: E402
import p2b_contrafactual_cambio as p2b  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "dados" / "contrafactual"
ULTIMA_SAFRA = 2023
IQR_MIN = 0.01


def conferir(ctx, r, m):
    assert len(ctx) == r.n_ctx and abs(ctx.sum() - r.soma_ctx) < 1e-6, f"contexto divergente em {m}"


def main():
    linhas = []
    # IPCA
    ipca = pd.read_parquet(SAIDA / "ipca_mensal_sgs433.parquet").set_index("mes")["ipca"]
    ipca.index = pd.PeriodIndex(ipca.index, freq="M")
    snaps, _ = p1.ler_entradas(ipca)
    for s in snaps:
        x = s["ctx"]
        linhas.append(dict(variavel="ipca", mes=str(s["mes"]), t=s["t"], start="1996-01", ancora=float(x[-1]), x=x))
    # Selic
    meta = p2.meta_diaria()
    for r in pd.read_csv(SAIDA / "p2_entradas.csv").itertuples():
        m, t = pd.Period(r.mes, "M"), pd.Timestamp(r.t)
        c = p2.contexto(meta, m, t)
        conferir(c, r, m)
        linhas.append(dict(variavel="selic", mes=r.mes, t=t, start="2000-02", ancora=float(c[-1]), x=np.diff(c)))
    # cambio
    px = pd.read_parquet(SAIDA / "ptax_sgs1.parquet").set_index("data")["ptax"].sort_index()
    for r in pd.read_csv(SAIDA / "p2b_entradas.csv").itertuples():
        m, t = pd.Period(r.mes, "M"), pd.Timestamp(r.t)
        c = p2b.contexto(px, m, t)
        conferir(c, r, m)
        linhas.append(dict(variavel="cambio", mes=r.mes, t=t, start="2000-02", ancora=float(c[-1]),
                           x=100 * np.diff(np.log(c))))
    d = pd.DataFrame(linhas)
    d["safra"] = np.minimum(pd.to_datetime(d.t).dt.year - 1, ULTIMA_SAFRA)
    d["iqr"] = [float(np.subtract(*np.quantile(x, [0.75, 0.25]))) for x in d.x]
    d["flag_iqr"] = (d.variavel == "selic") & (d.iqr < IQR_MIN)
    # o primeiro mes da historia mais (len - 1) meses tem de cair no mes do snapshot
    fim = [pd.Period(s, "M") + len(x) - 1 for s, x in zip(d.start, d.x)]
    assert all(f == pd.Period(m, "M") for f, m in zip(fim, d.mes)), "start inconsistente com o contexto"
    d["x"] = d.x.apply(lambda v: [float(a) for a in v])
    d.to_parquet(SAIDA / "p4a_entradas.parquet", index=False)
    print(d.groupby("variavel").agg(n=("mes", "size"), flag=("flag_iqr", "sum"), safra_min=("safra", "min"),
                                    safra_max=("safra", "max"), len_min=("x", lambda s: s.map(len).min())))


if __name__ == "__main__":
    main()
