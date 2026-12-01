"""P1: contrafactual mecanico do IPCA anual do Focus (pre-registro: pesquisa/PREREGISTRO.md, etapa P1).

Para cada mes m de jan/2002 a dez/2025:
  t        = ultimo dia com Focus anual do IPCA no mes m
  historia = IPCA mensal (SGS 433) de jan/1996 ate m-1  +  nowcast = Focus mensal do mes m em t
  modelos  = chronos2, timesfm25 (zero-shot, medianas), naive, ar1 -> variacoes mensais de m+1 em diante
  anual(A) = prod(1+pi/100)-1 em jan-dez de A (realizado nos meses < m, nowcast em m, previsao depois)
para A em {Y, Y+1}, A <= 2025. Junta a mediana do Focus anual em t e o realizado.

Duas etapas (os modelos rodam no Colab; ver scripts/gerar_notebook_p1.py):
  --etapa entradas  (local)  baixa o SGS 433 e monta os snapshots em tempo real
                    -> dados/contrafactual/ipca_mensal_sgs433.parquet, p1_entradas.parquet
  --etapa modelos   (Colab)  le as entradas, roda os modelos e monta os anuais
                    -> dados/contrafactual/p1_ipca.parquet, p1_ipca_versoes.json
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

RAIZ = Path(__file__).resolve().parents[1]
FOCUS = RAIZ / "dados" / "focus"
SAIDA = RAIZ / "dados" / "contrafactual"
INICIO_HIST = "1996-01-01"
SNAP_INI, SNAP_FIM = pd.Period("2002-01", "M"), pd.Period("2025-12", "M")
ULTIMO_ALVO = 2025
H = 24  # passos mensais previstos (maximo necessario: 23)
SEED = 0
# revisoes fixas dos checkpoints no Hugging Face (as usadas nas rodadas de 2026-11-25)
CKPT = {"chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
        "timesfm25": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3")}


def baixar_ipca():
    arq = SAIDA / "ipca_mensal_sgs433.parquet"
    if arq.exists():
        return pd.read_parquet(arq).set_index("mes")["ipca"]
    partes = []
    for ini, fim in [("01/01/1996", "31/12/2005"), ("01/01/2006", "31/12/2015"), ("01/01/2016", "31/12/2026")]:
        url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=json&dataInicial={ini}&dataFinal={fim}"
        r = requests.get(url, timeout=120, headers={"User-Agent": "pesquisa-academica"})
        r.raise_for_status()
        partes.append(pd.DataFrame(r.json()))
    d = pd.concat(partes)
    d["mes"] = pd.to_datetime(d["data"], format="%d/%m/%Y").dt.to_period("M").astype(str)
    d["ipca"] = d["valor"].astype(float)
    d = d.drop_duplicates("mes").sort_values("mes")[["mes", "ipca"]]
    d.to_parquet(arq, index=False)
    return d.set_index("mes")["ipca"]


def montar_snapshots(ipca):
    fa = pd.read_parquet(FOCUS / "focus_anual.parquet")
    fa = fa[fa.indicador == "IPCA"].assign(data=lambda x: pd.to_datetime(x.data))
    fm = pd.read_parquet(FOCUS / "focus_mensal_ipca.parquet")
    fm = fm.assign(data=pd.to_datetime(fm.Data), ref=pd.to_datetime(fm.DataReferencia, format="%m/%Y").dt.to_period("M"))
    ipca_p = ipca.copy()
    ipca_p.index = pd.PeriodIndex(ipca_p.index, freq="M")

    snaps, log = [], []
    for m in pd.period_range(SNAP_INI, SNAP_FIM, freq="M"):
        dias = fa.data[fa.data.dt.to_period("M") == m]
        if dias.empty:
            log.append(f"{m}: sem Focus anual"); continue
        t = dias.max()
        now = fm[(fm.data == t) & (fm.ref == m)]["Mediana"]
        if now.empty:
            log.append(f"{m}: sem nowcast em {t.date()}"); continue
        hist = ipca_p[(ipca_p.index >= pd.Period(INICIO_HIST[:7], "M")) & (ipca_p.index <= m - 1)]
        if hist.index.max() != m - 1:
            log.append(f"{m}: IPCA de {m-1} ausente"); continue
        ctx = np.append(hist.values, float(now.iloc[0]))
        focus_t = fa[(fa.data == t)].set_index("ano_ref")["mediana"]
        snaps.append({"mes": m, "t": t, "ctx": ctx, "focus": focus_t.to_dict()})
    return snaps, log


def prever_chronos2(ctxs):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(CKPT["chronos2"][0], revision=CKPT["chronos2"][1], device_map="cuda" if torch.cuda.is_available() else "cpu")
    q, _ = pipe.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in ctxs],
                                  prediction_length=H, quantile_levels=[0.5])
    return np.stack([x[0, :, 0].numpy() for x in q])


def prever_timesfm25(ctxs):
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(CKPT["timesfm25"][0], revision=CKPT["timesfm25"][1])
    model.compile(timesfm.ForecastConfig(  # configuracao do model card
        max_context=1024, max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,
        force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    _, quant = model.forecast(horizon=H, inputs=[c.astype(np.float64) for c in ctxs])
    return quant[:, :H, 5]  # indice 0 = media; 1..9 = q10..q90 -> 5 = mediana


def prever_naive(ctxs):
    return np.stack([np.full(H, c[-12:].mean()) for c in ctxs])


def prever_ar1(ctxs, meses_fim):
    out = []
    for c, m in zip(ctxs, meses_fim):
        x = c[-121:]  # 120 pares (x_{t-1}, x_t)
        meses = pd.period_range(end=m, periods=len(x), freq="M").month.values
        X = np.column_stack([np.eye(12)[meses[1:] - 1], x[:-1]])
        b = np.linalg.lstsq(X, x[1:], rcond=None)[0]
        prev, ult, mes = [], x[-1], m
        for _ in range(H):
            mes = mes + 1
            ult = b[mes.month - 1] + b[12] * ult
            prev.append(ult)
        out.append(prev)
    return np.array(out)


def anual(ipca_p, mes_snap, nowcast, prev, A):
    vals = []
    for k in pd.period_range(f"{A}-01", f"{A}-12", freq="M"):
        if k < mes_snap:
            vals.append(ipca_p[k])
        elif k == mes_snap:
            vals.append(nowcast)
        else:
            vals.append(prev[(k - mes_snap).n - 1])
    return (np.prod(1 + np.array(vals) / 100) - 1) * 100


def etapa_entradas():
    SAIDA.mkdir(parents=True, exist_ok=True)
    ipca = baixar_ipca()
    snaps, log = montar_snapshots(ipca)
    print(f"{len(snaps)} snapshots; descartes: {log}", flush=True)
    # o contexto nao e gravado: e o SGS 433 de jan/1996 a m-1 mais o nowcast; grava-se n e soma para conferir
    linhas = [dict(mes=str(s["mes"]), t=s["t"], nowcast=float(s["ctx"][-1]), n_ctx=len(s["ctx"]),
                   soma_ctx=round(float(s["ctx"].sum()), 6),
                   focus=json.dumps({int(k): float(v) for k, v in s["focus"].items()})) for s in snaps]
    pd.DataFrame(linhas).to_parquet(SAIDA / "p1_entradas.parquet", index=False)
    (SAIDA / "p1_entradas_log.json").write_text(json.dumps(log, indent=2))


def ler_entradas(ipca_p):
    e = pd.read_parquet(SAIDA / "p1_entradas.parquet")
    snaps = []
    for r in e.itertuples():
        m = pd.Period(r.mes, "M")
        hist = ipca_p[(ipca_p.index >= pd.Period(INICIO_HIST[:7], "M")) & (ipca_p.index <= m - 1)]
        ctx = np.append(hist.values, r.nowcast)
        assert len(ctx) == r.n_ctx and abs(ctx.sum() - r.soma_ctx) < 1e-6, f"contexto divergente em {m}"
        snaps.append(dict(mes=m, t=pd.Timestamp(r.t), ctx=ctx,
                          focus={int(k): v for k, v in json.loads(r.focus).items()}))
    log = json.loads((SAIDA / "p1_entradas_log.json").read_text())
    return snaps, log


def etapa_modelos():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ipca = pd.read_parquet(SAIDA / "ipca_mensal_sgs433.parquet").set_index("mes")["ipca"]
    ipca_p = ipca.copy()
    ipca_p.index = pd.PeriodIndex(ipca_p.index, freq="M")
    snaps, log = ler_entradas(ipca_p)
    print(f"{len(snaps)} snapshots", flush=True)
    ctxs = [s["ctx"] for s in snaps]
    meses = [s["mes"] for s in snaps]

    prev, tempos = {}, {}
    for nome, f in [("naive", lambda: prever_naive(ctxs)), ("ar1", lambda: prever_ar1(ctxs, meses)),
                    ("chronos2", lambda: prever_chronos2(ctxs)), ("timesfm25", lambda: prever_timesfm25(ctxs))]:
        t0 = time.time()
        prev[nome] = f()
        tempos[nome] = round(time.time() - t0, 1)
        print(f"{nome}: {tempos[nome]}s", flush=True)

    linhas = []
    for i, s in enumerate(snaps):
        Y = s["mes"].year
        for A in (Y, Y + 1):
            if A > ULTIMO_ALVO or A not in s["focus"]:
                continue
            y = anual(ipca_p, pd.Period(f"{A}-12", "M") + 1, None, None, A)
            base = dict(t=s["t"], mes=str(s["mes"]), A=A, hA=A - Y, h_meses=12 * (A - Y) + 12 - s["mes"].month,
                        focus=s["focus"][A], y=y, nowcast=s["ctx"][-1])
            for nome, p in prev.items():
                linhas.append({**base, "modelo": nome, "prev": anual(ipca_p, s["mes"], s["ctx"][-1], p[i], A)})
    df = pd.DataFrame(linhas)
    m = df[df.modelo.isin(["chronos2", "timesfm25"])].groupby(["t", "A"], as_index=False)["prev"].mean()
    base = df[df.modelo == "naive"].drop(columns=["modelo", "prev"])
    df = pd.concat([df, base.merge(m, on=["t", "A"]).assign(modelo="M")], ignore_index=True)
    df.to_parquet(SAIDA / "p1_ipca.parquet", index=False)

    versoes = {p: version(p) for p in ["chronos-forecasting", "timesfm", "torch", "transformers", "numpy", "pandas"]}
    versoes.update(checkpoints={k: f"{r}@{v}" for k, (r, v) in CKPT.items()},
                   seed=SEED, tempos_s=tempos, n_snapshots=len(snaps), descartes=log)
    (SAIDA / "p1_ipca_versoes.json").write_text(json.dumps(versoes, indent=2, default=str))
    print(df.groupby(["modelo", "hA"]).size().unstack(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["entradas", "modelos"], required=True)
    a = ap.parse_args()
    etapa_entradas() if a.etapa == "entradas" else etapa_modelos()
