"""P2b: cambio (R$/US$) de fim de ano do Focus x dolar a termo PTX (D) x contrafactual mecanico
(pre-registro: PREREGISTRO.md, etapa P2b).

Para cada mes m de jan/2002 a dez/2025:
  t        = ultimo dia com Focus anual do cambio no mes m
  contexto = PTAX venda (SGS 1) no ultimo dia util de cada mes, jan/2000 a m-1, + PTAX do dia t (valor de m)
  modelos  = chronos2, timesfm25 (zero-shot, medianas), naive (passeio aleatorio), ar1 (AR(1) nas variacoes,
             ate 120 pares) -> nivel de fim de mes; previsao para dez/A = passo h_meses
  D        = PTX da B3 em du(31/dez/A), ancorada: PTAX_t x PTX(du_fim) / PTX(v1)
para A em {Y, Y+1}, A <= 2025, h_meses > 0.

Duas etapas:
  --etapa entradas  (local)  monta snapshots e D -> dados/contrafactual/p2b_entradas.csv (+ log)
  --etapa modelos   (Colab)  roda os modelos     -> dados/contrafactual/p2b_cambio.parquet, p2b_cambio_versoes.json
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
FOCUS = RAIZ / "dados" / "focus"
SAIDA = RAIZ / "dados" / "contrafactual"
CURVA = RAIZ / "dados" / "mercado" / "curva_ptx_b3.parquet"
INICIO_HIST = pd.Period("2000-01", "M")
SNAP_INI, SNAP_FIM = pd.Period("2002-01", "M"), pd.Period("2025-12", "M")
ULTIMO_ALVO = 2025
H = 24
SEED = 0
# revisoes fixas dos checkpoints no Hugging Face (as usadas nas rodadas de 2026-11-25)
CKPT = {"chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
        "timesfm25": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3")}


def ptax_diaria():
    r = pd.read_parquet(FOCUS / "realizados.parquet")
    s = r[r.serie == "ptax_venda"].assign(data=lambda x: pd.to_datetime(x.data)).set_index("data")["valor"]
    return s.sort_index()


def valor_em(px, d):
    return float(px[px.index <= d].iloc[-1])


# ---------- dolar a termo ----------
def du_de(c, dc):
    return float(np.interp(dc, c.dc.values, c.du.values))


def log_ptx(c, du):
    """log da PTX a termo em du: linear entre vertices; alem do ultimo, extrapola com a ultima inclinacao."""
    dus, L = c.du.values.astype(float), np.log(c.ptx.values)
    if du <= dus[-1]:
        return float(np.interp(du, dus, L))
    return L[-1] + (du - dus[-1]) * (L[-1] - L[-2]) / (dus[-1] - dus[-2])


def D_curva(c, data_arq, A, ptax_t):
    c = c.sort_values("du")
    du_fim = du_de(c, (pd.Timestamp(A, 12, 31) - data_arq).days)
    bruto = float(np.exp(log_ptx(c, du_fim)))
    v1 = float(c.ptx.iloc[0])
    return dict(D=ptax_t * bruto / v1, D_bruto=bruto, ptx_v1=v1, du_fim=du_fim, du_max=float(c.du.max()))


# ---------- entradas ----------
def contexto(px, m, t):
    fins = [valor_em(px, k.to_timestamp(how="end")) for k in pd.period_range(INICIO_HIST, m - 1, freq="M")]
    return np.array(fins + [valor_em(px, t)])


def etapa_entradas():
    SAIDA.mkdir(parents=True, exist_ok=True)
    px = ptax_diaria()
    fa = pd.read_parquet(FOCUS / "focus_anual.parquet")
    fa = fa[fa.indicador == "Cambio"].assign(data=lambda x: pd.to_datetime(x.data))
    curva = pd.read_parquet(CURVA)
    linhas, log = [], []
    for m in pd.period_range(SNAP_INI, SNAP_FIM, freq="M"):
        dias = fa.data[fa.data.dt.to_period("M") == m]
        if dias.empty:
            log.append(f"{m}: sem Focus"); continue
        t = dias.max()
        c = curva[curva.t == t]
        if c.empty:
            log.append(f"{m}: sem curva em {t.date()}"); continue
        ctx = contexto(px, m, t)
        foc = fa[fa.data == t].set_index("ano_ref")["mediana"]
        dd = {}
        for A in (m.year, m.year + 1):
            hm = 12 * (A - m.year) + 12 - m.month
            if A > ULTIMO_ALVO or A not in foc.index or hm == 0:
                continue
            dd[A] = D_curva(c, c.data_arquivo.iloc[0], A, ctx[-1])
        linhas.append(dict(mes=str(m), t=t, data_curva=c.data_arquivo.iloc[0], ptax_t=ctx[-1], n_ctx=len(ctx),
                           soma_ctx=round(float(ctx.sum()), 6),
                           focus=json.dumps({int(k): float(v) for k, v in foc.items()}),
                           curva=json.dumps({int(k): {c_: round(x, 6) for c_, x in v.items()} for k, v in dd.items()})))
    pd.DataFrame(linhas).to_csv(SAIDA / "p2b_entradas.csv", index=False)
    # contexto e realizado reconstruidos no Colab a partir desta serie: so as observacoes que alguma consulta
    # usa (fins de mes desde jan/2000, dias t e 31/dez dos alvos); valor_em (ultimo valor <= d) da o mesmo resultado
    consultas = ([k.to_timestamp(how="end") for k in pd.period_range(INICIO_HIST, SNAP_FIM, freq="M")]
                 + list(pd.to_datetime(pd.DataFrame(linhas).t)) + [pd.Timestamp(A, 12, 31) for A in range(2002, 2026)])
    sub = px[sorted({px.index[px.index <= d].max() for d in consultas})]
    assert all(valor_em(sub, d) == valor_em(px, d) for d in consultas)
    sub.rename("ptax").reset_index().to_parquet(SAIDA / "ptax_sgs1.parquet", index=False)
    (SAIDA / "p2b_entradas_log.json").write_text(json.dumps(log, indent=2))
    print(f"{len(linhas)} snapshots; descartes: {log}")


# ---------- modelos ----------
def prever_chronos2(ctxs):
    import torch
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(CKPT["chronos2"][0], revision=CKPT["chronos2"][1], device_map="cuda" if torch.cuda.is_available() else "cpu")
    q, _ = pipe.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in ctxs],
                                  prediction_length=H, quantile_levels=[0.5])
    return np.stack([x[0, :, 0].numpy() for x in q])


def prever_timesfm25(ctxs):
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(CKPT["timesfm25"][0], revision=CKPT["timesfm25"][1])
    model.compile(timesfm.ForecastConfig(
        max_context=1024, max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,
        force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    _, quant = model.forecast(horizon=H, inputs=[c.astype(np.float64) for c in ctxs])
    return quant[:, :H, 5]


def prever_naive(ctxs):
    return np.stack([np.full(H, c[-1]) for c in ctxs])


def prever_ar1(ctxs):
    out = []
    for c in ctxs:
        dx = np.diff(c[-122:])  # ate 121 variacoes -> ate 120 pares (menos antes de jan/2010; pre-registrado)
        X = np.column_stack([np.ones(len(dx) - 1), dx[:-1]])
        b = np.linalg.lstsq(X, dx[1:], rcond=None)[0]
        nivel, ult, prev = c[-1], dx[-1], []
        for _ in range(H):
            ult = b[0] + b[1] * ult
            nivel = nivel + ult
            prev.append(nivel)
        out.append(prev)
    return np.array(out)


def etapa_modelos():
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    px = pd.read_parquet(SAIDA / "ptax_sgs1.parquet").set_index("data")["ptax"].sort_index()
    e = pd.read_csv(SAIDA / "p2b_entradas.csv")
    snaps = []
    for r in e.itertuples():
        m, t = pd.Period(r.mes, "M"), pd.Timestamp(r.t)
        ctx = contexto(px, m, t)
        assert len(ctx) == r.n_ctx and abs(ctx.sum() - r.soma_ctx) < 1e-6, f"contexto divergente em {m}"
        snaps.append(dict(mes=m, t=t, ctx=ctx, focus={int(k): v for k, v in json.loads(r.focus).items()},
                          curva={int(k): v for k, v in json.loads(r.curva).items()}))
    print(f"{len(snaps)} snapshots", flush=True)
    ctxs = [s["ctx"] for s in snaps]
    prev, tempos = {}, {}
    for nome, f in [("naive", lambda: prever_naive(ctxs)), ("ar1", lambda: prever_ar1(ctxs)),
                    ("chronos2", lambda: prever_chronos2(ctxs)), ("timesfm25", lambda: prever_timesfm25(ctxs))]:
        t0 = time.time()
        prev[nome] = f()
        tempos[nome] = round(time.time() - t0, 1)
        print(f"{nome}: {tempos[nome]}s", flush=True)

    linhas = []
    for i, s in enumerate(snaps):
        Y = s["mes"].year
        for A, cd in s["curva"].items():
            hm = 12 * (A - Y) + 12 - s["mes"].month
            base = dict(t=s["t"], mes=str(s["mes"]), A=A, hA=A - Y, h_meses=hm, focus=s["focus"][A],
                        y=valor_em(px, pd.Timestamp(A, 12, 31)), ptax_t=s["ctx"][-1], **cd)
            for nome, p in prev.items():
                linhas.append({**base, "modelo": nome, "prev": float(p[i][hm - 1])})
    df = pd.DataFrame(linhas)
    mm = df[df.modelo.isin(["chronos2", "timesfm25"])].groupby(["t", "A"], as_index=False)["prev"].mean()
    base = df[df.modelo == "naive"].drop(columns=["modelo", "prev"])
    df = pd.concat([df, base.merge(mm, on=["t", "A"]).assign(modelo="M"),
                    base.assign(modelo="D", prev=base.D)], ignore_index=True)
    df.to_parquet(SAIDA / "p2b_cambio.parquet", index=False)
    versoes = {p: version(p) for p in ["chronos-forecasting", "timesfm", "torch", "transformers", "numpy", "pandas"]}
    versoes.update(checkpoints={k: f"{r}@{v}" for k, (r, v) in CKPT.items()},
                   seed=SEED, tempos_s=tempos, n_snapshots=len(snaps))
    (SAIDA / "p2b_cambio_versoes.json").write_text(json.dumps(versoes, indent=2, default=str))
    print(df.groupby(["modelo", "hA"]).size().unstack(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["entradas", "modelos"], required=True)
    a = ap.parse_args()
    etapa_entradas() if a.etapa == "entradas" else etapa_modelos()
