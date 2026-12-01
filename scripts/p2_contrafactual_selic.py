"""P2: Selic de fim de ano do Focus x curva DI (D) x contrafactual mecanico (pre-registro: PREREGISTRO.md, etapa P2).

Para cada mes m de jan/2002 a dez/2025:
  t        = ultimo dia com Focus anual da Selic no mes m
  contexto = meta Selic (SGS 432) no ultimo dia de cada mes, jan/2000 a m-1, + meta no dia t (valor de m)
  modelos  = chronos2, timesfm25 (zero-shot, medianas), naive (sem mudanca), ar1 (AR(1) nas variacoes, 120 meses)
             -> nivel de fim de mes; previsao para dez/A = passo h_meses
  D        = termo da curva PRE da B3 nos ultimos 10 du de A (+ spread meta_t - vertice mais curto)
para A em {Y, Y+1}, A <= 2025, h_meses > 0.

Duas etapas:
  --etapa entradas  (local)  monta snapshots e D -> dados/contrafactual/p2_entradas.csv (+ log)
  --etapa modelos   (Colab)  roda os modelos     -> dados/contrafactual/p2_selic.parquet, p2_selic_versoes.json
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
CURVA = RAIZ / "dados" / "mercado" / "curva_pre_b3.parquet"
INICIO_HIST = pd.Period("2000-01", "M")
SNAP_INI, SNAP_FIM = pd.Period("2002-01", "M"), pd.Period("2025-12", "M")
ULTIMO_ALVO = 2025
H = 24
SEED = 0
# revisoes fixas dos checkpoints no Hugging Face (as usadas nas rodadas de 2026-11-25)
CKPT = {"chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
        "timesfm25": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3")}
JANELA_D, JANELA_D_ROB = 10, 21


def meta_diaria():
    r = pd.read_parquet(FOCUS / "realizados.parquet")
    s = r[r.serie == "selic_meta"].assign(data=lambda x: pd.to_datetime(x.data)).set_index("data")["valor"]
    return s.sort_index()


def meta_em(meta, d):
    return float(meta[meta.index <= d].iloc[-1])


# ---------- curva DI ----------
def _L(c, du):
    """log do fator de desconto em du, flat-forward entre vertices (antes do 1o vertice: taxa do 1o)."""
    dus = c.du.values.astype(float)
    Ls = dus / 252 * np.log1p(c.taxa.values / 100)
    if du <= dus[0]:
        return du / dus[0] * Ls[0]
    return float(np.interp(du, dus, Ls)) if du <= dus[-1] else Ls[-1] + (du - dus[-1]) * (Ls[-1] - Ls[-2]) / (dus[-1] - dus[-2])


def du_de(c, dc):
    return float(np.interp(dc, c.dc.values, c.du.values))


def termo(c, a, b):
    return (np.exp((_L(c, b) - _L(c, a)) * 252 / (b - a)) - 1) * 100


def D_curva(c, data_arq, A, meta_t):
    c = c.sort_values("du")
    du_fim = du_de(c, (pd.Timestamp(A, 12, 31) - data_arq).days)
    spread = meta_t - c.taxa.iloc[0]
    bruto = termo(c, du_fim - JANELA_D, du_fim)
    rob = termo(c, du_fim, du_fim + JANELA_D_ROB)
    return dict(D=bruto + spread, D_bruto=bruto, D_rob=rob + spread, spread_t=spread, du_fim=du_fim,
                du_max=float(c.du.max()))


# ---------- entradas ----------
def contexto(meta, m, t):
    fins = [meta_em(meta, k.to_timestamp(how="end")) for k in pd.period_range(INICIO_HIST, m - 1, freq="M")]
    return np.array(fins + [meta_em(meta, t)])


def etapa_entradas():
    SAIDA.mkdir(parents=True, exist_ok=True)
    meta = meta_diaria()
    fa = pd.read_parquet(FOCUS / "focus_anual.parquet")
    fa = fa[fa.indicador == "Selic"].assign(data=lambda x: pd.to_datetime(x.data))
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
        ctx = contexto(meta, m, t)
        foc = fa[fa.data == t].set_index("ano_ref")["mediana"]
        dd = {}
        for A in (m.year, m.year + 1):
            hm = 12 * (A - m.year) + 12 - m.month
            if A > ULTIMO_ALVO or A not in foc.index or hm == 0:
                continue
            dd[A] = D_curva(c, c.data_arquivo.iloc[0], A, ctx[-1])
        linhas.append(dict(mes=str(m), t=t, data_curva=c.data_arquivo.iloc[0], meta_t=ctx[-1], n_ctx=len(ctx),
                           soma_ctx=round(float(ctx.sum()), 6),
                           focus=json.dumps({int(k): float(v) for k, v in foc.items()}),
                           curva=json.dumps({int(k): {c_: round(x, 6) for c_, x in v.items()} for k, v in dd.items()})))
    pd.DataFrame(linhas).to_csv(SAIDA / "p2_entradas.csv", index=False)
    # contexto reconstruido no Colab a partir desta serie (fins de mes + dias t)
    # so os pontos de mudanca da meta: meta_em (ultimo valor <= d) da o mesmo resultado
    mud = meta[meta.ne(meta.shift())]
    assert all(meta_em(mud, d) == v for d, v in meta.iloc[::7].items())
    mud.rename("meta").reset_index().to_parquet(SAIDA / "selic_meta_sgs432.parquet", index=False)
    (SAIDA / "p2_entradas_log.json").write_text(json.dumps(log, indent=2))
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
        dx = np.diff(c[-122:])  # 121 variacoes -> 120 pares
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
    meta = pd.read_parquet(SAIDA / "selic_meta_sgs432.parquet").set_index("data")["meta"].sort_index()
    e = pd.read_csv(SAIDA / "p2_entradas.csv")
    snaps = []
    for r in e.itertuples():
        m, t = pd.Period(r.mes, "M"), pd.Timestamp(r.t)
        ctx = contexto(meta, m, t)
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
                        y=meta_em(meta, pd.Timestamp(A, 12, 31)), meta_t=s["ctx"][-1], **cd)
            for nome, p in prev.items():
                linhas.append({**base, "modelo": nome, "prev": float(p[i][hm - 1])})
    df = pd.DataFrame(linhas)
    mm = df[df.modelo.isin(["chronos2", "timesfm25"])].groupby(["t", "A"], as_index=False)["prev"].mean()
    base = df[df.modelo == "naive"].drop(columns=["modelo", "prev"])
    df = pd.concat([df, base.merge(mm, on=["t", "A"]).assign(modelo="M"),
                    base.assign(modelo="D", prev=base.D)], ignore_index=True)
    df.to_parquet(SAIDA / "p2_selic.parquet", index=False)
    versoes = {p: version(p) for p in ["chronos-forecasting", "timesfm", "torch", "transformers", "numpy", "pandas"]}
    versoes.update(checkpoints={k: f"{r}@{v}" for k, (r, v) in CKPT.items()},
                   seed=SEED, tempos_s=tempos, n_snapshots=len(snaps))
    (SAIDA / "p2_selic_versoes.json").write_text(json.dumps(versoes, indent=2, default=str))
    print(df.groupby(["modelo", "hA"]).size().unstack(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["entradas", "modelos"], required=True)
    a = ap.parse_args()
    etapa_entradas() if a.etapa == "entradas" else etapa_modelos()
