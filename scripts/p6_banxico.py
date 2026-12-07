"""P6: segunda pesquisa, a do Banco do Mexico (pre-registro: pesquisa/PREREGISTRO.md, etapa P6).

Pesquisa: Encuesta sobre las Expectativas de los Especialistas en Economia del Sector Privado (microdados por
analista, baixados a mao do site do Banxico para dados/banxico/bruto/). F = mediana entre analistas (>= 5 respostas).

Variaveis (alvo = fim do ano A; h_A = A - ano da pesquisa, 0 ou 1; A <= 2025):
  inflacao  inflacao geral dez/dez de A                      realizado: INPC (SIE)
  cambio    peso por dolar no fechamento de A                realizado: FIX do ultimo dia util de A (SIE)
  juros     taxa de fondeo interbancario no fim do 4o tri de A   realizado: fondeo bancario do ultimo dia util de A (SIE)

Data da informacao (o arquivo so traz o mes m da pesquisa):
  t0 (principal)  ultimo dia util de m-1: nenhum analista respondeu antes
  t1 (robustez)   ultimo dia util de m:   todos ja tinham respondido
  inflacao: INPC mensal de jan/1996 a m-1 + mediana da pesquisa para a inflacao de m (igual em t0 e t1);
            dezembro do ano corrente e descartado (o benchmark nao tem passo a prever)
  cambio:   FIX de fim de mes, jan/1996 ate m-1 (t0) ou ate m (t1)
  juros:    fondeo de fim de mes, jan/2000 ate m-1 (t0) ou ate m (t1)

Etapas:
  --etapa ids       (local, token)  mostra o titulo das series SIE candidatas, para conferir os identificadores
  --etapa coletar   (local, token)  baixa as series realizadas -> dados/banxico/sie_series.parquet (+ log)
  --etapa variaveis (local)         lista as variaveis dos microdados que casam com as tres perguntas
  --etapa entradas  (local)         medianas da pesquisa + contextos em tempo real -> dados/banxico/p6_entradas.parquet
                                    e p6_entradas_macrocast.parquet (transformacoes estacionarias do P4a)
  --etapa modelos   (Colab)         naive, ar1, chronos2, timesfm25 -> dados/banxico/p6_caminhos.parquet
  --etapa painel    (local)         previsoes por alvo, M, M3, meta -> dados/resultados/p6_painel.parquet

O token do SIE fica em .env (BANXICO_TOKEN=...), fora do git, e nunca e impresso.
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BX = RAIZ / "dados" / "banxico"
BRUTO = BX / "bruto"
RES = RAIZ / "dados" / "resultados"
API = "https://www.banxico.org.mx/SieAPIRest/service/v1/series"
# identificadores SIE (conferidos com --etapa ids; o titulo devolvido pela API fica no log)
SERIES = {"inpc": "SP1", "fix": "SF43718", "fondeo": "SF43773"}
CANDIDATAS = ["SP1", "SP30578", "SF43718", "SF63528", "SF43773", "SF43936", "SF61745", "SF43783", "SF331451"]
INI_HIST = {"inflacao": pd.Period("1996-01", "M"), "cambio": pd.Period("1996-01", "M"),
            "juros": pd.Period("2000-01", "M")}
SNAP_INI, SNAP_FIM = pd.Period("2002-01", "M"), pd.Period("2025-12", "M")
ULTIMO_ALVO, MIN_RESP, H, SEED = 2025, 5, 24, 0
ULTIMA_SAFRA, IQR_MIN = 2023, 0.01
META = {2002: 4.5}  # 3% de 2003 em diante; conhecidas em tempo real (fonte primaria a citar: Programa Monetario 2001 e 2002)
# perguntas nos microdados, pelo nome absoluto longo (conferidos com --etapa variaveis); o grupo e o ano-alvo
VARS_MICRO = {"inflacao": r"^Inflaci.n general al cierre de (\d{4})$",
              "cambio": r"^Valor del tipo de cambio al cierre de (\d{4})$",
              "juros": r"^Nivel de la tasa de fondeo interbancaria al cierre del trimestre (\d{4})-IV$"}
NOWCAST = "infgenmest"  # "Inflacion general para el mes en curso (mes t)"


def token():
    for linha in (RAIZ / ".env").read_text(encoding="utf-8").splitlines():
        if linha.strip().startswith("BANXICO_TOKEN="):
            return linha.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("BANXICO_TOKEN ausente em .env")


def sie(caminho):
    import requests
    r = requests.get(f"{API}/{caminho}", headers={"Bmx-Token": token(), "Accept": "application/json"}, timeout=120)
    r.raise_for_status()
    return r.json()["bmx"]["series"]


def etapa_ids():
    for s in sie(",".join(CANDIDATAS)):
        print(s["idSerie"], "|", s.get("titulo"), "|", s.get("fechaInicio"), "a", s.get("fechaFin"), "|",
              s.get("periodicidad"), "|", s.get("unidad"))


def etapa_coletar():
    BX.mkdir(parents=True, exist_ok=True)
    partes, log = [], {"baixado_em": pd.Timestamp.now().isoformat(timespec="seconds"), "series": {}}
    meta = {s["idSerie"]: s for s in sie(",".join(SERIES.values()))}
    for nome, sid in SERIES.items():
        dados = sie(f"{sid}/datos/1990-01-01/2026-12-31")[0]["datos"]
        d = pd.DataFrame(dados)
        d = d[~d.dato.isin(["N/E", ""])]
        d = pd.DataFrame({"serie": nome, "data": pd.to_datetime(d.fecha, format="%d/%m/%Y"),
                          "valor": d.dato.str.replace(",", "").astype(float)})
        partes.append(d)
        log["series"][nome] = dict(id=sid, titulo=meta[sid].get("titulo"), periodicidade=meta[sid].get("periodicidad"),
                                   unidade=meta[sid].get("unidad"), n=len(d), inicio=str(d.data.min().date()),
                                   fim=str(d.data.max().date()))
        print(nome, log["series"][nome], flush=True)
    pd.concat(partes).to_parquet(BX / "sie_series.parquet", index=False)
    (BX / "sie_series_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------- realizados e contextos ----------
def series():
    s = pd.read_parquet(BX / "sie_series.parquet")
    return {n: g.set_index("data")["valor"].sort_index() for n, g in s.groupby("serie")}


def valor_em(px, d):
    return float(px[px.index <= d].iloc[-1])


def fim_mes(px, m):
    """valor do ultimo dia util do mes m (ultimo valor publicado ate o fim de m)."""
    return valor_em(px, m.to_timestamp(how="end"))


def inpc_mensal(inpc):
    idx = inpc.copy()
    idx.index = idx.index.to_period("M")
    return idx, (idx.pct_change() * 100).dropna()


def realizado(var, A, S, idx):
    if var == "inflacao":
        return float((idx[pd.Period(f"{A}-12", "M")] / idx[pd.Period(f"{A - 1}-12", "M")] - 1) * 100)
    return valor_em(S["fix" if var == "cambio" else "fondeo"], pd.Timestamp(A, 12, 31))


# ---------- microdados ----------
def ler_microdados():
    """le os CSVs de dentro do zip baixado do Banxico (latin-1; um arquivo ate 2019 e outro de 2020 em diante)."""
    import zipfile
    arqs = sorted(BRUTO.glob("*.zip"))
    assert len(arqs) == 1, f"esperado um zip de microdados em {BRUTO}, achei {[a.name for a in arqs]}"
    partes, nomes = [], []
    with zipfile.ZipFile(arqs[0]) as z:
        for n in sorted(z.namelist()):
            with z.open(n) as f:
                partes.append(pd.read_csv(f, encoding="latin-1", usecols=["FechaEncuesta", "NombreRelativoCorto",
                              "NombreAbsolutoLargo", "NombreRelativoLargo", "IdAnalista", "Dato"],
                              dtype={"NombreRelativoCorto": "category", "NombreRelativoLargo": "category",
                                     "NombreAbsolutoLargo": "category"}))
            nomes.append(f"{n} ({z.getinfo(n).file_size} bytes)")
    d = pd.concat(partes, ignore_index=True)
    for c in ["NombreRelativoCorto", "NombreRelativoLargo", "NombreAbsolutoLargo"]:
        d[c] = d[c].astype(str)
    return d, f"{arqs[0].name}: " + "; ".join(nomes)


def etapa_variaveis():
    d, nome = ler_microdados()
    print(nome, d.shape, list(d.columns))
    chave = d.NombreRelativoLargo.astype(str)
    alvo = chave.str.contains("inflaci.n general|tipo de cambio|fondeo|tasa objetivo", case=False)
    alvo &= ~chave.str.contains("probabilidad|subyacente", case=False)
    g = d[alvo].assign(fecha=pd.to_datetime(d.FechaEncuesta[alvo]))
    r = g.groupby(["NombreRelativoCorto", "NombreRelativoLargo"]).agg(ini=("fecha", "min"), fim=("fecha", "max"),
                                                                     meses=("fecha", "nunique"), n=("Dato", "size"))
    with pd.option_context("display.max_rows", 200, "display.width", 250, "display.max_colwidth", 90):
        print(r)


def medianas():
    """mediana entre analistas por mes de pesquisa e ano-alvo. O alvo vem do nome absoluto da variavel
    (VARS_MICRO); a previsao de inflacao do mes corrente vem do nome relativo curto NOWCAST.
    Devolve dict var -> DataFrame indexado por (mes, A) com F e n; 'inflacao_mes' e indexado por mes."""
    d, nome = ler_microdados()
    d["mes"] = pd.to_datetime(d.FechaEncuesta).dt.to_period("M")
    d["Dato"] = pd.to_numeric(d.Dato, errors="coerce")
    d = d.dropna(subset=["Dato"])
    out = {}
    for var, padrao in VARS_MICRO.items():
        A = d.NombreAbsolutoLargo.str.extract(padrao, expand=False)
        g = d[A.notna()].assign(A=A.dropna().astype(int))
        assert len(g), f"variavel ausente nos microdados: {var}"
        out[var] = g.groupby(["mes", "A"]).Dato.agg(F="median", n="size")
    out["inflacao_mes"] = d[d.NombreRelativoCorto == NOWCAST].groupby("mes").Dato.agg(F="median", n="size")
    return out, nome


def etapa_entradas():
    S = series()
    idx, taxa = inpc_mensal(S["inpc"])
    med, arq = medianas()
    linhas, log = [], [f"microdados: {arq}"]
    for m in pd.period_range(SNAP_INI, SNAP_FIM, freq="M"):
        Y = m.year
        for var in ["inflacao", "cambio", "juros"]:
            focus = {}
            for A in (Y, Y + 1):
                if A <= ULTIMO_ALVO and (m, A) in med[var].index and med[var].loc[(m, A), "n"] >= MIN_RESP:
                    focus[A] = float(med[var].loc[(m, A), "F"])
            if not focus:
                log.append(f"{m} {var}: sem mediana com {MIN_RESP}+ respostas"); continue
            if var == "inflacao":
                now = med["inflacao_mes"]
                if m not in now.index or now.loc[m, "n"] < MIN_RESP:
                    log.append(f"{m} inflacao: sem previsao do mes corrente"); continue
                hist = taxa[(taxa.index >= INI_HIST[var]) & (taxa.index <= m - 1)]
                assert hist.index.max() == m - 1, f"INPC de {m - 1} ausente"
                versoes = {"t0": (np.append(hist.values, float(now.loc[m, "F"])), m)}
            else:
                px = S["fix" if var == "cambio" else "fondeo"]
                versoes = {}
                for info, ult in [("t0", m - 1), ("t1", m)]:
                    ctx = np.array([fim_mes(px, k) for k in pd.period_range(INI_HIST[var], ult, freq="M")])
                    versoes[info] = (ctx, ult)
            for info, (ctx, ult) in versoes.items():
                linhas.append(dict(variavel=var, info=info, mes=str(m), ult_mes=str(ult), n_ctx=len(ctx),
                                   focus=json.dumps(focus), n_resp=json.dumps(
                                       {A: int(med[var].loc[(m, A), "n"]) for A in focus}),
                                   ctx=[float(v) for v in ctx]))
    e = pd.DataFrame(linhas)
    e.to_parquet(BX / "p6_entradas.parquet", index=False)
    # MACROCAST: transformacoes do P4a (inflacao em taxas; juros em diferencas; cambio em 100 x dif. do log)
    mc = []
    for r in e.itertuples():
        c = np.array(r.ctx)
        ini = INI_HIST[r.variavel]
        if r.variavel == "inflacao":
            x, start = c, ini
        elif r.variavel == "juros":
            x, start = np.diff(c), ini + 1
        else:
            x, start = 100 * np.diff(np.log(c)), ini + 1
        assert start + len(x) - 1 == pd.Period(r.ult_mes, "M"), "start inconsistente com o contexto"
        iqr = float(np.subtract(*np.quantile(x, [0.75, 0.25])))
        # safra: dados ate dez/(ano da pesquisa - 1); a data da informacao nunca passa do mes da pesquisa
        mc.append(dict(variavel=r.variavel, info=r.info, mes=r.mes, ult_mes=r.ult_mes, start=str(start),
                       safra=min(pd.Period(r.mes, "M").year - 1, ULTIMA_SAFRA), ancora=float(c[-1]), iqr=iqr,
                       flag_iqr=bool(r.variavel == "juros" and iqr < IQR_MIN), x=[float(v) for v in x]))
    mc = pd.DataFrame(mc)
    mc.to_parquet(BX / "p6_entradas_macrocast.parquet", index=False)
    (BX / "p6_entradas_log.json").write_text(json.dumps(dict(variaveis=VARS_MICRO, nowcast=NOWCAST, descartes=log), indent=2,
                                                        ensure_ascii=False), encoding="utf-8")
    print(e.groupby(["variavel", "info"]).agg(n=("mes", "size"), ini=("mes", "min"), fim=("mes", "max"),
                                              ctx_min=("n_ctx", "min")))
    print("flag_iqr (juros):", mc.groupby("info").flag_iqr.sum().to_dict(), "| descartes:", len(log) - 1)


# ---------- modelos (Colab) ----------
def etapa_modelos():
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p1_contrafactual_ipca as p1  # mesmas funcoes e checkpoints do Brasil
    import p2b_contrafactual_cambio as p2b
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    e = pd.read_parquet(BX / "p6_entradas.parquet")
    linhas, tempos = [], {}
    for var, g in e.groupby("variavel"):
        ctxs = [np.array(c, dtype=float) for c in g.ctx]
        fins = [pd.Period(u, "M") for u in g.ult_mes]
        if var == "inflacao":
            fs = [("naive", lambda: p1.prever_naive(ctxs)), ("ar1", lambda: p1.prever_ar1(ctxs, fins))]
        else:
            fs = [("naive", lambda: p2b.prever_naive(ctxs)), ("ar1", lambda: p2b.prever_ar1(ctxs))]
        fs += [("chronos2", lambda: p1.prever_chronos2(ctxs)), ("timesfm25", lambda: p1.prever_timesfm25(ctxs))]
        for nome, f in fs:
            t0 = time.time()
            p = np.asarray(f())
            tempos[f"{var}_{nome}"] = round(time.time() - t0, 1)
            print(var, nome, p.shape, tempos[f"{var}_{nome}"], "s", flush=True)
            assert p.shape == (len(g), H) and np.isfinite(p).all()
            for (info, mes), linha in zip(zip(g["info"], g["mes"]), p):
                linhas += [dict(variavel=var, info=info, mes=mes, modelo=nome, passo=k + 1, valor=float(v))
                           for k, v in enumerate(linha)]
    pd.DataFrame(linhas).to_parquet(BX / "p6_caminhos.parquet", index=False)
    versoes = {p: version(p) for p in ["chronos-forecasting", "timesfm", "torch", "transformers", "numpy", "pandas"]}
    versoes.update(checkpoints={k: f"{r}@{v}" for k, (r, v) in p1.CKPT.items()}, seed=SEED, tempos_s=tempos,
                   n_entradas=len(e))
    (BX / "p6_caminhos_versoes.json").write_text(json.dumps(versoes, indent=2, default=str))


# ---------- painel (local) ----------
def etapa_painel():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p1_contrafactual_ipca import anual
    S = series()
    idx, taxa = inpc_mensal(S["inpc"])
    e = pd.read_parquet(BX / "p6_entradas.parquet")
    cam = pd.read_parquet(BX / "p6_caminhos.parquet")
    mc_e = pd.read_parquet(BX / "p6_entradas_macrocast.parquet").set_index(["variavel", "info", "mes"])
    mc = pd.read_parquet(BX / "p6_caminhos_macrocast.parquet")
    k = ["variavel", "info", "mes"]
    caminhos = {key: g.sort_values("passo").valor.values for key, g in cam.groupby(k + ["modelo"])}
    mcq = {key: g.sort_values("passo").q50.values for key, g in mc.groupby(k)}
    linhas = []
    for r in e.itertuples():
        m, ult = pd.Period(r.mes, "M"), pd.Period(r.ult_mes, "M")
        chave = (r.variavel, r.info, r.mes)
        ctx = np.array(r.ctx)
        for A, F in json.loads(r.focus).items():
            A = int(A)
            passo = (pd.Period(f"{A}-12", "M") - ult).n
            if passo < 1:  # em t1, dezembro do ano corrente: o benchmark ja conhece o realizado
                continue
            assert passo <= H
            base = dict(variavel=r.variavel, info=r.info, mes=r.mes, t=str(ult), A=A, hA=A - m.year, passo=passo,
                        focus=float(F), y=realizado(r.variavel, A, S, idx), flag_iqr=bool(mc_e.loc[chave, "flag_iqr"]))
            prev = {}
            for mod in ["naive", "ar1", "chronos2", "timesfm25"]:
                p = caminhos[chave + (mod,)]
                prev[mod] = anual(taxa, m, ctx[-1], p, A) if r.variavel == "inflacao" else float(p[passo - 1])
            q = mcq[chave]
            if r.variavel == "inflacao":
                prev["macrocast"] = anual(taxa, m, ctx[-1], q, A)
            elif r.variavel == "juros":
                prev["macrocast"] = float(ctx[-1] + np.cumsum(q)[passo - 1])
            else:
                prev["macrocast"] = float(ctx[-1] * np.exp(np.cumsum(q)[passo - 1] / 100))
            prev["M"] = (prev["chronos2"] + prev["timesfm25"]) / 2
            prev["M3"] = (prev["chronos2"] + prev["timesfm25"] + prev["macrocast"]) / 3
            if r.variavel == "inflacao":
                prev["meta"] = META.get(A, 3.0)
            linhas += [dict(**base, modelo=mod, prev=float(v)) for mod, v in prev.items()]
    p = pd.DataFrame(linhas)
    p.to_parquet(RES / "p6_painel.parquet", index=False)
    print(p.groupby(["variavel", "info", "hA"]).agg(n=("mes", "nunique"), alvos=("A", "nunique"),
                                                    ini=("mes", "min"), fim=("mes", "max")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=["ids", "coletar", "variaveis", "entradas", "modelos", "painel"], required=True)
    etapa = ap.parse_args().etapa
    {"ids": etapa_ids, "coletar": etapa_coletar, "variaveis": etapa_variaveis, "entradas": etapa_entradas,
     "modelos": etapa_modelos, "painel": etapa_painel}[etapa]()
