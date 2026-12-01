"""Curva DI x pre (B3, arquivo de taxas referenciais TS{aammdd}) nas datas dos snapshots do P2.

Pre-registro: pesquisa/PREREGISTRO.md, etapa P2. Para cada mes m de jan/2002 a dez/2025, t = ultimo dia com
Focus anual da Selic no mes. Baixa https://www.b3.com.br/pesquisapregao/download?filelist=TS{aammdd}.ex_
(zip contendo outro zip com TaxaSwap.txt; nao ha executavel, os dois niveis sao zip comuns) e guarda so a
curva PRE (DI x pre). Se o arquivo de t vier vazio, tenta ate 5 dias anteriores.

Layout (largura fixa) da linha: 12-19 data (aaaammdd), 22-26 codigo da curva, 42-46 dias corridos,
47-51 dias uteis, 52 sinal, 53.. taxa com 7 casas decimais (12 ou 14 digitos conforme a epoca).

Uso: .venv/Scripts/python scripts/coletar_curva_b3.py
Saidas: dados/mercado/curva_pre_b3.parquet (t, data_arquivo, dc, du, taxa), dados/mercado/curva_pre_b3_log.json
"""
import io
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "dados" / "mercado"
CACHE = SAIDA / "b3_ts_cache"
URL = "https://www.b3.com.br/pesquisapregao/download?filelist=TS{:%y%m%d}.ex_"


def datas_snapshot():
    fa = pd.read_parquet(RAIZ / "dados" / "focus" / "focus_anual.parquet")
    fa = fa[fa.indicador == "Selic"].assign(data=lambda x: pd.to_datetime(x.data))
    fa = fa[(fa.data >= "2002-01-01") & (fa.data <= "2025-12-31")]
    return sorted(fa.groupby(fa.data.dt.to_period("M")).data.max())


def baixar(d):
    arq = CACHE / f"TS{d:%y%m%d}.zip"
    if not arq.exists():
        for tent in range(4):
            try:
                r = requests.get(URL.format(d), timeout=120, headers={"User-Agent": "pesquisa-academica"})
                r.raise_for_status()
                arq.write_bytes(r.content)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  {d.date()} falha {tent + 1}: {e}", flush=True)
                time.sleep(5 * (tent + 1))
        else:
            return None
        time.sleep(0.5)
    z = zipfile.ZipFile(arq)
    if not z.namelist():
        return None
    interno = zipfile.ZipFile(io.BytesIO(z.read(z.namelist()[0])))
    return interno.read(interno.namelist()[0]).decode("latin-1")


def parse_pre(txt):
    linhas = []
    for ln in txt.splitlines():
        if ln[21:26].strip() != "PRE":
            continue
        m = re.match(r"(\d+)", ln[52:])
        sinal = -1 if ln[51] == "-" else 1
        linhas.append(dict(data_arquivo=pd.Timestamp(ln[11:19]), dc=int(ln[41:46]), du=int(ln[46:51]),
                           taxa=sinal * int(m.group(1)) / 1e7))
    return pd.DataFrame(linhas)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    partes, log = [], []
    for t in datas_snapshot():
        for k in range(6):
            d = t - pd.offsets.BDay(k)
            txt = baixar(d)
            if txt is None:
                continue
            c = parse_pre(txt)
            if c.empty:
                continue
            di = c.data_arquivo.iloc[0]
            assert (c.data_arquivo == di).all() and d - pd.Timedelta(days=7) <= di <= d, f"data interna em {d.date()}"
            if k or di != t:  # dia sem pregao (ex.: 31/dez): a B3 repete a curva do pregao anterior
                log.append(f"{t.date()}: curva de {di.date()}")
            partes.append(c.assign(t=t))
            break
        else:
            log.append(f"{t.date()}: sem curva PRE")
        print(t.date(), len(partes[-1]) if partes else 0, flush=True)
    df = pd.concat(partes, ignore_index=True)[["t", "data_arquivo", "dc", "du", "taxa"]]
    df.to_parquet(SAIDA / "curva_pre_b3.parquet", index=False)
    (SAIDA / "curva_pre_b3_log.json").write_text(json.dumps(log, indent=2))
    print(f"{df.t.nunique()} datas, {len(df)} vertices; log: {log}")


if __name__ == "__main__":
    main()
