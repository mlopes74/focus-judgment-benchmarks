"""Curva PTX (PTAX a termo, R$/US$) da B3 nas datas dos snapshots do P2b (cambio).

Pre-registro: pesquisa/PREREGISTRO.md, etapa P2b. Para cada mes m de jan/2002 a dez/2025, t = ultimo dia com
Focus anual do cambio no mes. Usa o mesmo arquivo TS{aammdd} e o mesmo cache do P2 (scripts/coletar_curva_b3.py);
mesmo layout de largura fixa, com o valor da curva em 7 casas decimais. Se o arquivo de t vier vazio, tenta ate
5 dias uteis anteriores.

Uso: .venv/Scripts/python scripts/coletar_ptx_b3.py
Saidas: dados/mercado/curva_ptx_b3.parquet (t, data_arquivo, dc, du, ptx), dados/mercado/curva_ptx_b3_log.json
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coletar_curva_b3 import CACHE, RAIZ, SAIDA, baixar  # noqa: E402


def datas_snapshot():
    fa = pd.read_parquet(RAIZ / "dados" / "focus" / "focus_anual.parquet")
    fa = fa[fa.indicador == "Cambio"].assign(data=lambda x: pd.to_datetime(x.data))
    fa = fa[(fa.data >= "2002-01-01") & (fa.data <= "2025-12-31")]
    return sorted(fa.groupby(fa.data.dt.to_period("M")).data.max())


def parse_ptx(txt):
    linhas = []
    for ln in txt.splitlines():
        if ln[21:26].strip() != "PTX":
            continue
        m = re.match(r"(\d+)", ln[52:])
        assert ln[51] == "+", f"PTX negativa: {ln!r}"
        linhas.append(dict(data_arquivo=pd.Timestamp(ln[11:19]), dc=int(ln[41:46]), du=int(ln[46:51]),
                           ptx=int(m.group(1)) / 1e7))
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
            c = parse_ptx(txt)
            if c.empty:
                continue
            di = c.data_arquivo.iloc[0]
            assert (c.data_arquivo == di).all() and d - pd.Timedelta(days=7) <= di <= d, f"data interna em {d.date()}"
            assert c.dc.is_monotonic_increasing and c.du.is_monotonic_increasing, f"vertices fora de ordem em {t.date()}"
            if k or di != t:  # dia sem pregao (ex.: 31/dez): a B3 repete a curva do pregao anterior
                log.append(f"{t.date()}: curva de {di.date()}")
            partes.append(c.assign(t=t))
            break
        else:
            log.append(f"{t.date()}: sem curva PTX")
        print(t.date(), len(partes[-1]) if partes else 0, flush=True)
    df = pd.concat(partes, ignore_index=True)[["t", "data_arquivo", "dc", "du", "ptx"]]
    df.to_parquet(SAIDA / "curva_ptx_b3.parquet", index=False)
    (SAIDA / "curva_ptx_b3_log.json").write_text(json.dumps(log, indent=2))
    print(f"{df.t.nunique()} datas, {len(df)} vertices; log: {log}")


if __name__ == "__main__":
    main()
