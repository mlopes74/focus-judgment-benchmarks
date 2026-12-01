"""Focus anual (IPCA, Selic, Cambio) e series realizadas desde 2000.

Reaproveita as funcoes do coletor do terra_brasilis (mesma consulta, mesmos filtros:
mediana, todos os respondentes, baseCalculo 0). Nao altera o banco do terra_brasilis.

Uso: .venv/Scripts/python scripts/coletar_focus.py
Saidas em dados/focus/: focus_anual.parquet e realizados.parquet.
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"C:\dev\terra_brasilis\terra_brasilis_coletor")
from coletor.bcb import focus_anual, sgs  # noqa: E402

DESDE = "2000-01-01"
INDICADORES = {"IPCA": ["IPCA"], "Selic": ["Selic", "Meta para taxa over-selic"],
               "Cambio": ["Câmbio", "Taxa de câmbio"]}
SGS = {"ipca_mensal": 433, "ipca_12m": 13522, "selic_meta": 432, "ptax_venda": 1}


def main():
    destino = RAIZ / "dados" / "focus"
    destino.mkdir(parents=True, exist_ok=True)

    partes = []
    for nome, grafias in INDICADORES.items():
        df, usado = focus_anual(grafias, DESDE, timeout=120)
        df.insert(0, "indicador", nome)
        print(f"Focus {nome} ({usado}): {len(df)} linhas, {df['data'].min()} a {df['data'].max()}", flush=True)
        partes.append(df)
    pd.concat(partes).to_parquet(destino / "focus_anual.parquet", index=False)

    partes = []
    for nome, codigo in SGS.items():
        df = sgs(codigo, DESDE, timeout=120)
        df.insert(0, "serie", nome)
        print(f"SGS {nome} ({codigo}): {len(df)} linhas, {df['data'].min()} a {df['data'].max()}", flush=True)
        partes.append(df)
    pd.concat(partes).to_parquet(destino / "realizados.parquet", index=False)


if __name__ == "__main__":
    main()
