"""Focus mensal (IPCA) e Top-5 (anual e mensal) desde 2000, via API Olinda do BCB.

- ExpectativaMercadoMensais: IPCA, mediana por mes de referencia, todos os
  respondentes (baseCalculo 0).
- ExpectativasMercadoTop5Anuais: IPCA, Selic e Cambio; tipoCalculo C/M/L
  (ranking de curto, medio e longo prazo das 5 instituicoes que mais acertam).
- ExpectativasMercadoTop5Mensais: IPCA, tipoCalculo C/M/L.

Uso: .venv/Scripts/python scripts/coletar_focus_mensal_top5.py
Saidas em dados/focus/: focus_mensal_ipca.parquet, top5_anual.parquet, top5_mensal_ipca.parquet
"""
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1] / "dados" / "focus"
BASE = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
CAB = {"User-Agent": "pesquisa-academica", "Accept": "application/json"}
LOTE = 10000


def consultar(recurso, filtro, campos):
    linhas, pular = [], 0
    while True:
        q = (f"?$top={LOTE}&$skip={pular}&$format=json&$orderby=Data asc"
             f"&$select={campos}&$filter={filtro}")
        url = BASE + recurso + quote(q, safe="?$=&'(),:")
        for tentativa in range(4):
            try:
                r = requests.get(url, headers=CAB, timeout=180)
                r.raise_for_status()
                pagina = r.json()["value"]
                break
            except Exception as e:  # noqa: BLE001
                print(f"  falha {tentativa + 1}: {e}")
                time.sleep(5 * (tentativa + 1))
        else:
            raise RuntimeError(f"{recurso}: sem resposta")
        linhas.extend(pagina)
        if len(pagina) < LOTE:
            return pd.DataFrame(linhas)
        pular += LOTE


def resumo(nome, df):
    print(f"{nome}: {len(df)} linhas, {df['Data'].min()} a {df['Data'].max()}", flush=True)


def main():
    RAIZ.mkdir(parents=True, exist_ok=True)

    m = consultar("ExpectativaMercadoMensais",
                  "Indicador eq 'IPCA' and baseCalculo eq 0",
                  "Indicador,Data,DataReferencia,Mediana,Media,DesvioPadrao,numeroRespondentes")
    resumo("Focus mensal IPCA", m)
    m.to_parquet(RAIZ / "focus_mensal_ipca.parquet", index=False)

    partes = []
    for ind in ["IPCA", "Selic", "Câmbio"]:
        t = consultar("ExpectativasMercadoTop5Anuais", f"Indicador eq '{ind}'",
                      "Indicador,Data,DataReferencia,tipoCalculo,Mediana,Media")
        resumo(f"Top-5 anual {ind}", t)
        partes.append(t)
    pd.concat(partes).to_parquet(RAIZ / "top5_anual.parquet", index=False)

    t = consultar("ExpectativasMercadoTop5Mensais", "Indicador eq 'IPCA'",
                  "Indicador,Data,DataReferencia,tipoCalculo,Mediana,Media")
    resumo("Top-5 mensal IPCA", t)
    t.to_parquet(RAIZ / "top5_mensal_ipca.parquet", index=False)


if __name__ == "__main__":
    main()
