"""Gera colab/letter_p1_ipca.ipynb: notebook autocontido do piloto P1 (modelos + beta).

Embute em base64 os scripts p1_contrafactual_ipca.py e p1_beta_ipca.py e as entradas ja montadas
localmente em tempo real (ipca_mensal_sgs433.parquet, p1_entradas.parquet, p1_entradas_log.json).
No fim o notebook imprime os resultados como tar.gz em base64 entre marcadores, para trazer de volta.

Uso: .venv/Scripts/python scripts/gerar_notebook_p1.py
"""
import base64
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQS = ["scripts/p1_contrafactual_ipca.py", "scripts/p1_beta_ipca.py",
        "dados/contrafactual/ipca_mensal_sgs433.parquet", "dados/contrafactual/p1_entradas.parquet",
        "dados/contrafactual/p1_entradas_log.json"]


def celula(src, tipo="code"):
    c = {"cell_type": tipo, "metadata": {}, "source": src}
    if tipo == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main():
    payload = {a: base64.b64encode((RAIZ / a).read_bytes()).decode() for a in ARQS}
    cel = [
        celula("# letter P1: contrafactual mecanico do IPCA anual do Focus\n"
               "Gerado por `scripts/gerar_notebook_p1.py`. Rode as celulas em ordem (GPU).", "markdown"),
        celula("!pip install -q chronos-forecasting==2.3.2 timesfm==3.0.2 statsmodels\n"
               "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"),
        celula("import base64, json, pathlib\n"
               f"PAYLOAD = json.loads({json.dumps(json.dumps(payload))})\n"
               "for nome, b in PAYLOAD.items():\n"
               "    p = pathlib.Path('/content/letter') / nome\n"
               "    p.parent.mkdir(parents=True, exist_ok=True)\n"
               "    p.write_bytes(base64.b64decode(b))\n"
               "print(sorted(PAYLOAD))"),
        celula("%cd /content/letter\n!python scripts/p1_contrafactual_ipca.py --etapa modelos 2>&1 | grep -v 'it/s'"),
        celula("!python scripts/p1_beta_ipca.py"),
        celula("import tarfile, io, base64\n"
               "buf = io.BytesIO()\n"
               "with tarfile.open(fileobj=buf, mode='w:gz') as tar:\n"
               "    for a in ['dados/contrafactual/p1_ipca.parquet', 'dados/contrafactual/p1_ipca_versoes.json', 'dados/resultados']:\n"
               "        tar.add(a)\n"
               "s = base64.b64encode(buf.getvalue()).decode()\n"
               "print(len(s)); print('<<<INICIO_RESULTADOS>>>' + s + '<<<FIM_RESULTADOS>>>')"),
    ]
    nb = {"cells": cel, "metadata": {"accelerator": "GPU", "colab": {"name": "letter_p1_ipca.ipynb", "gpuType": "T4"},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = RAIZ / "colab" / "letter_p1_ipca.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
