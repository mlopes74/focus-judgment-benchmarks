"""Gera colab/letter_p2b_cambio.ipynb: notebook autocontido da etapa P2b (cambio; so os modelos).

Embute em base64 o script p2b_contrafactual_cambio.py e as entradas ja montadas localmente em tempo real
(ptax_sgs1.parquet, p2b_entradas.csv com a curva D, p2b_entradas_log.json). A econometria roda local.
No fim o notebook imprime os resultados como tar.gz em base64 entre marcadores, para trazer de volta.

Uso: .venv/Scripts/python scripts/gerar_notebook_p2b.py
"""
import base64
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQS = ["scripts/p2b_contrafactual_cambio.py",
        "dados/contrafactual/ptax_sgs1.parquet", "dados/contrafactual/p2b_entradas.csv",
        "dados/contrafactual/p2b_entradas_log.json"]


def celula(src, tipo="code"):
    c = {"cell_type": tipo, "metadata": {}, "source": src}
    if tipo == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main():
    payload = {a: base64.b64encode((RAIZ / a).read_bytes()).decode() for a in ARQS}
    cel = [
        celula("# letter P2b: cambio de fim de ano: Focus x dolar a termo x contrafactual mecanico\n"
               "Gerado por `scripts/gerar_notebook_p2b.py`. Rode as celulas em ordem (GPU).", "markdown"),
        celula("!pip install -q chronos-forecasting==2.3.2 timesfm==3.0.2 statsmodels\n"
               "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"),
        celula("import base64, json, pathlib\n"
               f"PAYLOAD = json.loads({json.dumps(json.dumps(payload))})\n"
               "for nome, b in PAYLOAD.items():\n"
               "    p = pathlib.Path('/content/letter') / nome\n"
               "    p.parent.mkdir(parents=True, exist_ok=True)\n"
               "    p.write_bytes(base64.b64decode(b))\n"
               "print(sorted(PAYLOAD))"),
        celula("%cd /content/letter\n!python scripts/p2b_contrafactual_cambio.py --etapa modelos 2>&1 | grep -v 'it/s'"),
        celula("import tarfile, io, base64\n"
               "buf = io.BytesIO()\n"
               "with tarfile.open(fileobj=buf, mode='w:gz') as tar:\n"
               "    for a in ['dados/contrafactual/p2b_cambio.parquet', 'dados/contrafactual/p2b_cambio_versoes.json']:\n"
               "        tar.add(a)\n"
               "s = base64.b64encode(buf.getvalue()).decode()\n"
               "print(len(s)); print('<<<INICIO_RESULTADOS>>>' + s + '<<<FIM_RESULTADOS>>>')"),
        celula("import shutil\n"
               "shutil.make_archive('/content/letter_p2b_resultados', 'zip', '/content/letter', 'dados/contrafactual')\n"
               "from google.colab import files; files.download('/content/letter_p2b_resultados.zip')"),
    ]
    nb = {"cells": cel, "metadata": {"accelerator": "GPU", "colab": {"name": "letter_p2b_cambio.ipynb", "gpuType": "T4"},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = RAIZ / "colab" / "letter_p2b_cambio.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
