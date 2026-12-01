"""Gera colab/letter_p4a_macrocast.ipynb: notebook autocontido da etapa P4a (MACROCAST; so o modelo).

Embute em base64 o script p4a_macrocast.py e as entradas montadas localmente (p4a_entradas.parquet).
Ambiente proprio (dependencias do MACROCAST conflitam com as do Chronos/TimesFM): use um runtime novo.
O script roda em subprocesso (!python), entao o pip install vale sem reiniciar o kernel.

Uso: .venv/Scripts/python scripts/gerar_notebook_p4a.py
"""
import base64
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARQS = ["scripts/p4a_macrocast.py", "dados/contrafactual/p4a_entradas.parquet"]
PIP = ("!pip install -q flash-linear-attention==0.5.0 fla-core==0.5.0 transformers==5.8.1 einops==0.7.0 "
       "gluonts==0.15.1 'numpy<2' PyYAML huggingface_hub")


def celula(src, tipo="code"):
    c = {"cell_type": tipo, "metadata": {}, "source": src}
    if tipo == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main():
    payload = {a: base64.b64encode((RAIZ / a).read_bytes()).decode() for a in ARQS}
    cel = [
        celula("# letter P4a: MACROCAST (contrafactual sem contaminacao)\n"
               "Gerado por `scripts/gerar_notebook_p4a.py`. Runtime novo com GPU; rode as celulas em ordem.", "markdown"),
        celula(PIP + "\n!nvidia-smi --query-gpu=name --format=csv"),
        celula("import base64, json, pathlib\n"
               f"PAYLOAD = json.loads({json.dumps(json.dumps(payload))})\n"
               "for nome, b in PAYLOAD.items():\n"
               "    p = pathlib.Path('/content/letter') / nome\n"
               "    p.parent.mkdir(parents=True, exist_ok=True)\n"
               "    p.write_bytes(base64.b64decode(b))\n"
               "print(sorted(PAYLOAD))"),
        celula("%cd /content/letter\n!python scripts/p4a_macrocast.py --teste"),
        celula("!python scripts/p4a_macrocast.py"),
        celula("import shutil\n"
               "shutil.make_archive('/content/letter_p4a_resultados', 'zip', '/content/letter', 'dados/contrafactual')\n"
               "from google.colab import files; files.download('/content/letter_p4a_resultados.zip')"),
    ]
    nb = {"cells": cel, "metadata": {"accelerator": "GPU", "colab": {"name": "letter_p4a_macrocast.ipynb", "gpuType": "T4"},
                                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = RAIZ / "colab" / "letter_p4a_macrocast.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
