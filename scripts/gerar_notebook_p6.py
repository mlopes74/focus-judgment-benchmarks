"""Gera os dois notebooks do Colab da etapa P6 (Mexico), autocontidos:
  colab/letter_p6_banxico.ipynb    naive, ar1, chronos2, timesfm25 (scripts/p6_banxico.py --etapa modelos)
  colab/letter_p6_macrocast.ipynb  MACROCAST (scripts/p6_macrocast.py); dependencias conflitam, por isso a parte

Cada um embute em base64 os scripts e as entradas montadas localmente em tempo real e, no fim, baixa um zip.

Uso: .venv/Scripts/python scripts/gerar_notebook_p6.py
"""
import base64
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
NB = {
    "letter_p6_banxico": dict(
        titulo="# letter P6: Banxico: naive, AR(1), Chronos-2 e TimesFM 2.5\nRode as celulas em ordem (GPU).",
        arqs=["scripts/p6_banxico.py", "scripts/p1_contrafactual_ipca.py", "scripts/p2b_contrafactual_cambio.py",
              "dados/banxico/p6_entradas.parquet"],
        pip="!pip install -q chronos-forecasting==2.3.2 timesfm==3.0.2 statsmodels\n"
            "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')",
        rodar=["%cd /content/letter\n!python scripts/p6_banxico.py --etapa modelos 2>&1 | grep -v 'it/s'"],
        zip="letter_p6_banxico_resultados", gpu="T4"),
    "letter_p6_macrocast": dict(
        titulo="# letter P6: Banxico: MACROCAST\nRuntime novo com GPU L4 (a T4 nao suporta bem bf16). Rode as celulas em ordem.",
        arqs=["scripts/p6_macrocast.py", "dados/banxico/p6_entradas_macrocast.parquet"],
        pip="!pip install -q flash-linear-attention==0.5.0 fla-core==0.5.0 transformers==5.8.1 einops==0.7.0 "
            "gluonts==0.15.1 'numpy<2' PyYAML huggingface_hub\n!nvidia-smi --query-gpu=name --format=csv",
        rodar=["%cd /content/letter\n!python scripts/p6_macrocast.py --teste", "!python scripts/p6_macrocast.py"],
        zip="letter_p6_macrocast_resultados", gpu="L4"),
}


def celula(src, tipo="code"):
    c = {"cell_type": tipo, "metadata": {}, "source": src}
    if tipo == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main():
    for nome, n in NB.items():
        payload = {a: base64.b64encode((RAIZ / a).read_bytes()).decode() for a in n["arqs"]}
        cel = [celula(n["titulo"] + "\n\nGerado por `scripts/gerar_notebook_p6.py`.", "markdown"), celula(n["pip"]),
               celula("import base64, json, pathlib\n"
                      f"PAYLOAD = json.loads({json.dumps(json.dumps(payload))})\n"
                      "for nome, b in PAYLOAD.items():\n"
                      "    p = pathlib.Path('/content/letter') / nome\n"
                      "    p.parent.mkdir(parents=True, exist_ok=True)\n"
                      "    p.write_bytes(base64.b64decode(b))\n"
                      "print(sorted(PAYLOAD))")]
        cel += [celula(r) for r in n["rodar"]]
        cel.append(celula("import shutil\n"
                          f"shutil.make_archive('/content/{n['zip']}', 'zip', '/content/letter', 'dados/banxico')\n"
                          f"from google.colab import files; files.download('/content/{n['zip']}.zip')"))
        nb = {"cells": cel, "metadata": {"accelerator": "GPU", "colab": {"name": f"{nome}.ipynb", "gpuType": n["gpu"]},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = RAIZ / "colab" / f"{nome}.ipynb"
        out.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
        print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
