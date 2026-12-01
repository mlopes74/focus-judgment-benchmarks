"""P4a: roda o MACROCAST nas entradas de p4a_entradas.parquet (pre-registro: PREREGISTRO.md, etapa P4a). Roda no Colab (GPU).

Repositorio shubhranshu/MacroCast fixado no commit REV; forecast.py do repositorio sem alteracoes.
Para cada snapshot: checkpoint da safra min(ano(t)-1, 2023); predict(x, horizon=24, freq="M", start=start);
grava a mediana (q0,5) e os quantis 0,1 e 0,9 de cada passo.

Uso: python scripts/p4a_macrocast.py [--teste]   (--teste: 3 snapshots por variavel, so para checar o ambiente)
Saidas: dados/contrafactual/p4a_caminhos.parquet (variavel, mes, t, safra, passo, q10, q50, q90),
        dados/contrafactual/p4a_macrocast_versoes.json
"""
import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "dados" / "contrafactual"
REPO, REV = "shubhranshu/MacroCast", "424674f69b7bdf1b8d9d5933969544bf0b1de4cb"
H = 24


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(teste):
    import torch
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id=REPO, revision=REV)
    sys.path.insert(0, local)
    from forecast import MacroCastForecaster

    manifest = json.loads((Path(local) / "manifest.json").read_text())
    arq_safra = {v["year"]: v["file"] for v in manifest["vintages"]}
    e = pd.read_parquet(SAIDA / "p4a_entradas.parquet")
    if teste:
        e = e.groupby("variavel").head(3)
    linhas, hashes, tempos = [], {}, {}
    for safra, g in e.groupby("safra"):
        t0 = time.time()
        f = MacroCastForecaster.from_pretrained(local, year=int(safra))
        hashes[int(safra)] = sha256(Path(local) / arq_safra[int(safra)])
        for r in g.itertuples():
            _, q = f.predict(np.asarray(r.x, dtype=np.float32), horizon=H, freq="M", start=r.start)
            q = q[:, 0, :]  # [H, 9 quantis 0,1..0,9]
            assert np.isfinite(q).all(), f"previsao nao finita: {r.variavel} {r.mes}"
            for k in range(H):
                linhas.append(dict(variavel=r.variavel, mes=r.mes, t=r.t, safra=int(safra), passo=k + 1,
                                   q10=float(q[k, 0]), q50=float(q[k, 4]), q90=float(q[k, 8])))
        tempos[int(safra)] = round(time.time() - t0, 1)
        print(f"safra {safra}: {len(g)} snapshots, {tempos[int(safra)]}s", flush=True)
    df = pd.DataFrame(linhas)
    sufixo = "_teste" if teste else ""
    df.to_parquet(SAIDA / f"p4a_caminhos{sufixo}.parquet", index=False)
    versoes = {p: version(p) for p in ["torch", "transformers", "flash-linear-attention", "fla-core", "gluonts",
                                       "numpy", "pandas", "huggingface_hub"]}
    versoes.update(repo=f"{REPO}@{REV}", quantis=f.quantiles, gpu=torch.cuda.get_device_name(0),
                   sha256_checkpoints=hashes, tempos_s=tempos, n_snapshots=len(e))
    (SAIDA / f"p4a_macrocast_versoes{sufixo}.json").write_text(json.dumps(versoes, indent=2, default=str))
    print(df.groupby(["variavel", "passo"]).q50.mean().unstack().iloc[:, [0, 11, 23]], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", action="store_true")
    main(ap.parse_args().teste)
