"""Fig. 1 do paper v3: inclinacao beta (com intercepto) contra a REQM de cada benchmark, no cambio,
para o Focus (Brasil) e a pesquisa do Banxico (Mexico, data de informacao t0), nos dois horizontes.

Le p4a_beta.csv, p4a_acuracia.csv, p2b_beta.csv, p2b_acuracia.csv (Brasil; amostra 2002+, versao principal),
p6_beta.csv (Mexico) e as correlacoes de postos ja gravadas em p5_ordem_amostras.csv e p6_ordem.csv.
Grava os pontos em dados/resultados/p6_figura_dados.csv.

Uso: .venv/Scripts/python scripts/p6_figura.py
Saida: figuras/fig1_beta_rmse.png (+ .pdf)
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RES, OUT = RAIZ / "dados" / "resultados", RAIZ / "figuras"
ROT = {"naive": "RW", "M": "M", "M3": "M3", "chronos2": "C2", "timesfm25": "TFM", "ar1": "AR(1)",
       "macrocast": "MC", "D": "Fwd"}
AZUL, LARANJA, CINZA, TINTA = "#1F5FA8", "#B5651D", "#6B6B6B", "#1A1A1A"
COR = {"macrocast": AZUL, "D": LARANJA}
# deslocamento dos rotulos que se sobrepoem (pontos; so layout)
DESL = {("Brazil", 1, "M"): (-14, -3), ("Brazil", 1, "timesfm25"): (6, -3), ("Brazil", 1, "ar1"): (6, -10),
        ("Brazil", 1, "M3"): (7, 3), ("Brazil", 1, "chronos2"): (7, -4), ("Mexico", 0, "ar1"): (-8, 8), ("Mexico", 0, "macrocast"): (6, 6),
        ("Mexico", 0, "chronos2"): (-4, -13), ("Mexico", 0, "M3"): (4, -13), ("Mexico", 0, "timesfm25"): (-30, -13), ("Mexico", 1, "M"): (6, -12),
        ("Brazil", 0, "timesfm25"): (-6, -14), ("Mexico", 1, "macrocast"): (-18, 7)}


def pontos():
    k = ["variavel", "versao", "amostra", "modelo", "hA"]
    br = pd.read_csv(RES / "p4a_acuracia.csv").merge(pd.read_csv(RES / "p4a_beta.csv"), on=k)
    br = br[(br.variavel == "cambio") & (br.versao == "principal") & (br.amostra == "2002+")]
    kk = ["amostra", "modelo", "hA"]
    d = pd.read_csv(RES / "p2b_beta.csv").merge(pd.read_csv(RES / "p2b_acuracia.csv"), on=kk)
    d = d[(d.modelo == "D") & (d.amostra == "2002+")]
    br = pd.concat([br[["modelo", "hA", "beta", "rmse_bench"]], d[["modelo", "hA", "beta", "rmse_bench"]]])
    mx = pd.read_csv(RES / "p6_beta.csv")
    mx = mx[(mx.variavel == "cambio") & (mx["info"] == "t0") & mx.modelo.isin(ROT)]
    t = pd.concat([br.assign(pais="Brazil"), mx[["modelo", "hA", "beta", "rmse_bench"]].assign(pais="Mexico")])
    ob = pd.read_csv(RES / "p5_ordem_amostras.csv")
    ob = ob[(ob.variavel == "cambio") & (ob.amostra == "2002+")].set_index("hA").spearman_beta_rmse
    om = pd.read_csv(RES / "p6_ordem.csv")
    om = om[(om.variavel == "cambio") & (om["info"] == "t0") & (om.amostra == "2002+")].set_index("hA").spearman_beta_rmse
    t["spearman"] = [(ob if p == "Brazil" else om)[h] for p, h in zip(t.pais, t.hA)]
    return t


def main():
    t = pontos()
    t.round(4).to_csv(RES / "p6_figura_dados.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.2), sharey=True)
    for i, (hA, nome_h) in enumerate([(1, "year-ahead"), (0, "current-year")]):
        for j, (pais, un) in enumerate([("Brazil", r"R\$/US\$"), ("Mexico", r"MXN/US\$")]):
            ax, g = axs[i, j], t[(t.pais == pais) & (t.hA == hA)]
            ax.axhline(1, color=TINTA, lw=1.0, ls="--")
            ax.axhline(0, color="#BBBBBB", lw=0.8)
            for r in g.itertuples():
                c = COR.get(r.modelo, CINZA)
                ax.plot(r.rmse_bench, r.beta, "o", ms=7, color=c, mec="white", mew=1.5)
                desl = DESL.get((pais, hA, r.modelo), (5, 5))
                ax.annotate(ROT[r.modelo], (r.rmse_bench, r.beta), xytext=desl, textcoords="offset points",
                            fontsize=7.5, color=c)
            ax.set_title(f"{pais}, {nome_h} (rank correlation {g.spearman.iloc[0]:.2f})", fontsize=9, color=TINTA)
            ax.set_xlabel(f"Benchmark RMSE ({un})", fontsize=8.5, color="#444444")
            ax.tick_params(labelsize=8, colors="#444444")
            ax.margins(x=0.12)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axs[i, 0].set_ylabel("Slope β", fontsize=8.5, color="#444444")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_beta_rmse.{ext}", dpi=200)


if __name__ == "__main__":
    main()
