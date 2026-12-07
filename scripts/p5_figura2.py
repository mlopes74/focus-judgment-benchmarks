"""Fig. 2 do paper v2: a mesma de p4a_figuras.py, mais um marcador vazado para o cambio contra o MACROCAST
sem os snapshots de 2002 (dados/resultados/p5_cambio.csv, etapa P5, exploratoria).

Uso: .venv/Scripts/python scripts/p5_figura2.py
Saida: figuras/fig2_beta_v3.png (+ .pdf); no eixo, 'Random walk' no lugar de 'Naive' (paper v3)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4a_figuras as f  # noqa: E402

plt = f.plt


def main():
    t = f.tabela()
    c = pd.read_csv(f.RES / "p5_cambio.csv")
    c = c[(c.amostra == "sem_2002") & (c.modelo == "macrocast")].iloc[0]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    rows = [(m, {"naive": "Random walk", "D": "Market price (DI curve / forward)"}.get(m, lab)) for m, lab in f.ROWS]
    ypos = {m: i for i, (m, _) in enumerate(rows[::-1])}
    for ax, (v, titulo) in zip(axs, f.VARS):
        tv = t[t.variavel == v].set_index("modelo")
        ax.axvline(1, color=f.TINTA, lw=1.0, ls="--")
        ax.axvline(0, color="#BBBBBB", lw=0.8)
        for m, _ in rows:
            if m not in tv.index:
                continue
            cor = f.COR.get(m, f.CINZA)
            ax.plot([tv.loc[m, "lo"], tv.loc[m, "hi"]], [ypos[m]] * 2, color=cor, lw=2, solid_capstyle="round")
            ax.plot(tv.loc[m, "beta"], ypos[m], "o", ms=7, color=cor, mec="white", mew=1.5)
        if v == "cambio":
            y0 = ypos["macrocast"] - 0.32
            ax.plot([c.ic_lo, c.ic_hi], [y0] * 2, color=f.AZUL, lw=1.2, solid_capstyle="round")
            ax.plot(c.beta, y0, "o", ms=6, mfc="white", mec=f.AZUL, mew=1.5)
            ax.annotate("without 2002", (c.ic_hi, y0), xytext=(4, 0), textcoords="offset points", fontsize=7,
                        color=f.AZUL, va="center")
        ax.set_title(titulo, fontsize=9, color=f.TINTA)
        ax.tick_params(labelsize=8, colors="#444444")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_yticks(range(len(rows)), [lab for _, lab in rows[::-1]], fontsize=8)
    fig.supxlabel("Slope β of the Focus departure from the benchmark (95% CI, clustered by target year)",
                  fontsize=8.5, color="#444444")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f.OUT / f"fig2_beta_v3.{ext}", dpi=200)


if __name__ == "__main__":
    main()
