"""Figuras do paper v1 (ano seguinte, h_A = 1, snapshots 2002+, versao principal do P4a).

Fig. 1: erro medio y - B de cada benchmark e do Focus, por variavel. A distancia ao Focus e o julgamento medio J_B.
Fig. 2: beta (com intercepto) de y - B = a + b (F - B), com IC de 95% (cluster por ano-alvo, t(G-1)).

Le dados/resultados/p4a_painel.parquet (gerado por p4a_beta_macrocast.py). Os pontos sao recalculados aqui e
conferidos contra p4a_decomposicao.csv e p4a_beta.csv; a curva de mercado D vem do mesmo painel.

Uso: .venv/Scripts/python scripts/p4a_figuras.py
Saidas: figuras/fig1_erros.png, figuras/fig2_beta.png (+ .pdf)
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "dados" / "resultados"
OUT = RAIZ / "figuras"
VARS = [("ipca", "IPCA inflation (pp)"), ("selic", "Selic rate (pp)"), ("cambio", r"Exchange rate (R\$/US\$)")]
ROWS = [("M", "Mechanical M (Chronos-2, TimesFM)"), ("macrocast", "MACROCAST (vintage)"), ("M3", "M3 (three models)"),
        ("chronos2", "Chronos-2"), ("timesfm25", "TimesFM 2.5"), ("ar1", "AR(1)"), ("naive", "Naive"),
        ("D", "Market price (DI curve / forward)")]
AZUL, LARANJA, CINZA, TINTA = "#1F5FA8", "#B5651D", "#6B6B6B", "#1A1A1A"
COR = {"macrocast": AZUL, "D": LARANJA}


def estima(g):
    G = g.A.nunique()
    x, y = (g.focus - g.prev).values, (g.y - g.prev).values
    f = sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": g.A.values})
    q = stats.t.ppf(0.975, G - 1)
    return dict(erro_focus=(g.y - g.focus).mean(), erro_bench=(g.y - g.prev).mean(),
                beta=f.params[1], lo=f.params[1] - q * f.bse[1], hi=f.params[1] + q * f.bse[1])


def tabela():
    p = pd.read_parquet(RES / "p4a_painel.parquet")
    # precos de mercado (D) com todos os snapshots, como nas etapas P2/P2b auditadas; modelos na amostra principal
    p = p[(p.hA == 1) & (~p.flag_iqr | (p.modelo == "D")) & (pd.to_datetime(p.t) >= "2002-01-01")]
    linhas = [dict(variavel=v, modelo=m, **estima(g)) for (v, m), g in p.groupby(["variavel", "modelo"])
              if m in dict(ROWS)]
    t = pd.DataFrame(linhas)
    # conferencia com as tabelas do script pre-registrado
    b = pd.read_csv(RES / "p4a_beta.csv")
    b = b[(b.versao == "principal") & (b.amostra == "2002+") & (b.hA == 1)]
    chk = t.merge(b[["variavel", "modelo", "beta"]], on=["variavel", "modelo"], suffixes=("", "_ref"))
    assert np.allclose(chk.beta, chk.beta_ref, atol=1e-3), chk
    return t


def fig1(t):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    ypos = {m: i for i, (m, _) in enumerate(ROWS[::-1])}
    for ax, (v, titulo) in zip(axs, VARS):
        tv = t[t.variavel == v].set_index("modelo")
        ef = tv.erro_focus.iloc[0]
        ax.axvline(0, color="#BBBBBB", lw=0.8)
        ax.axvline(ef, color=TINTA, lw=1.2, ls="--")
        ax.text(ef, len(ROWS) - 0.35, " Focus", color=TINTA, fontsize=8, va="bottom")
        for m, _ in ROWS:
            if m not in tv.index:
                continue
            c = COR.get(m, CINZA)
            ax.plot([ef, tv.loc[m, "erro_bench"]], [ypos[m]] * 2, color=c, lw=1, alpha=0.5)
            ax.plot(tv.loc[m, "erro_bench"], ypos[m], "o", ms=7, color=c, mec="white", mew=1.5)
        ax.set_title(titulo, fontsize=9, color=TINTA)
        ax.tick_params(labelsize=8, colors="#444444")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.15)
    axs[0].set_yticks(range(len(ROWS)), [lab for _, lab in ROWS[::-1]], fontsize=8)
    axs[0].set_ylim(-0.6, len(ROWS) + 0.2)
    fig.supxlabel("Mean error, outcome minus forecast (one year ahead)", fontsize=8.5, color="#444444")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_erros.{ext}", dpi=200)


def fig2(t):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    rows = [r for r in ROWS]
    ypos = {m: i for i, (m, _) in enumerate(rows[::-1])}
    for ax, (v, titulo) in zip(axs, VARS):
        tv = t[t.variavel == v].set_index("modelo")
        ax.axvline(1, color=TINTA, lw=1.0, ls="--")
        ax.axvline(0, color="#BBBBBB", lw=0.8)
        for m, _ in rows:
            if m not in tv.index:
                continue
            c = COR.get(m, CINZA)
            ax.plot([tv.loc[m, "lo"], tv.loc[m, "hi"]], [ypos[m]] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(tv.loc[m, "beta"], ypos[m], "o", ms=7, color=c, mec="white", mew=1.5)
        ax.set_title(titulo, fontsize=9, color=TINTA)
        ax.tick_params(labelsize=8, colors="#444444")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_yticks(range(len(rows)), [lab for _, lab in rows[::-1]], fontsize=8)
    fig.supxlabel("Pass-through β of the Focus departure from the benchmark (95% CI, clustered by target year)",
                  fontsize=8.5, color="#444444")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_beta.{ext}", dpi=200)


if __name__ == "__main__":
    t = tabela()
    print(t.round(3).to_string(index=False))
    t.round(4).to_csv(RES / "p4a_figuras_dados.csv", index=False)
    fig1(t)
    fig2(t)
    sys.exit(0)
