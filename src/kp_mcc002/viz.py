"""Estilo grafico y figuras del proyecto.

Las figuras viven aqui y no dentro del notebook por una razon practica: el
informe, las diapositivas y el notebook deben mostrar exactamente la misma
imagen. Si cada documento redibujara por su cuenta, una correccion tardia
dejaria versiones distintas del mismo grafico, y la consigna penaliza esas
inconsistencias.

Criterios de diseno
-------------------
* Paleta Okabe-Ito, disenada para ser distinguible con deuteranopia y
  protanopia (las dos formas mas comunes de daltonismo).
* Ningun grafico depende solo del color: se usan ademas forma de marcador,
  trazo o texto directo.
* Sin cajas superiores ni derechas, rejilla tenue detras de los datos.
* Todo texto en espanol y con unidades explicitas.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[2]
DIR_FIGURAS = RAIZ / "figures"

# Paleta Okabe-Ito (segura para daltonismo).
AZUL = "#0072B2"
NARANJA = "#E69F00"
VERDE = "#009E73"
BERMELLON = "#D55E00"
MORADO = "#CC79A7"
CELESTE = "#56B4E9"
AMARILLO = "#F0E442"
GRIS = "#7F7F7F"
NEGRO = "#111111"

COLOR_FASE = {"minimo": AZUL, "intermedio": GRIS, "maximo": BERMELLON}
COLOR_ESTADO = {"calma": AZUL, "activo": NARANJA, "tormenta": BERMELLON}
COLOR_METODO = {"Wilson": AZUL, "Wilson (n efectivo)": CELESTE,
                "bootstrap iid": VERDE, "bootstrap por bloques": BERMELLON}


def aplicar_estilo() -> None:
    """Configura matplotlib para todas las figuras del proyecto."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.dpi": 110,
        "axes.facecolor": "white",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "grid.color": "#DDDDDD",
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "font.family": "sans-serif",
        "font.size": 10,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.autolayout": False,
    })


def guardar(fig, nombre: str, carpeta: Path | None = None) -> Path:
    """Guarda en PNG (para el notebook) y PDF (vectorial, para el informe)."""
    carpeta = Path(carpeta or DIR_FIGURAS)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_png = carpeta / f"{nombre}.png"
    fig.savefig(ruta_png)
    fig.savefig(carpeta / f"{nombre}.pdf")
    return ruta_png


def pie_de_figura(fig, texto: str, y: float = -0.02) -> None:
    """Nota al pie dentro de la figura, para que sobreviva al recorte."""
    fig.text(0.01, y, texto, ha="left", va="top", fontsize=8, color="#555555", wrap=True)


def sombrear_fases(ax, fases: pd.DataFrame, alpha: float = 0.13) -> None:
    """Sombrea el eje temporal segun la fase del ciclo solar.

    Recorre los meses agrupando tramos consecutivos de la misma fase para no
    dibujar un rectangulo por mes (que dejaria bordes visibles).
    """
    f = fases.sort_values("mes_fecha").reset_index(drop=True)
    inicio, fase_actual = f.loc[0, "mes_fecha"], f.loc[0, "fase"]
    for i in range(1, len(f) + 1):
        cambio = i == len(f) or f.loc[i, "fase"] != fase_actual
        if cambio:
            fin = f.loc[i - 1, "mes_fecha"] + pd.offsets.MonthEnd(1)
            if fase_actual != "intermedio":
                ax.axvspan(inicio, fin, color=COLOR_FASE[fase_actual], alpha=alpha, lw=0, zorder=0)
            if i < len(f):
                inicio, fase_actual = f.loc[i, "mes_fecha"], f.loc[i, "fase"]


def ecdf(x) -> tuple[np.ndarray, np.ndarray]:
    """Funcion de distribucion empirica, util para comparar grupos sin binning."""
    x = np.sort(np.asarray(x, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def qq_contra(ax, datos, distribucion, params, color=AZUL, titulo="") -> None:
    """Grafico cuantil-cuantil de los datos contra una distribucion ajustada.

    Se usa la posicion de graficacion de Blom, (i - 3/8)/(n + 1/4), que reduce
    el sesgo en las colas frente a la version ingenua i/n.
    """
    datos = np.sort(np.asarray(datos, dtype=float))
    n = len(datos)
    p = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    teoricos = distribucion.ppf(p, *params)
    ax.plot(teoricos, datos, "o", ms=3, mfc="none", mec=color, alpha=0.6)
    lims = [min(teoricos.min(), datos.min()), max(teoricos.max(), datos.max())]
    ax.plot(lims, lims, "-", color=NEGRO, lw=1)
    ax.set_xlabel("Cuantiles teoricos")
    ax.set_ylabel("Cuantiles muestrales")
    if titulo:
        ax.set_title(titulo)


def barra_intervalo(ax, y, estimacion, inferior, superior, color, etiqueta=None,
                    marcador="o") -> None:
    """Dibuja un intervalo horizontal con su estimacion puntual."""
    ax.plot([inferior, superior], [y, y], color=color, lw=2.4, solid_capstyle="round",
            zorder=2)
    ax.plot([estimacion], [y], marcador, color=color, ms=7, mec="white", mew=1.2,
            zorder=3, label=etiqueta)


def anotar(ax, texto: str, xy, xytext, color=NEGRO) -> None:
    """Anotacion con flecha, para senalar el dato que sostiene una afirmacion."""
    ax.annotate(texto, xy=xy, xytext=xytext, fontsize=9, color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85))


def histograma_con_ajustes(ax, datos, ajustes: dict, bins=20, colores=None,
                           etiqueta_x="") -> None:
    """Histograma en densidad con las densidades MLE superpuestas."""
    colores = colores or {"Gamma": BERMELLON, "Lognormal": NARANJA, "Weibull": VERDE}
    ax.hist(datos, bins=bins, density=True, color="#CCCCCC", edgecolor="#666666",
            linewidth=0.6, label="datos observados")
    x = np.linspace(np.min(datos) * 0.98, np.max(datos) * 1.02, 400)
    for nombre, ajuste in ajustes.items():
        ax.plot(x, ajuste.distribucion.pdf(x, *ajuste.parametros), lw=2,
                color=colores.get(nombre, GRIS),
                label=f"{nombre} (AIC {ajuste.aic:.0f})")
    ax.set_xlabel(etiqueta_x)
    ax.set_ylabel("Densidad")
    ax.legend()


def traza_y_densidad(cadenas: list[np.ndarray], nombres: list[str], figsize=(11, 3.2)):
    """Panel de trazas y densidades marginales de un muestreador MCMC.

    La traza debe verse como una banda horizontal sin tendencia ni saltos: es la
    inspeccion visual que ningun diagnostico numerico reemplaza.
    """
    d = len(nombres)
    fig, axs = plt.subplots(d, 2, figsize=(figsize[0], figsize[1] * d),
                            gridspec_kw={"width_ratios": [2.4, 1]})
    axs = np.atleast_2d(axs)
    colores = [AZUL, BERMELLON, VERDE, MORADO]
    for j, nombre in enumerate(nombres):
        for i, cad in enumerate(cadenas):
            axs[j, 0].plot(cad[:, j], lw=0.4, alpha=0.75,
                           color=colores[i % len(colores)], label=f"cadena {i+1}")
            axs[j, 1].hist(cad[:, j], bins=60, density=True, histtype="step",
                           color=colores[i % len(colores)], lw=1.2)
        axs[j, 0].set_ylabel(nombre)
        axs[j, 0].set_xlabel("iteracion (post calentamiento)")
        axs[j, 1].set_xlabel(nombre)
        axs[j, 1].set_ylabel("densidad")
        if j == 0:
            axs[j, 0].legend(ncol=len(cadenas), loc="upper right")
    fig.tight_layout()
    return fig, axs
