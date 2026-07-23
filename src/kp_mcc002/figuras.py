"""Las figuras del trabajo, una funcion por figura.

Cada funcion recibe los datos o el bloque de resultados que necesita y devuelve
el objeto `Figure`. El notebook, el informe y las diapositivas llaman a estas
mismas funciones, de modo que las tres versiones de un grafico son literalmente
la misma imagen.

Criterio de contenido: cada figura debe poder defenderse respondiendo "que
pregunta contesta". Si un panel no contesta ninguna, sobra.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import stats

from . import ciclo, datos
from .viz import (AZUL, BERMELLON, CELESTE, GRIS, MORADO, NARANJA, NEGRO, VERDE,
                  COLOR_ESTADO, COLOR_FASE, ecdf, guardar, histograma_con_ajustes,
                  qq_contra, sombrear_fases)


# ---------------------------------------------------------------------------

def fig01_panorama(dia: pd.DataFrame, fases: pd.DataFrame):
    """Serie temporal conjunta: actividad geomagnetica sobre el ciclo solar.

    Contesta: como se ven los datos y donde estan las fases que vamos a comparar.
    """
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                            gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})

    ax = axs[0]
    sombrear_fases(ax, fases)
    ax.plot(dia["fecha"], dia["Kp_max"], lw=0.35, color="#8899AA", alpha=0.85,
            label="Kp maximo diario")
    media_movil = dia.set_index("fecha")["Kp_max"].rolling("81D", center=True).mean()
    ax.plot(media_movil.index, media_movil.values, lw=2, color=NEGRO,
            label="media movil de 81 dias (3 rotaciones solares)")
    ax.axhline(datos.UMBRAL_TORMENTA, color=BERMELLON, ls="--", lw=1.2,
               label="umbral de tormenta (Kp = 5)")
    ax.set_ylabel("Indice Kp")
    ax.set_ylim(0, 9)
    ax.set_title("Actividad geomagnetica y ciclo solar, 2010-2023")
    ax.legend(loc="upper left", ncol=2)

    ax = axs[1]
    sombrear_fases(ax, fases)
    ax.plot(dia["fecha"], dia["SN"], lw=0.4, color=CELESTE, alpha=0.8,
            label="numero de manchas diario")
    ax.plot(fases["mes_fecha"], fases["SN_suave"], lw=2.4, color=AZUL,
            label="suavizado a 13 meses (define la fase)")
    ax.set_ylabel("Numero de manchas solares")
    ax.set_xlabel("Ano")
    ax.legend(loc="upper left")

    manchas = [plt.Rectangle((0, 0), 1, 1, fc=COLOR_FASE["maximo"], alpha=0.3),
               plt.Rectangle((0, 0), 1, 1, fc=COLOR_FASE["minimo"], alpha=0.3)]
    axs[1].legend(handles=axs[1].get_legend_handles_labels()[0] + manchas,
                  labels=axs[1].get_legend_handles_labels()[1] + ["fase de maximo", "fase de minimo"],
                  loc="upper left", ncol=2)
    return fig


def fig02_distribucion_anual(tri: pd.DataFrame, por_anio: pd.DataFrame):
    """Distribucion de Kp ano a ano contra la tasa de tormentas y el nivel solar.

    Contesta: el maximo solar (2014) es el ano mas tormentoso? La respuesta
    visual es que no, y de ahi arranca el matiz central del trabajo.
    """
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5),
                            gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.16})
    anios = sorted(tri["anio"].unique())
    fase_anual = tri.groupby("anio")["fase"].agg(lambda s: s.value_counts().idxmax())

    ax = axs[0]
    # seaborn maneja el agrupado por categoria y el orden de las cajas; el color
    # se asigna despues por fase para que la lectura no dependa del eje.
    sns.boxplot(data=tri, x="anio", y="Kp", ax=ax, order=anios,
                width=0.62, linewidth=0.9,
                flierprops=dict(marker=".", ms=2.2, mfc=GRIS, mec="none", alpha=0.35),
                medianprops=dict(color=NEGRO, lw=1.5),
                whiskerprops=dict(color="#666666"), capprops=dict(color="#666666"))
    for caja, a in zip(ax.patches, anios):
        caja.set_facecolor(COLOR_FASE[fase_anual[a]])
        caja.set_alpha(0.55)
        caja.set_edgecolor("#555555")
    ax.set_xlabel("")
    ax.axhline(datos.UMBRAL_TORMENTA, color=BERMELLON, ls="--", lw=1.2)
    ax.text(-0.4, 5.15, "umbral de tormenta", color=BERMELLON, fontsize=8.5)
    ax.set_ylabel("Indice Kp")
    ax.set_title("Distribucion anual de Kp: el maximo solar no es el ano mas tormentoso")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLOR_FASE[f], alpha=0.55)
                       for f in ciclo.ORDEN_FASES],
              labels=[f"fase de {f}" for f in ciclo.ORDEN_FASES], ncol=3, loc="upper right")

    ax = axs[1]
    ax.bar(por_anio["anio"], por_anio["tasa_tormenta"] * 100, color=BERMELLON, alpha=0.75,
           width=0.62, label="horas con tormenta (%)")
    ax.set_ylabel("Intervalos con Kp >= 5 (%)", color=BERMELLON)
    ax.tick_params(axis="y", labelcolor=BERMELLON)
    ax.set_xlabel("Ano")
    ax2 = ax.twinx()
    ax2.plot(por_anio["anio"], por_anio["SN_medio"], "o-", color=AZUL, lw=2, ms=5,
             label="manchas solares (media anual)")
    ax2.set_ylabel("Numero medio de manchas", color=AZUL)
    ax2.tick_params(axis="y", labelcolor=AZUL)
    ax2.grid(False)
    pico_tormenta = int(por_anio.loc[por_anio["tasa_tormenta"].idxmax(), "anio"])
    tasa_pico = por_anio["tasa_tormenta"].max() * 100
    ax.set_ylim(0, tasa_pico * 1.45)
    ax.annotate(f"{pico_tormenta}: ano mas tormentoso\n(fase descendente del ciclo 24)",
                xy=(pico_tormenta, tasa_pico), xytext=(pico_tormenta + 0.55, tasa_pico * 1.30),
                fontsize=8.5, color=BERMELLON, ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color=BERMELLON, lw=1))
    # El maximo del ciclo 24 (2014) es el contraejemplo que sostiene el titulo.
    tasa_2014 = float(por_anio.loc[por_anio["anio"] == 2014, "tasa_tormenta"].iloc[0]) * 100
    ax.annotate("2014: maximo del ciclo 24,\npero pocas tormentas",
                xy=(2014, tasa_2014), xytext=(2010.4, tasa_pico * 1.02),
                fontsize=8.5, color=NEGRO, ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=NEGRO, lw=1))
    return fig


def fig03_condicional(tri: pd.DataFrame, central: dict):
    """Distribucion de Kp condicional a la fase del ciclo.

    Contesta la pregunta central en tres lenguajes: densidad, funcion acumulada
    y frecuencia por tramo. Las tres cuentan la misma historia -- desplazamiento
    moderado de toda la distribucion, no solo de la cola.
    """
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))

    ax = axs[0]
    for fase in ciclo.ORDEN_FASES:
        v = tri.loc[tri["fase"] == fase, "Kp"]
        ax.hist(v, bins=np.arange(-1 / 6, 9.2, 1 / 3), density=True, histtype="step",
                lw=1.8, color=COLOR_FASE[fase], label=f"{fase} (n={len(v)})")
    ax.axvline(datos.UMBRAL_TORMENTA, color=NEGRO, ls="--", lw=1)
    ax.set_xlabel("Indice Kp"); ax.set_ylabel("Densidad"); ax.set_xlim(0, 9)
    ax.set_title("Densidad por fase")
    ax.legend()

    ax = axs[1]
    for fase in ciclo.ORDEN_FASES:
        x, y = ecdf(tri.loc[tri["fase"] == fase, "Kp"])
        ax.step(x, y, where="post", lw=1.9, color=COLOR_FASE[fase], label=fase)
    ax.axvline(datos.UMBRAL_TORMENTA, color=NEGRO, ls="--", lw=1)
    ax.set_xlabel("Indice Kp"); ax.set_ylabel("F(Kp) empirica"); ax.set_xlim(0, 9)
    ax.set_title("Acumuladas: dominancia estocastica")
    ax.legend()
    r = central["mann_whitney"].tamano_efecto
    ax.text(0.97, 0.05, f"r biserial = {r:.3f}\nd de Cohen = {central['d_cohen']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRIS))

    ax = axs[2]
    cond = central["distribucion_condicional"] * 100
    x = np.arange(len(cond.index))
    ancho = 0.27
    for i, fase in enumerate(ciclo.ORDEN_FASES):
        ax.bar(x + (i - 1) * ancho, cond[fase], ancho, color=COLOR_FASE[fase],
               alpha=0.85, label=fase)
    ax.set_xticks(x); ax.set_xticklabels(cond.index, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Tramo de Kp"); ax.set_ylabel("Porcentaje de intervalos (%)")
    ax.set_yscale("log")
    ax.set_title("Frecuencia por tramo (escala log)")
    ax.legend()
    return fig


def fig04_cola_tormenta(ajustes: dict):
    """Ajuste parametrico de Kp en regimen de tormenta y su diagnostico.

    Contesta: que familia describe la severidad de las tormentas, y por que la
    respuesta depende de tratar Kp como continuo o como discreto.
    """
    y = ajustes["datos"]
    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.42, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2])
    histograma_con_ajustes(ax, y, ajustes["ajustes"],
                           bins=np.arange(0, y.max() + 1 / 3, 1 / 3),
                           etiqueta_x="Exceso sobre el umbral,  Kp - 5 (+1/6)")
    ax.set_title("Ajuste MLE continuo sobre el exceso de tormenta")

    ax = fig.add_subplot(gs[0, 2])
    tabla = ajustes["tabla_discretizada"]
    y_pos = np.arange(len(tabla))
    paleta_dist = {"Gamma": BERMELLON, "Lognormal": NARANJA, "Weibull": VERDE}
    ax.barh(y_pos, tabla["peso_Akaike"],
            color=[paleta_dist[d] for d in tabla["distribucion"]], alpha=0.85)
    ax.set_xlim(0, 1.35)
    ax.set_yticks(y_pos); ax.set_yticklabels(tabla["distribucion"])
    ax.set_xlabel("Peso de Akaike")
    ax.set_title("Con verosimilitud\ncensurada por intervalo", fontsize=10.5)
    ax.invert_yaxis()
    for i, (w, p) in enumerate(zip(tabla["peso_Akaike"], tabla["chi2_p"])):
        ax.text(min(w + 0.03, 0.75), i, f"chi2 p={p:.1e}", va="center", fontsize=8)

    colores = {"Gamma": BERMELLON, "Lognormal": NARANJA, "Weibull": VERDE}
    for j, (nombre, aj) in enumerate(ajustes["ajustes"].items()):
        ax = fig.add_subplot(gs[1, j])
        qq_contra(ax, y, aj.distribucion, aj.parametros, color=colores[nombre],
                  titulo=f"QQ: {nombre}")
        ax.text(0.05, 0.95, f"D = {aj.ks_estadistico:.3f}\np(boot) = {aj.ks_p_bootstrap:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRIS, alpha=0.9))
    fig.suptitle("Los escalones de los QQ delatan que Kp es discreto, no continuo",
                 fontsize=11, y=0.98)
    return fig


def fig05_proporciones(prop: dict):
    """Proporcion anual de tormentas con cuatro intervalos de confianza al 95 %.

    Contesta: cuanta incertidumbre tiene la tasa de tormentas, y cuanto de esa
    incertidumbre se esconde al suponer independencia.
    """
    tabla = prop["tabla"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6),
                            gridspec_kw={"width_ratios": [1.75, 1]})

    ax = axs[0]
    x = tabla["anio"].to_numpy()
    p = tabla["proporcion"].to_numpy() * 100
    especificaciones = [
        ("wilson", "IC Wilson (supone independencia)", AZUL, -0.22, "o"),
        ("wilson_eff", "IC Wilson con n efectivo", CELESTE, -0.07, "s"),
        ("boot_iid", "bootstrap iid", VERDE, 0.07, "^"),
        ("boot_bloques", "bootstrap por bloques", BERMELLON, 0.22, "D"),
    ]
    for clave, etiqueta, color, desplazamiento, marcador in especificaciones:
        lo = tabla[f"{clave}_inf"].to_numpy() * 100
        hi = tabla[f"{clave}_sup"].to_numpy() * 100
        ax.errorbar(x + desplazamiento, p, yerr=[p - lo, hi - p], fmt=marcador, ms=4,
                    color=color, capsize=2.5, lw=1.4, mfc="white", label=etiqueta)
    ax.set_xlabel("Ano"); ax.set_ylabel("Intervalos con Kp >= 5 (%)")
    ax.set_title("Proporcion anual de tormentas e incertidumbre segun el metodo")
    # Deja aire arriba para que la leyenda no tape el intervalo mas alto (2015).
    tope = float((tabla[["wilson_eff_sup", "boot_bloques_sup"]].to_numpy().max()) * 100)
    ax.set_ylim(-0.25, tope * 1.42)
    ax.legend(ncol=2, loc="upper left", fontsize=8.5)

    ax = axs[1]
    razon = tabla["amplitud_boot_bloques"] / tabla["amplitud_boot_iid"]
    ax.bar(x, razon, color=BERMELLON, alpha=0.8, width=0.62)
    ax.axhline(1.0, color=NEGRO, lw=1.2, ls="--")
    ax.set_xlabel("Ano")
    ax.set_ylabel("amplitud por bloques / amplitud iid")
    ax.set_title("Cuanto se subestima la incertidumbre\nal ignorar la autocorrelacion",
                 fontsize=10.5)
    ax.text(0.5, 0.04, f"factor global: {prop['global']['factor_ensanchamiento']:.2f}x",
            transform=ax.transAxes, ha="center", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=BERMELLON))
    return fig


def fig06_solar(dia: pd.DataFrame, reg: dict):
    """Relacion entre indices solares rezagados y severidad geomagnetica diaria.

    Contesta: cuanto anticipa el Sol la actividad geomagnetica, y en que escala
    de tiempo. Las dos escalas que aparecen son fisicas, no artefactos.
    """
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4),
                            gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axs[0]
    c = reg["curva_rezagos"]
    ax.plot(c["rezago_dias"], c["corr_SN"], "o-", color=AZUL, ms=4, lw=1.7,
            label="manchas solares (SN)")
    ax.plot(c["rezago_dias"], c["corr_F10_7adj_limpio"], "s-", color=NARANJA, ms=4, lw=1.7,
            label="flujo solar F10.7")
    minimo = float(min(c["corr_SN"].min(), c["corr_F10_7adj_limpio"].min()))
    maximo = float(max(c["corr_SN"].max(), c["corr_F10_7adj_limpio"].max()))
    ax.set_ylim(minimo - 0.022, maximo + 0.006)
    ax.axvline(reg["rezago_fisico"], color=BERMELLON, ls="--", lw=1.3)
    ax.annotate("2 dias: transito tipico\nde una eyeccion coronal",
                xy=(reg["rezago_fisico"], minimo + 0.004),
                xytext=(5.5, minimo - 0.004), fontsize=8, color=BERMELLON,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=BERMELLON, lw=1))
    ax.axvspan(22, 28, color=MORADO, alpha=0.13)
    ax.text(25, minimo - 0.018, "27 dias:\nrotacion solar de Bartels",
            fontsize=8, ha="center", va="bottom", color=MORADO)
    ax.set_xlabel("Rezago (dias)"); ax.set_ylabel("Correlacion con Kp maximo diario")
    ax.set_title("La correlacion revela dos escalas fisicas")
    ax.legend()

    ax = axs[1]
    k = reg["rezago_fisico"]
    d = dia.copy()
    d["SN_rez"] = d["SN"].shift(k)
    sc = ax.scatter(d["SN_rez"], d["Kp_max"], c=d["SN_suave"], cmap="viridis",
                    s=7, alpha=0.35, edgecolors="none")
    binned = d.dropna(subset=["SN_rez"]).copy()
    binned["grupo"] = pd.qcut(binned["SN_rez"], 10, duplicates="drop")
    med = binned.groupby("grupo", observed=True).agg(
        x=("SN_rez", "median"), y=("Kp_max", "median"))
    ax.plot(med["x"], med["y"], "o-", color=BERMELLON, lw=2.2, ms=6,
            label="mediana por decil de SN")
    ax.set_xlabel(f"Manchas solares con {k} dias de rezago")
    ax.set_ylabel("Kp maximo del dia")
    ax.set_title("Relacion debil y muy dispersa")
    ax.legend(loc="upper left")
    plt.colorbar(sc, ax=ax, label="SN suavizado (fase del ciclo)")
    r2 = reg["modelo_fisico"]["ols"].r2
    ax.text(0.97, 0.04, f"R$^2$ del modelo OLS = {r2:.3f}", transform=ax.transAxes,
            ha="right", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRIS))
    return fig


def fig07_diagnosticos(resultado_ols, titulo: str = ""):
    """Los cuatro graficos diagnosticos canonicos de una regresion.

    Contesta: se cumplen los supuestos del modelo lineal? Aqui la respuesta es
    que no del todo, y la figura muestra exactamente donde falla.
    """
    modelo = resultado_ols.modelo
    resid = np.asarray(modelo.resid)
    ajustados = np.asarray(modelo.fittedvalues)
    influencia = modelo.get_influence()
    leverage = influencia.hat_matrix_diag
    resid_est = influencia.resid_studentized_internal

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    ax = axs[0, 0]
    ax.scatter(ajustados, resid, s=6, alpha=0.28, color=AZUL, edgecolors="none")
    suave = pd.Series(resid, index=ajustados).sort_index().rolling(200, center=True).mean()
    ax.plot(suave.index, suave.values, color=BERMELLON, lw=2)
    ax.axhline(0, color=NEGRO, ls="--", lw=1)
    ax.set_xlabel("Valores ajustados"); ax.set_ylabel("Residuos")
    ax.set_title("1. Residuos vs. ajustados")

    ax = axs[0, 1]
    stats.probplot(resid, dist="norm", plot=ax)
    ax.get_lines()[0].set(marker="o", ms=2.6, mfc="none", mec=AZUL, alpha=0.45, ls="")
    ax.get_lines()[1].set(color=BERMELLON, lw=1.6)
    ax.set_title("2. QQ normal de los residuos")
    ax.set_xlabel("Cuantiles teoricos"); ax.set_ylabel("Cuantiles muestrales")

    ax = axs[1, 0]
    ax.scatter(ajustados, np.sqrt(np.abs(resid_est)), s=6, alpha=0.28, color=AZUL,
               edgecolors="none")
    suave = (pd.Series(np.sqrt(np.abs(resid_est)), index=ajustados).sort_index()
             .rolling(200, center=True).mean())
    ax.plot(suave.index, suave.values, color=BERMELLON, lw=2)
    ax.set_xlabel("Valores ajustados")
    ax.set_ylabel(r"$\sqrt{|residuo\ estandarizado|}$")
    ax.set_title("3. Escala-localizacion")

    ax = axs[1, 1]
    ax.scatter(leverage, resid_est, s=6, alpha=0.28, color=AZUL, edgecolors="none")
    ax.axhline(0, color=NEGRO, ls="--", lw=1)
    p = modelo.df_model + 1
    n = int(modelo.nobs)
    ax.axvline(2 * p / n, color=VERDE, ls=":", lw=1.4)
    ax.text(2 * p / n, ax.get_ylim()[1] * 0.92, "  2p/n", color=VERDE, fontsize=8)
    for nivel, estilo in [(0.5, ":"), (1.0, "--")]:
        h = np.linspace(max(leverage.min(), 1e-4), leverage.max(), 200)
        with np.errstate(divide="ignore", invalid="ignore"):
            borde = np.sqrt(nivel * p * (1 - h) / h)
        ax.plot(h, borde, ls=estilo, color=BERMELLON, lw=1.2)
        ax.plot(h, -borde, ls=estilo, color=BERMELLON, lw=1.2)
    ax.set_ylim(np.percentile(resid_est, 0.05) - 1, np.percentile(resid_est, 99.95) + 1)
    ax.set_xlabel("Apalancamiento (leverage)")
    ax.set_ylabel("Residuo estandarizado")
    ax.set_title("4. Residuos vs. apalancamiento (contornos de Cook)")
    d_cook_max = float(np.max(influencia.cooks_distance[0]))
    ax.text(0.97, 0.04,
            f"Cook maxima = {d_cook_max:.4f}\n(ningun punto se acerca a 0.5:\n"
            "los contornos quedan fuera del rango)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRIS))

    if titulo:
        fig.suptitle(titulo, fontsize=11.5, y=0.995)
    fig.tight_layout()
    return fig


def fig08_bayes(bay: dict):
    """El analisis bayesiano completo en una figura.

    Contesta: como actualiza la evidencia a cada prior, cuanto importa el prior,
    y en que se parecen y en que se diferencian el intervalo creible y el de
    confianza.
    """
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)
    colores = [AZUL, VERDE, BERMELLON]

    # (a) priors
    ax = fig.add_subplot(gs[0, 0])
    p = np.linspace(0, 0.09, 800)
    for (nombre, prior), color in zip(bay["priors"].items(), colores):
        ax.plot(p * 100, prior.pdf(p), lw=2, color=color, label=nombre)
    ax.axvline(bay["tasa_ciclo_previo"] * 100, color=GRIS, ls="--", lw=1.3)
    ax.annotate(f"tasa del ciclo 23\n= {bay['tasa_ciclo_previo']*100:.2f} %",
                xy=(bay["tasa_ciclo_previo"] * 100, ax.get_ylim()[1] * 0.72),
                xytext=(bay["tasa_ciclo_previo"] * 100 + 1.6, ax.get_ylim()[1] * 0.80),
                fontsize=8, color=GRIS,
                arrowprops=dict(arrowstyle="->", color=GRIS, lw=1))
    ax.set_xlabel("Tasa de tormentas p (%)"); ax.set_ylabel("Densidad del prior")
    ax.set_title("(a) Tres priors")
    ax.legend(fontsize=7.5, loc="center left")

    # (b) posteriores con n completo
    ax = fig.add_subplot(gs[0, 1])
    from .bayes import Beta
    estilos = ["-", (0, (6, 3)), (0, (1.5, 2))]
    anchos = [3.2, 2.2, 1.6]
    for (nombre, prior), color, estilo, ancho in zip(bay["priors"].items(), colores,
                                                     estilos, anchos):
        post = Beta(prior.alfa + bay["datos"]["x"],
                    prior.beta + bay["datos"]["n"] - bay["datos"]["x"])
        pp = np.linspace(0.014, 0.021, 800)
        ax.plot(pp * 100, post.pdf(pp), lw=ancho, ls=estilo, color=color, label=nombre)
    ax.legend(fontsize=7)
    ax.set_xlabel("Tasa de tormentas p (%)"); ax.set_ylabel("Densidad posterior")
    ax.set_title("(b) Posteriores con n = 40 904\n(los priors son indistinguibles)",
                 fontsize=10)

    # (c) posteriores con n efectivo
    ax = fig.add_subplot(gs[0, 2])
    for (nombre, prior), color, estilo, ancho in zip(bay["priors"].items(), colores,
                                                     estilos, anchos):
        post = Beta(prior.alfa + bay["datos"]["x_efectivo"],
                    prior.beta + bay["datos"]["n_efectivo_ajustado"] - bay["datos"]["x_efectivo"])
        pp = np.linspace(0.010, 0.026, 800)
        ax.plot(pp * 100, post.pdf(pp), lw=ancho, ls=estilo, color=color, label=nombre)
    ax.legend(fontsize=7)
    ax.set_xlabel("Tasa de tormentas p (%)"); ax.set_ylabel("Densidad posterior")
    ax.set_title(f"(c) Con n efectivo = {bay['datos']['n_efectivo_ajustado']:.0f}\n"
                 "(ahora el prior si se nota)", fontsize=10)

    # (d) frecuentista vs bayesiano
    ax = fig.add_subplot(gs[1, 0])
    filas = [
        ("IC Wilson", bay["comparacion_frecuentista"]["wilson"], AZUL),
        ("IC Wilson (n efectivo)", bay["comparacion_frecuentista"]["wilson_efectivo"], CELESTE),
        ("IC bootstrap por bloques", bay["comparacion_frecuentista"]["bootstrap_bloques"], VERDE),
    ]
    for i, (etiqueta, iv, color) in enumerate(filas):
        ax.plot([iv.inferior * 100, iv.superior * 100], [i, i], lw=3, color=color)
        ax.plot(iv.estimacion * 100, i, "o", color=color, ms=6, mec="white")
    post_ref, post_eff = bay["posterior_referencia"], bay["posterior_efectiva"]
    for j, (etiqueta, post, color) in enumerate(
            [("IC creible (n completo)", post_ref, MORADO),
             ("IC creible (n efectivo)", post_eff, BERMELLON)], start=len(filas)):
        lo, hi = post.intervalo_colas_iguales()
        ax.plot([lo * 100, hi * 100], [j, j], lw=3, color=color)
        ax.plot(post.moda * 100, j, "D", color=color, ms=6, mec="white")
        filas.append((etiqueta, None, color))
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([f[0] for f in filas], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Tasa de tormentas p (%)")
    ax.set_title("(d) Confianza contra credibilidad", fontsize=10.5)

    # (e) posteriores por fase
    ax = fig.add_subplot(gs[1, 1])
    pp = np.linspace(0.004, 0.03, 800)
    for nombre, post, color in [("maximo solar", bay["posterior_maximo"], BERMELLON),
                                ("minimo solar", bay["posterior_minimo"], AZUL)]:
        ax.plot(pp * 100, post.pdf(pp), lw=2.2, color=color, label=nombre)
        ax.fill_between(pp * 100, post.pdf(pp), color=color, alpha=0.16)
    comp = bay["comparacion_fases"]
    ax.set_xlabel("Tasa de tormentas p (%)"); ax.set_ylabel("Densidad posterior")
    ax.set_title("(e) La pregunta central, en version bayesiana", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.text(0.97, 0.55,
            f"P(p$_{{max}}$ > p$_{{min}}$) = {comp['P(p_a > p_b)']:.4f}\n"
            f"razon = {comp['razon_mediana']:.2f}x\n"
            f"IC 95 %: [{comp['razon_ic95'][0]:.2f}, {comp['razon_ic95'][1]:.2f}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRIS))

    # (f) MAP anual
    ax = fig.add_subplot(gs[1, 2])
    pa = bay["por_anio"]
    ax.errorbar(pa["anio"], pa["MAP"] * 100,
                yerr=[(pa["MAP"] - pa["ic_creible_inf"]) * 100,
                      (pa["ic_creible_sup"] - pa["MAP"]) * 100],
                fmt="o", ms=4, color=MORADO, capsize=2.5, lw=1.3, mfc="white",
                label="IC creible (n completo)")
    ax.errorbar(pa["anio"] + 0.25, pa["MAP_eff"] * 100,
                yerr=[(pa["MAP_eff"] - pa["ic_creible_eff_inf"]) * 100,
                      (pa["ic_creible_eff_sup"] - pa["MAP_eff"]) * 100],
                fmt="s", ms=4, color=BERMELLON, capsize=2.5, lw=1.3, mfc="white",
                label="IC creible (n efectivo)")
    ax.set_xlabel("Ano"); ax.set_ylabel("MAP de la tasa anual (%)")
    ax.set_title("(f) Tasa anual: MAP e intervalo creible", fontsize=10.5)
    ax.set_xticks(range(int(pa["anio"].min()), int(pa["anio"].max()) + 1, 3))
    ax.legend(fontsize=8)
    return fig


def fig09_mcmc(muestreo: dict, validacion: dict):
    """Diagnostico del muestreador Metropolis-Hastings escrito desde cero.

    Contesta: la cadena convergio, y el codigo esta bien? El panel de validacion
    es el que responde lo segundo, comparando contra una posterior con formula
    cerrada.
    """
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(3, 3, hspace=0.5, wspace=0.3,
                          height_ratios=[1, 1, 1.15])
    cadenas = muestreo["cadenas_naturales"]
    nombres = ["alfa (forma)", "theta (escala)"]
    colores = [AZUL, BERMELLON, VERDE, MORADO]

    for j in range(2):
        ax = fig.add_subplot(gs[j, :2])
        for i, cad in enumerate(cadenas):
            ax.plot(cad[:, j], lw=0.3, alpha=0.7, color=colores[i % 4],
                    label=f"cadena {i+1}" if j == 0 else None)
        ax.set_ylabel(nombres[j])
        if j == 0:
            ax.set_title("Trazas: cuatro cadenas desde inicios dispersos", fontsize=10.5)
            leyenda = ax.legend(ncol=4, fontsize=8, loc="upper right")
            for linea in leyenda.get_lines():   # las trazas son finisimas a proposito
                linea.set_linewidth(2.5)        # pero la leyenda debe verse
                linea.set_alpha(1.0)
        else:
            ax.set_xlabel("Iteracion (tras el calentamiento)")

        ax = fig.add_subplot(gs[j, 2])
        for i, cad in enumerate(cadenas):
            ax.hist(cad[:, j], bins=70, density=True, histtype="step", lw=1.2,
                    color=colores[i % 4])
        r = muestreo["resumen_natural"].iloc[j]
        ax.axvline(muestreo["MAP_natural"][j], color=NEGRO, ls="--", lw=1.4)
        ax.axvline(muestreo["MLE"][j], color=VERDE, ls=":", lw=1.6)
        ax.set_xlabel(nombres[j]); ax.set_ylabel("densidad")
        ax.set_title(f"R = {r['R_hat']:.4f},  ESS = {r['ESS']:.0f}", fontsize=9.5)

    # (c) posterior conjunta
    ax = fig.add_subplot(gs[2, 0])
    todas = np.concatenate(cadenas, axis=0)
    ax.hexbin(todas[:, 0], todas[:, 1], gridsize=45, cmap="Blues", mincnt=1)
    ax.plot(*muestreo["MAP_natural"], "*", color=BERMELLON, ms=15, mec="white",
            label="MAP")
    ax.plot(*muestreo["MLE"], "P", color=VERDE, ms=9, mec="white", label="MLE")
    ax.set_xlabel("alfa (forma)"); ax.set_ylabel("theta (escala)")
    ax.set_title("Posterior conjunta", fontsize=10)
    ax.legend(fontsize=8)

    # (d) validacion contra la posterior analitica
    ax = fig.add_subplot(gs[2, 1])
    m = validacion["muestras"]
    ax.hist(m, bins=70, density=True, color=CELESTE, alpha=0.65,
            label="Metropolis-Hastings")
    x = np.linspace(m.min(), m.max(), 400)
    ax.plot(x, validacion["posterior_analitica"].pdf(x), color=BERMELLON, lw=2.2,
            label="posterior analitica")
    ax.set_xlabel("lambda"); ax.set_ylabel("densidad")
    ax.set_title("Validacion: caso con formula cerrada", fontsize=10)
    ax.legend(fontsize=8)
    ax.text(0.03, 0.96,
            f"error relativo de la media:\n{validacion['error_relativo_media']:.1e}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRIS))

    # (e) predictiva posterior contra datos
    ax = fig.add_subplot(gs[2, 2])
    bins = np.arange(0, max(muestreo["y"].max(), 4) + 1 / 3, 1 / 3)
    ax.hist(muestreo["y"], bins=bins, density=True, color="#CCCCCC",
            edgecolor="#666666", lw=0.6, label="observado")
    ax.hist(muestreo["predictiva"], bins=bins, density=True, histtype="step",
            lw=2, color=BERMELLON, label="predictiva posterior")
    ax.set_xlabel("Exceso Kp - 5"); ax.set_ylabel("densidad")
    ax.set_title("Comprobacion predictiva", fontsize=10)
    ax.legend(fontsize=8)
    return fig


def fig10_markov(mk: dict):
    """Matriz de transicion empirica: la justificacion de la cadena de Markov.

    Contesta: por que ningun metodo de este trabajo puede suponer independencia.
    """
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2),
                            gridspec_kw={"width_ratios": [1.2, 1, 0.95], "wspace": 0.42})

    ax = axs[0]
    P = mk["transicion"].to_numpy()
    im = ax.imshow(P, cmap="YlOrRd", vmin=0, vmax=1)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            ax.text(j, i, f"{P[i, j]:.3f}", ha="center", va="center",
                    color="white" if P[i, j] > 0.55 else NEGRO, fontsize=10,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels(mk["transicion"].columns)
    ax.set_yticks(range(3)); ax.set_yticklabels(mk["transicion"].index)
    ax.set_xlabel("Estado dentro de 3 horas"); ax.set_ylabel("Estado actual")
    ax.set_title("Matriz de transicion empirica")
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cb.set_label("Probabilidad de transicion", fontsize=8.5)

    ax = axs[1]
    estados = list(mk["transicion"].index)
    x = np.arange(len(estados))
    # Comparacion correcta: la probabilidad incondicional de tormenta (un solo
    # numero) contra la probabilidad condicionada al estado presente.
    marginal = float(mk["empirica"]["tormenta"])
    barras = ax.bar(x, P[:, 2], 0.55, color=[COLOR_ESTADO[e] for e in estados],
                    alpha=0.9, label="P(tormenta | estado actual)")
    ax.axhline(marginal, color=NEGRO, ls="--", lw=1.6,
               label=f"P(tormenta) marginal = {marginal:.4f}")
    for b, p_cond in zip(barras, P[:, 2]):
        ax.text(b.get_x() + b.get_width() / 2, p_cond * 1.15,
                f"{p_cond:.3f}\n({p_cond/marginal:.0f}x)" if p_cond > marginal
                else f"{p_cond:.3f}\n({p_cond/marginal:.2f}x)",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(estados)
    ax.set_yscale("log")
    ax.set_ylim(P[:, 2].min() * 0.25, P[:, 2].max() * 9)
    ax.set_ylabel("P(tormenta dentro de 3 h), escala log")
    ax.set_xlabel("Estado actual")
    ind = mk["independencia"]
    ax.set_title("Saber el presente cambia el futuro\n"
                 f"chi2 = {ind['chi2']:.0f} (gl {ind['grados_libertad']}), "
                 f"V de Cramer = {ind['V_de_Cramer']:.3f}", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper left")

    ax = axs[2]
    horas = mk["horas_medias"]
    barras = ax.bar(estados, horas.to_numpy(),
                    color=[COLOR_ESTADO[e] for e in estados], alpha=0.85)
    for b, h in zip(barras, horas.to_numpy()):
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f} h", ha="center",
                va="bottom", fontsize=9)
    ax.set_ylabel("Permanencia media (horas)")
    ax.set_xlabel("Estado")
    ax.set_title("Duracion tipica de cada regimen")
    return fig
