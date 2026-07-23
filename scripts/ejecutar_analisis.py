#!/usr/bin/env python3
"""Ejecuta el analisis completo, genera las figuras y serializa los resultados.

Este script es la fuente unica de verdad del proyecto. El informe LaTeX no
contiene un solo numero escrito a mano: lee `resultados/resultados.json` y
`resultados/*.tex`. Si el analisis cambia, el informe cambia solo, y la
inconsistencia entre notebook, informe y exposicion -- que la consigna penaliza
hasta con 4 puntos sobre 20 -- se vuelve imposible por construccion.

Uso:  python scripts/ejecutar_analisis.py [--rapido]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kp_mcc002 import SEMILLA, analisis, figuras, viz  # noqa: E402

DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = RAIZ / "figures"
DIR_TABLAS = DIR_RESULTADOS / "tablas"


class CodificadorJSON(json.JSONEncoder):
    """Serializa los objetos del proyecto a JSON de forma legible."""

    def default(self, o):
        import numpy as _np
        if isinstance(o, (_np.integer,)):
            return int(o)
        if isinstance(o, (_np.floating,)):
            return float(o)
        if isinstance(o, (_np.bool_,)):
            return bool(o)
        if isinstance(o, _np.ndarray):
            return o.tolist()
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="records")
        if isinstance(o, pd.Series):
            return o.to_dict()
        if hasattr(o, "como_dict"):
            return o.como_dict()
        if hasattr(o, "__dict__") and type(o).__name__ in {
                "ResultadoPrueba", "Intervalo", "Beta", "ResultadoOLS", "AjusteMLE",
                "AjusteDiscretizado"}:
            d = {k: v for k, v in vars(o).items()
                 if k not in {"modelo", "distribucion", "tabla_celdas"}}
            if type(o).__name__ == "Beta":
                d.update({"media": o.media, "moda_MAP": o.moda,
                          "ic": list(o.intervalo_colas_iguales()),
                          "hdi": list(o.hdi())})
            if type(o).__name__ == "Intervalo":
                d["amplitud"] = o.amplitud
            if type(o).__name__ == "ResultadoOLS":
                d = {"n": o.n, "r2": o.r2, "r2_ajustado": o.r2_ajustado,
                     "rezagos_hac": o.rezagos_hac,
                     "tabla": o.tabla.to_dict(orient="records"),
                     "vif": o.vif.to_dict(orient="records")}
            return d
        return str(o)


def versiones_del_entorno() -> dict:
    """Version de Python y de cada dependencia que puede mover un resultado."""
    import importlib.metadata as md
    paquetes = ["numpy", "scipy", "pandas", "matplotlib", "seaborn",
                "statsmodels", "scikit-learn"]
    versiones = {"python": sys.version.split()[0], "plataforma": sys.platform}
    for nombre in paquetes:
        try:
            versiones[nombre] = md.version(nombre)
        except Exception:
            versiones[nombre] = "no instalado"
    return versiones


def guardar_tabla(df: pd.DataFrame, nombre: str, formato: dict | None = None) -> None:
    """Guarda una tabla en CSV y en LaTeX listo para incluir en el informe."""
    DIR_TABLAS.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIR_TABLAS / f"{nombre}.csv", index=False)
    latex = df.to_latex(index=False, escape=True, float_format="%.4f",
                        column_format="l" + "r" * (df.shape[1] - 1))
    (DIR_TABLAS / f"{nombre}.tex").write_text(latex, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rapido", action="store_true",
                        help="menos repeticiones de bootstrap y MCMC (SOLO desarrollo)")
    parser.add_argument("--salida", default=None,
                        help="carpeta de salida alternativa (obligatoria con --rapido)")
    args = parser.parse_args()

    # El informe lee de resultados/. Si una corrida de desarrollo pudiera
    # escribir ahi, el PDF terminaria citando cifras calculadas con un quinto
    # del bootstrap sin que nadie lo note. La unica forma de evitarlo de manera
    # fiable es prohibirlo por codigo, no por disciplina.
    global DIR_RESULTADOS, DIR_TABLAS, DIR_FIGURAS
    if args.rapido:
        destino = Path(args.salida) if args.salida else RAIZ / "resultados_borrador"
        if destino.resolve() == (RAIZ / "resultados").resolve():
            print("[X] --rapido no puede escribir en resultados/: esa carpeta alimenta "
                  "el informe.\n    Use --salida o ejecute sin --rapido.", file=sys.stderr)
            return 2
        DIR_RESULTADOS = destino
        DIR_TABLAS = DIR_RESULTADOS / "tablas"
        DIR_FIGURAS = RAIZ / "figures_borrador"
        print(f"[!] MODO RAPIDO -- resultados de desarrollo en {destino.name}/, "
              "no aptos para el informe")

    B = 800 if args.rapido else 4000
    B_KS = 100 if args.rapido else 400
    N_MCMC = 8000 if args.rapido else 30000

    np.random.seed(SEMILLA)
    viz.aplicar_estilo()
    DIR_RESULTADOS.mkdir(exist_ok=True)
    DIR_FIGURAS.mkdir(exist_ok=True)
    t0 = time.time()

    def paso(msg):
        print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

    paso("cargando datasets")
    d = analisis.cargar(RAIZ / "data")
    tri, dia, prev, fases = d["trihorario"], d["diario"], d["ciclo_previo"], d["fases"]

    paso("bloque 0: descriptivos")
    desc = analisis.bloque_descriptivos(tri, dia)

    paso("bloque 1: pregunta central (maximo vs minimo solar)")
    central = analisis.bloque_pregunta_central(tri, dia, semilla=SEMILLA)

    paso("bloque 2: ajustes parametricos de la cola de tormenta")
    ajustes = analisis.bloque_ajustes(tri, semilla=SEMILLA, B_ks=B_KS)

    paso("bloque 3: proporciones anuales e intervalos de confianza")
    prop = analisis.bloque_proporciones(tri, semilla=SEMILLA, B=B)

    paso("bloque 4: estacionalidad")
    est = analisis.bloque_estacionalidad(tri, semilla=SEMILLA)

    paso("bloque 5: regresion multiple")
    reg = analisis.bloque_regresion(dia, semilla=SEMILLA)

    paso("bloque 6: cadena de Markov")
    mk = analisis.bloque_markov(tri)

    paso("bloque 7: analisis bayesiano conjugado")
    bay = analisis.bloque_bayes(tri, prev, prop, semilla=SEMILLA)

    paso("bloque 8: Metropolis-Hastings (validacion)")
    val = analisis.validar_mh_contra_conjugada(semilla=SEMILLA)
    paso("bloque 8: Metropolis-Hastings (posterior de la Gamma)")
    mcmc = analisis.bloque_mh(tri, n_iter=N_MCMC, n_calentamiento=N_MCMC // 3,
                              semilla=SEMILLA)

    # ------------------------------------------------------------------
    paso("generando figuras")
    figs = {
        "fig01_panorama": figuras.fig01_panorama(dia, fases),
        "fig02_distribucion_anual": figuras.fig02_distribucion_anual(tri, desc["por_anio"]),
        "fig03_condicional": figuras.fig03_condicional(tri, central),
        "fig04_cola_tormenta": figuras.fig04_cola_tormenta(ajustes),
        "fig05_proporciones": figuras.fig05_proporciones(prop),
        "fig06_solar": figuras.fig06_solar(dia, reg),
        "fig07_diagnosticos": figuras.fig07_diagnosticos(
            reg["modelo_fisico"]["ols"],
            "Diagnostico del modelo OLS: Kp maximo ~ SN + F10.7 (rezago 2 d) + estacion"),
        "fig08_bayes": figuras.fig08_bayes(bay),
        "fig09_mcmc": figuras.fig09_mcmc(mcmc, val),
        "fig10_markov": figuras.fig10_markov(mk),
    }
    for nombre, fig in figs.items():
        viz.guardar(fig, nombre)
        print(f"          {nombre}.png / .pdf")
    import matplotlib.pyplot as plt
    plt.close("all")

    # ------------------------------------------------------------------
    paso("guardando tablas")
    guardar_tabla(desc["por_anio"], "descriptivos_por_anio")
    guardar_tabla(desc["por_fase"], "descriptivos_por_fase")
    guardar_tabla(ajustes["tabla"], "ajustes_continuos")
    guardar_tabla(ajustes["tabla_discretizada"], "ajustes_discretizados")
    guardar_tabla(prop["tabla"], "proporciones_anuales")
    guardar_tabla(est["por_mes"], "estacionalidad_mensual")
    guardar_tabla(reg["modelo_fisico"]["ols"].tabla, "ols_coeficientes")
    guardar_tabla(reg["modelo_mes_categorico"]["ols"].tabla, "ols_mes_categorico")
    guardar_tabla(reg["modelo_fisico"]["ols"].vif, "ols_vif")
    guardar_tabla(reg["modelo_fisico"]["supuestos"], "ols_supuestos")
    guardar_tabla(reg["con_persistencia"]["ols"].tabla, "ols_persistencia_coeficientes")
    guardar_tabla(reg["curva_rezagos"], "curva_rezagos")
    guardar_tabla(bay["sensibilidad_n_completo"], "bayes_sensibilidad_n_completo")
    guardar_tabla(bay["sensibilidad_n_efectivo"], "bayes_sensibilidad_n_efectivo")
    guardar_tabla(bay["por_anio"], "bayes_por_anio")
    guardar_tabla(mcmc["resumen_natural"], "mcmc_resumen")
    guardar_tabla(mcmc["resumen_verosimilitud_continua"], "mcmc_resumen_continua")
    guardar_tabla(bay["barrido_peso_prior"], "bayes_barrido_peso_prior")
    guardar_tabla(pd.DataFrame([
        reg["modelo_fisico"]["prueba_conjunta_solar"],
        reg["modelo_fisico"]["prueba_conjunta_estacional"],
        reg["modelo_fisico"]["prueba_conjunta_anual"],
        reg["modelo_fisico"]["prueba_conjunta_semianual"],
        reg["con_persistencia"]["prueba_conjunta_persistencia"],
        reg["con_persistencia"]["prueba_conjunta_bartels"],
    ]).assign(variables=lambda d: d["variables"].apply(", ".join)),
        "pruebas_conjuntas")
    guardar_tabla(mk["transicion"].reset_index(), "markov_transicion")
    cv_comparada = pd.concat(
        [reg["modelo_fisico"]["cv_resumen"].assign(modelo="solo indices solares"),
         reg["con_persistencia"]["cv_resumen"].assign(modelo="con persistencia")],
        ignore_index=True)
    guardar_tabla(cv_comparada[["modelo"] + [c for c in cv_comparada.columns
                                             if c != "modelo"]], "validacion_cruzada")

    # ------------------------------------------------------------------
    paso("serializando resultados a JSON")
    salida = {
        "metadatos": {
            "semilla": SEMILLA,
            "modo_rapido": args.rapido,
            "repeticiones_bootstrap": B,
            "repeticiones_ks_bootstrap": B_KS,
            "iteraciones_mcmc_por_cadena": N_MCMC,
            "segundos_de_ejecucion": round(time.time() - t0, 1),
            # Se registran todas las dependencias que influyen en los numeros,
            # no solo las obvias: statsmodels calcula el OLS y los errores HAC,
            # y scikit-learn hace las particiones de validacion cruzada.
            "versiones": versiones_del_entorno(),
        },
        "descriptivos": {k: v for k, v in desc.items()},
        "pregunta_central": central,
        "ajustes": {k: v for k, v in ajustes.items()
                    if k not in {"datos", "datos_brutos", "ajustes", "ajustes_discretizados"}},
        "proporciones": prop,
        "estacionalidad": est,
        "regresion": {
            "rezago_optimo": reg["rezago_optimo"], "rezago_fisico": reg["rezago_fisico"],
            "curva_rezagos": reg["curva_rezagos"],
            "modelo_solar": {"ols": reg["modelo_fisico"]["ols"],
                             "supuestos": reg["modelo_fisico"]["supuestos"],
                             "cv": reg["modelo_fisico"]["cv_resumen"]},
            "modelo_persistencia": {"ols": reg["con_persistencia"]["ols"],
                                    "supuestos": reg["con_persistencia"]["supuestos"],
                                    "cv": reg["con_persistencia"]["cv_resumen"]},
        },
        "pruebas_conjuntas": {
            "solar": reg["modelo_fisico"]["prueba_conjunta_solar"],
            "estacional": reg["modelo_fisico"]["prueba_conjunta_estacional"],
            "estacional_anual": reg["modelo_fisico"]["prueba_conjunta_anual"],
            "estacional_semianual": reg["modelo_fisico"]["prueba_conjunta_semianual"],
            "mes_categorico": reg["modelo_mes_categorico"]["comparacion"],
            "persistencia": reg["con_persistencia"]["prueba_conjunta_persistencia"],
            "bartels": reg["con_persistencia"]["prueba_conjunta_bartels"],
        },
        "markov": {k: v for k, v in mk.items()},
        "bayes": {k: v for k, v in bay.items() if k != "priors"},
        "bayes_priors": {k: {"alfa": v.alfa, "beta": v.beta, "media": v.media,
                             "tamano_equivalente": v.tamano_equivalente}
                         for k, v in bay["priors"].items()},
        "mcmc": {k: v for k, v in mcmc.items()
                 if k not in {"cadenas", "cadenas_naturales", "y", "predictiva"}},
        "mcmc_validacion": {k: v for k, v in val.items()
                            if k not in {"muestras", "posterior_analitica"}},
    }
    (DIR_RESULTADOS / "resultados.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False, cls=CodificadorJSON) + "\n",
        encoding="utf-8")

    escribir_macros_latex(salida, central, prop, bay, mcmc, val, reg, mk, ajustes, desc)
    paso(f"listo. Resultados en {DIR_RESULTADOS}")
    return 0


def escribir_macros_latex(salida, central, prop, bay, mcmc, val, reg, mk, ajustes, desc):
    """Genera `resultados/macros.tex` con cada cifra que cita el informe.

    Asi el PDF nunca contiene un numero tecleado a mano: se escribe \\NCentralD
    y LaTeX inserta el valor que produjo esta ejecucion.
    """
    def fmt(x, dec=3):
        return f"{x:.{dec}f}"

    def _cv(tabla, esquema, columna):
        fila = tabla.loc[tabla["esquema"].str.startswith(esquema.split(" (")[0]), columna]
        return float(fila.iloc[0])

    def mcmc_barrido_map(bay, m):
        b = bay["barrido_peso_prior"]
        return float(b.loc[b["m"] == m, "MAP_posterior"].iloc[0])

    g = prop["global"]
    ols = reg["modelo_fisico"]["ols"]
    ols_p = reg["con_persistencia"]["ols"]
    cv = reg["modelo_fisico"]["cv_resumen"]
    comp = bay["comparacion_fases"]
    mres = mcmc["resumen_natural"]

    macros = {
        # datos
        "NTrihorario": f"{salida['descriptivos']['autocorrelacion_Kp']['n']:,}".replace(",", "\\,"),
        "NDiario": str(int(salida["descriptivos"]["global_Kp_max_diario"]["n"])),
        "NTormentas": str(int(g["x"])),
        "TasaTormentaGlobal": fmt(g["proporcion"] * 100, 3),
        "TauKp": fmt(desc["autocorrelacion_Kp"]["tau_integrado"], 1),
        "NEfectivoKp": f"{desc['autocorrelacion_Kp']['n_efectivo']:.0f}",
        "TauTormenta": fmt(desc["autocorrelacion_tormenta"]["tau_integrado"], 2),
        "NEfectivoTormenta": f"{g['n_efectivo']:.0f}",
        "RhoUnoKp": fmt(desc["autocorrelacion_Kp"]["rho_lag1"], 3),
        # pregunta central
        "MediaMaximo": fmt(central["media_maximo"], 3),
        "MediaMinimo": fmt(central["media_minimo"], 3),
        "DiferenciaMedias": fmt(central["media_maximo"] - central["media_minimo"], 3),
        "DCohen": fmt(central["d_cohen"], 3),
        "RBiserial": fmt(central["mann_whitney"].tamano_efecto, 3),
        "ProbSuperioridad": fmt(central["mann_whitney"].extra["prob_superioridad"], 3),
        "PMannWhitney": f"{central['mann_whitney'].p_valor:.1e}",
        "TWelch": fmt(central["welch"].estadistico, 2),
        "TWelchEfectivo": fmt(central["welch_n_efectivo"].estadistico, 2),
        "PWelchEfectivo": f"{central['welch_n_efectivo'].p_valor:.1e}",
        "ICDifInf": fmt(central["ic_diferencia_bloques"].inferior, 3),
        "ICDifSup": fmt(central["ic_diferencia_bloques"].superior, 3),
        "TasaMaximo": fmt(central["tasa_tormenta_maximo"] * 100, 3),
        "TasaMinimo": fmt(central["tasa_tormenta_minimo"] * 100, 3),
        "RazonTasas": fmt(central["tasa_tormenta_maximo"] / central["tasa_tormenta_minimo"], 2),
        "MediaIntermedio": fmt(
            float(desc["por_fase"].set_index("fase").loc["intermedio", "media"]), 3),
        # intervalos
        "WaldInf": fmt(g["wald"].inferior * 100, 3),
        "WaldSup": fmt(g["wald"].superior * 100, 3),
        "WilsonInf": fmt(g["wilson"].inferior * 100, 3),
        "WilsonSup": fmt(g["wilson"].superior * 100, 3),
        "WilsonEffInf": fmt(g["wilson_efectivo"].inferior * 100, 3),
        "WilsonEffSup": fmt(g["wilson_efectivo"].superior * 100, 3),
        "BootIidInf": fmt(g["bootstrap_iid"].inferior * 100, 3),
        "BootIidSup": fmt(g["bootstrap_iid"].superior * 100, 3),
        "BootBloquesInf": fmt(g["bootstrap_bloques"].inferior * 100, 3),
        "BootBloquesSup": fmt(g["bootstrap_bloques"].superior * 100, 3),
        "FactorEnsanchamiento": fmt(g["factor_ensanchamiento"], 2),
        # ajustes
        "NExceso": str(ajustes["n"]),
        "NValoresDistintos": str(ajustes["n_valores_distintos"]),
        "GanadoraContinua": ajustes["ganadora"],
        "GanadoraDiscreta": ajustes["ganadora_discretizada"],
        "KSPBootstrap": fmt(float(ajustes["tabla"].loc[0, "KS_p_bootstrap"]), 4),
        "ChiCuadradoP": f"{float(ajustes['tabla_discretizada'].loc[0, 'chi2_p']):.1e}",
        # regresion
        "OLSR": fmt(ols.r2, 4),
        "OLSRPersistencia": fmt(ols_p.r2, 4),
        "OLSN": str(ols.n),
        "NMaximoObs": f"{central['n_maximo']:,}".replace(",", "\\,"),
        "NMinimoObs": f"{central['n_minimo']:,}".replace(",", "\\,"),
        "RezagosHAC": str(ols.rezagos_hac),
        "RezagoOptimo": str(reg["rezago_optimo"]),
        "RazonSEMaxima": fmt(float(ols.tabla["razon_SE"].max()), 2),
        "VIFMaximo": fmt(float(ols.vif["VIF"].max()), 2),
        "RMSEKFold": fmt(_cv(cv, "K-fold aleatorio", "RMSE_media"), 3),
        "RMSETemporal": fmt(_cv(cv, "TimeSeriesSplit", "RMSE_media"), 3),
        "RdosKFold": fmt(_cv(cv, "K-fold aleatorio", "R2_fuera_de_muestra_media"), 3),
        "RdosTemporal": fmt(_cv(cv, "TimeSeriesSplit", "R2_fuera_de_muestra_media"), 3),
        "RdosTemporalPersistencia": fmt(
            _cv(reg["con_persistencia"]["cv_resumen"], "TimeSeriesSplit",
                "R2_fuera_de_muestra_media"), 3),
        "BreuschPaganP": f"{float(reg['modelo_fisico']['supuestos'].loc[0, 'p_valor']):.1e}",
        "DurbinWatson": fmt(float(reg["modelo_fisico"]["supuestos"].loc[3, "estadistico"]), 3),
        # markov
        "PTormentaTormenta": fmt(float(mk["transicion"].loc["tormenta", "tormenta"]), 3),
        "PTormentaCalma": fmt(float(mk["transicion"].loc["calma", "tormenta"]), 4),
        "RazonMarkov": fmt(float(mk["transicion"].loc["tormenta", "tormenta"]
                                 / mk["transicion"].loc["calma", "tormenta"]), 0),
        "HorasTormenta": fmt(float(mk["horas_medias"]["tormenta"]), 1),
        "HorasCalma": fmt(float(mk["horas_medias"]["calma"]), 1),
        "ChiMarkov": f"{mk['independencia']['chi2']:.0f}",
        "VCramer": fmt(mk["independencia"]["V_de_Cramer"], 3),
        # bayes
        "TasaCicloPrevio": fmt(bay["tasa_ciclo_previo"] * 100, 3),
        "PesoPriorInformativo": f"{analisis.PESO_PRIOR_INFORMATIVO:.0f}",
        "MAPRef": fmt(bay["posterior_referencia"].moda * 100, 3),
        "MAPEff": fmt(bay["posterior_efectiva"].moda * 100, 3),
        "CredibleRefInf": fmt(bay["posterior_referencia"].intervalo_colas_iguales()[0] * 100, 3),
        "CredibleRefSup": fmt(bay["posterior_referencia"].intervalo_colas_iguales()[1] * 100, 3),
        "CredibleEffInf": fmt(bay["posterior_efectiva"].intervalo_colas_iguales()[0] * 100, 3),
        "CredibleEffSup": fmt(bay["posterior_efectiva"].intervalo_colas_iguales()[1] * 100, 3),
        "MAPMaximo": fmt(bay["posterior_maximo"].moda * 100, 3),
        "MAPMinimo": fmt(bay["posterior_minimo"].moda * 100, 3),
        "ProbMaxMayorMin": fmt(comp["P(p_a > p_b)"], 4),
        "RazonBayes": fmt(comp["razon_mediana"], 2),
        "RazonBayesInf": fmt(comp["razon_ic95"][0], 2),
        "RazonBayesSup": fmt(comp["razon_ic95"][1], 2),
        "ProbSupereDos": fmt(bay["P_tasa_supera_2pct"], 4),
        "AmplitudSensibilidadCompleta": fmt(
            float(bay["sensibilidad_n_completo"]["MAP_post"].max()
                  - bay["sensibilidad_n_completo"]["MAP_post"].min()) * 100, 4),
        "AmplitudSensibilidadEfectiva": fmt(
            float(bay["sensibilidad_n_efectivo"]["MAP_post"].max()
                  - bay["sensibilidad_n_efectivo"]["MAP_post"].min()) * 100, 4),
        # mcmc
        "MCMCAlfa": fmt(float(mres.loc[0, "media"]), 3),
        "MCMCAlfaInf": fmt(float(mres.loc[0, "ic_inf"]), 3),
        "MCMCAlfaSup": fmt(float(mres.loc[0, "ic_sup"]), 3),
        "MCMCTheta": fmt(float(mres.loc[1, "media"]), 3),
        "MCMCThetaInf": fmt(float(mres.loc[1, "ic_inf"]), 3),
        "MCMCThetaSup": fmt(float(mres.loc[1, "ic_sup"]), 3),
        "MCMCRhat": fmt(float(mres["R_hat"].max()), 4),
        "MCMCESS": f"{float(mres['ESS'].min()):.0f}",
        "MCMCAceptacion": fmt(float(np.mean(mcmc["tasas_aceptacion"])), 3),
        "MCMCMAPAlfa": fmt(float(mcmc["MAP_natural"][0]), 3),
        "MCMCMAPTheta": fmt(float(mcmc["MAP_natural"][1]), 3),
        "MLEAlfa": fmt(float(mcmc["MLE"][0]), 3),
        "MLETheta": fmt(float(mcmc["MLE"][1]), 3),
        "ValidacionError": f"{val['error_relativo_media']:.1e}",
        "ValidacionKS": fmt(val["ks_contra_analitica"], 3),
        "ValidacionMediaMH": fmt(val["media_mh"], 4),
        "ValidacionMediaAnalitica": fmt(val["media_analitica"], 4),
        # --- cifras incorporadas tras la revision adversarial ---
        "TauMaximo": fmt(central["welch_n_efectivo"].extra["tau_x"], 1),
        "TauMinimo": fmt(central["welch_n_efectivo"].extra["tau_y"], 1),
        "TramosMaximo": str(len(central["tramos_contiguos"]["maximo"])),
        "TramosMinimo": str(len(central["tramos_contiguos"]["minimo"])),
        "HorasMemoriaKp": fmt(desc["autocorrelacion_Kp"]["horas_de_memoria"], 0),
        "ProbEstrictaMayor": fmt(central["probabilidades_de_orden"]["P(X>Y)"], 3),
        "ProbEmpate": fmt(central["probabilidades_de_orden"]["P(X=Y)"], 3),
        "DominanciaComun": fmt(central["probabilidades_de_orden"]["dominancia_comun"], 3),
        "FConjuntaSolar": fmt(reg["modelo_fisico"]["prueba_conjunta_solar"]["estadistico_F"], 2),
        "PConjuntaSolar": f"{reg['modelo_fisico']['prueba_conjunta_solar']['p_valor']:.1e}",
        "FConjuntaEstacional": fmt(
            reg["modelo_fisico"]["prueba_conjunta_estacional"]["estadistico_F"], 2),
        "PConjuntaEstacional": fmt(
            reg["modelo_fisico"]["prueba_conjunta_estacional"]["p_valor"], 3),
        "FConjuntaAnual": fmt(
            reg["modelo_fisico"]["prueba_conjunta_anual"]["estadistico_F"], 2),
        "PConjuntaAnual": fmt(
            reg["modelo_fisico"]["prueba_conjunta_anual"]["p_valor"], 3),
        "FConjuntaSemianual": fmt(
            reg["modelo_fisico"]["prueba_conjunta_semianual"]["estadistico_F"], 2),
        "PConjuntaSemianual": f"{reg['modelo_fisico']['prueba_conjunta_semianual']['p_valor']:.1e}",
        "OLSRMesCategorico": fmt(
            reg["modelo_mes_categorico"]["comparacion"]["R2_mes_categorico"], 4),
        "ParametrosMesCategorico": str(
            reg["modelo_mes_categorico"]["comparacion"]["parametros_mes_categorico"]),
        "PConjuntaBartels": fmt(
            reg["con_persistencia"]["prueba_conjunta_bartels"]["p_valor"], 3),
        "PlanitudRezagos": fmt(reg["planitud_curva_rezagos"], 4),
        "RMSEBaselineMedia": fmt(_cv(cv, "TimeSeriesSplit (gap=14)",
                                     "RMSE_media_entrenamiento_media"), 3),
        "RMSEBaselinePersistencia": fmt(_cv(cv, "TimeSeriesSplit (gap=14)",
                                            "RMSE_persistencia_media"), 3),
        "MCMCAlfaContinua": fmt(
            float(mcmc["resumen_verosimilitud_continua"].loc[0, "media"]), 3),
        "MLEContinuoAlfa": fmt(float(mcmc["MLE_continuo"][0]), 3),
        "BarridoMPesado": fmt(
            float(mcmc_barrido_map(bay, 5000)) * 100, 3),
        "BarridoMTotal": fmt(
            float(mcmc_barrido_map(bay, int(bay["n_ciclo_previo"]))) * 100, 3),
    }

    # Los nombres de macro de LaTeX solo admiten letras: un digito rompe la
    # compilacion con un error oscuro. Se verifica aqui para que el fallo salte
    # al generar y no al compilar.
    invalidas = [k for k in macros if not k.isalpha()]
    if invalidas:
        raise ValueError(f"Nombres de macro invalidos para LaTeX (solo letras): {invalidas}")

    lineas = ["% Generado por scripts/ejecutar_analisis.py -- NO EDITAR A MANO.",
              "% Cada macro contiene una cifra producida por el analisis.", ""]
    for clave, valor in macros.items():
        lineas.append(f"\\newcommand{{\\{clave}}}{{{valor}}}")
    (DIR_RESULTADOS / "macros.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"          macros.tex con {len(macros)} cifras")


if __name__ == "__main__":
    raise SystemExit(main())
