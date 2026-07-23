"""Orquestacion del analisis completo.

Cada funcion `bloque_*` responde una pregunta del enunciado y devuelve un
diccionario con todo lo necesario para el informe. La separacion en bloques
sigue la secuencia del curso que pide la consigna:

    problema real -> marco teorico -> solucion algoritmica -> evaluacion critica

`ejecutar_todo` los encadena y devuelve un unico diccionario de resultados, que
el script `scripts/ejecutar_analisis.py` guarda en JSON. El informe LaTeX lee
ese JSON: ningun numero del PDF se escribe a mano, de modo que es imposible que
el informe y el notebook se contradigan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import SEMILLA, bayes, ciclo, datos, frecuentista as fr, markov, mh, regresion

# Correccion de continuidad para el exceso de Kp sobre el umbral de tormenta.
# Kp esta discretizado en pasos de 1/3, asi que un Kp observado de 5.000
# representa en realidad el intervalo [5 - 1/6, 5 + 1/6). Sumar medio paso
# lleva el exceso al centro de su celda y evita el cero exacto, que la Gamma y
# la Lognormal no admiten. La alternativa del proyecto original (sumar 0.005)
# es arbitraria; esta tiene una justificacion.
MEDIO_PASO = datos.PASO_KP / 2

# Peso del prior informativo, en observaciones equivalentes. Ver la discusion
# en bayes.prior_informativo: 500 intervalos de 3 h equivalen a unos dos meses
# de observacion, un compromiso entre "el ciclo previo no dice nada" y "el
# ciclo previo es identico al actual".
PESO_PRIOR_INFORMATIVO = 500.0


# ---------------------------------------------------------------------------

def cargar(dir_datos) -> dict:
    """Carga los datasets construidos por scripts/construir_dataset.py."""
    from pathlib import Path
    d = Path(dir_datos)
    tri = pd.read_csv(d / "dataset_principal.csv", parse_dates=["instante", "fecha"])
    dia = pd.read_csv(d / "dataset_diario.csv", parse_dates=["fecha"])
    prev = pd.read_csv(d / "dataset_ciclo_previo.csv", parse_dates=["instante", "fecha"])
    fases = pd.read_csv(d / "fases_ciclo.csv", parse_dates=["mes_fecha"])
    return {"trihorario": tri, "diario": dia, "ciclo_previo": prev, "fases": fases}


# ---------------------------------------------------------------------------
# Bloque 0: descriptivos
# ---------------------------------------------------------------------------

def bloque_descriptivos(tri: pd.DataFrame, dia: pd.DataFrame) -> dict:
    """Estadistica descriptiva global, por anio y por fase del ciclo."""
    por_anio = []
    for anio, sub in tri.groupby("anio"):
        fila = {"anio": int(anio)}
        fila.update(fr.resumen(sub["Kp"]))
        fila["n_tormentas"] = int(sub["tormenta"].sum())
        fila["tasa_tormenta"] = float(sub["tormenta"].mean())
        fila["SN_medio"] = float(dia.loc[dia["anio"] == anio, "SN"].mean())
        por_anio.append(fila)

    return {
        "global_Kp": fr.resumen(tri["Kp"]),
        "global_Kp_max_diario": fr.resumen(dia["Kp_max"]),
        "por_anio": pd.DataFrame(por_anio),
        "por_fase": fr.resumen_por_grupo(tri, "Kp", "fase"),
        "tabla_frecuencias_Kp": (tri["Kp"].value_counts().sort_index()
                                 .rename_axis("Kp").reset_index(name="frecuencia")),
        "autocorrelacion_Kp": _diagnostico_autocorrelacion(tri["Kp"].to_numpy()),
        "autocorrelacion_tormenta": _diagnostico_autocorrelacion(
            tri["tormenta"].to_numpy().astype(float)),
    }


def _diagnostico_autocorrelacion(x: np.ndarray) -> dict:
    """tau, n efectivo y la senal de alarma de si la ventana se quedo corta."""
    n_eff, diag = fr.n_efectivo(x, devolver_diagnostico=True)
    return {
        "tau_integrado": diag["tau"],
        "n": int(len(x)),
        "n_efectivo": n_eff,
        "rho_lag1": float(fr.autocorrelacion(x, 1)[1]),
        "truncado_por_falta_de_datos": bool(diag["truncado"]),
        "rezago_maximo_explorado": int(diag["rezago_maximo"]),
        "horas_de_memoria": diag["tau"] * 3.0,
    }


# ---------------------------------------------------------------------------
# Bloque 1: pregunta central
# ---------------------------------------------------------------------------

def bloque_pregunta_central(tri: pd.DataFrame, dia: pd.DataFrame, semilla: int = SEMILLA) -> dict:
    """Kp en maximo solar contra Kp en minimo solar.

    Se responde con cuatro instrumentos que miden cosas distintas:
    la prueba de rangos (dominancia estocastica), la t de Welch (diferencia de
    medias), el tamano de efecto (magnitud practica) y el intervalo por bloques
    (la misma diferencia, pero con la incertidumbre correcta).
    """
    # Las posiciones originales viajan con los datos: las fases del ciclo son
    # uniones de tramos separados por anios, y tanto tau como los bloques del
    # bootstrap deben calcularse dentro de cada tramo contiguo.
    idx_max = np.where(tri["fase"].to_numpy() == "maximo")[0]
    idx_min = np.where(tri["fase"].to_numpy() == "minimo")[0]
    kp_max = tri["Kp"].to_numpy()[idx_max]
    kp_min = tri["Kp"].to_numpy()[idx_min]

    mw = fr.prueba_mannwhitney(kp_max, kp_min)
    welch = fr.prueba_welch(kp_max, kp_min)
    welch_eff = fr.prueba_welch(kp_max, kp_min, usar_n_efectivo=True,
                                indices_x=idx_max, indices_y=idx_min)
    ic_dif = fr.ic_bloques_diferencia(kp_max, kp_min, B=3000, semilla=semilla,
                                      indices_x=idx_max, indices_y=idx_min)
    orden = fr.probabilidades_de_orden(kp_max, kp_min, semilla=semilla)
    tramos = {"maximo": [len(t) for t in fr.tramos_contiguos(idx_max)],
              "minimo": [len(t) for t in fr.tramos_contiguos(idx_min)]}

    # Robustez 1: clasificacion por ventanas fisicas en vez de terciles.
    kp_max_f = tri.loc[tri["fase_fisica"] == "maximo", "Kp"].to_numpy()
    kp_min_f = tri.loc[tri["fase_fisica"] == "minimo", "Kp"].to_numpy()
    mw_fisica = fr.prueba_mannwhitney(kp_max_f, kp_min_f)

    # Robustez 2: la severidad diaria (Kp maximo del dia) en vez del trihorario.
    dmax = dia.loc[dia["fase"] == "maximo", "Kp_max"].to_numpy()
    dmin = dia.loc[dia["fase"] == "minimo", "Kp_max"].to_numpy()
    mw_diario = fr.prueba_mannwhitney(dmax, dmin)

    # Distribucion condicional de Kp dada la fase: la segunda mitad de la
    # pregunta central pide describirla, no solo compararla.
    cortes = [0, 1, 2, 3, 4, 5, 6, 9.1]
    etiquetas = ["[0,1)", "[1,2)", "[2,3)", "[3,4)", "[4,5)", "[5,6)", "[6,9]"]
    condicional = (pd.crosstab(pd.cut(tri["Kp"], cortes, labels=etiquetas, right=False),
                               tri["fase"], normalize="columns")
                   .reindex(columns=ciclo.ORDEN_FASES))

    return {
        "n_maximo": int(len(kp_max)), "n_minimo": int(len(kp_min)),
        "media_maximo": float(kp_max.mean()), "media_minimo": float(kp_min.mean()),
        "mediana_maximo": float(np.median(kp_max)), "mediana_minimo": float(np.median(kp_min)),
        "mann_whitney": mw, "welch": welch, "welch_n_efectivo": welch_eff,
        "probabilidades_de_orden": orden,
        "tramos_contiguos": tramos,
        "d_cohen": fr.d_cohen(kp_max, kp_min),
        "g_hedges": fr.g_hedges(kp_max, kp_min),
        "ic_diferencia_bloques": ic_dif,
        "robustez_fase_fisica": mw_fisica,
        "robustez_kp_max_diario": mw_diario,
        "distribucion_condicional": condicional,
        "tasa_tormenta_maximo": float(tri.loc[tri["fase"] == "maximo", "tormenta"].mean()),
        "tasa_tormenta_minimo": float(tri.loc[tri["fase"] == "minimo", "tormenta"].mean()),
    }


# ---------------------------------------------------------------------------
# Bloque 2: ajuste parametrico de la cola de tormenta (pregunta secundaria 1)
# ---------------------------------------------------------------------------

def exceso_tormenta(tri: pd.DataFrame) -> np.ndarray:
    """Exceso de Kp sobre el umbral 5, con correccion de continuidad."""
    kp = tri.loc[tri["Kp"] >= datos.UMBRAL_TORMENTA, "Kp"].to_numpy()
    return kp - datos.UMBRAL_TORMENTA + MEDIO_PASO


def bloque_ajustes(tri: pd.DataFrame, semilla: int = SEMILLA, B_ks: int = 300) -> dict:
    """Que distribucion describe mejor Kp en regimen de tormenta.

    Se hacen dos ajustes deliberadamente, y la diferencia entre ambos es la
    leccion del bloque:

    * **Ingenuo**: `dist.fit()` sobre el exceso con correccion de continuidad,
      que es lo que se hace por defecto. Ordena bien los modelos por AIC, pero
      la prueba de Kolmogorov-Smirnov rechaza los tres. El diagnostico apresurado
      seria "ninguna distribucion sirve".
    * **Censurado por intervalo**: la verosimilitud que corresponde a un dato
      redondeado a multiplos de 1/3. El rechazo desaparece o se atenua, porque
      el problema no estaba en la familia de distribuciones sino en haber
      tratado datos discretos como si fueran continuos.
    """
    y_corr = exceso_tormenta(tri)                       # con correccion de continuidad
    y_bruto = y_corr - MEDIO_PASO                       # exceso tal como se publica
    candidatas = {"Gamma": stats.gamma, "Lognormal": stats.lognorm,
                  "Weibull": stats.weibull_min}

    tabla, ajustes = fr.comparar_ajustes(y_corr, candidatas, floc=0.0, B_ks=B_ks,
                                         semilla=semilla)
    tabla_disc, ajustes_disc = fr.comparar_ajustes_discretizados(y_bruto, candidatas,
                                                                 paso=datos.PASO_KP)
    return {"datos": y_corr, "datos_brutos": y_bruto,
            "tabla": tabla, "ajustes": ajustes,
            "tabla_discretizada": tabla_disc, "ajustes_discretizados": ajustes_disc,
            "n": int(len(y_corr)), "media_exceso": float(y_corr.mean()),
            "n_valores_distintos": int(len(np.unique(y_bruto))),
            "ganadora": str(tabla.loc[0, "distribucion"]),
            "ganadora_discretizada": str(tabla_disc.loc[0, "distribucion"])}


# ---------------------------------------------------------------------------
# Bloque 3: proporcion anual de tormentas (pregunta secundaria 2)
# ---------------------------------------------------------------------------

def bloque_proporciones(tri: pd.DataFrame, semilla: int = SEMILLA, B: int = 3000) -> dict:
    """Proporcion anual de intervalos con tormenta y cuatro intervalos al 95 %.

    Cuatro metodos sobre el mismo dato dejan ver que el intervalo no es una
    propiedad de los datos sino de los supuestos: Wald y Wilson difieren por la
    aproximacion normal, y las versiones con n efectivo difieren de las
    ingenuas por la autocorrelacion.
    """
    filas = []
    for anio, sub in tri.groupby("anio"):
        x = sub["tormenta"].to_numpy().astype(float)
        exitos, n = int(x.sum()), int(len(x))
        n_eff = fr.n_efectivo(x)
        w = fr.ic_wilson(exitos, n)
        w_eff = fr.ic_wilson(exitos, n, n_eff=n_eff)
        b_iid = fr.bootstrap_iid(x, np.mean, B=B, semilla=semilla + int(anio))
        b_blq = fr.bootstrap_bloques(x, np.mean, B=B, semilla=semilla + int(anio))
        filas.append({
            "anio": int(anio), "n": n, "n_efectivo": n_eff, "x": exitos,
            "proporcion": exitos / n,
            "wilson_inf": w.inferior, "wilson_sup": w.superior,
            "wilson_eff_inf": w_eff.inferior, "wilson_eff_sup": w_eff.superior,
            "boot_iid_inf": b_iid.inferior, "boot_iid_sup": b_iid.superior,
            "boot_bloques_inf": b_blq.inferior, "boot_bloques_sup": b_blq.superior,
            "amplitud_wilson": w.amplitud, "amplitud_wilson_eff": w_eff.amplitud,
            "amplitud_boot_iid": b_iid.amplitud, "amplitud_boot_bloques": b_blq.amplitud,
        })
    tabla = pd.DataFrame(filas)

    x_total = tri["tormenta"].to_numpy().astype(float)
    n_eff_total = fr.n_efectivo(x_total)
    global_ = {
        "n": int(len(x_total)), "x": int(x_total.sum()),
        "proporcion": float(x_total.mean()),
        "n_efectivo": n_eff_total,
        "wald": fr.ic_wald(int(x_total.sum()), len(x_total)),
        "wilson": fr.ic_wilson(int(x_total.sum()), len(x_total)),
        "wilson_efectivo": fr.ic_wilson(int(x_total.sum()), len(x_total), n_eff=n_eff_total),
        "bootstrap_iid": fr.bootstrap_iid(x_total, np.mean, B=B, semilla=semilla),
        "bootstrap_bloques": fr.bootstrap_bloques(x_total, np.mean, B=B, semilla=semilla),
    }
    global_["factor_ensanchamiento"] = (global_["bootstrap_bloques"].amplitud
                                        / global_["bootstrap_iid"].amplitud)
    return {"tabla": tabla, "global": global_}


# ---------------------------------------------------------------------------
# Bloque 4: estacionalidad (pregunta secundaria 3)
# ---------------------------------------------------------------------------

def bloque_estacionalidad(tri: pd.DataFrame, semilla: int = SEMILLA) -> dict:
    """Verano boreal (jun-ago) contra invierno boreal (dic-feb).

    Hay un motivo fisico para esperar diferencia y no es el verano en si: el
    efecto Russell-McPherron predice maxima eficiencia de acoplamiento con el
    viento solar cerca de los equinoccios, por la geometria entre el campo
    interplanetario y el eje dipolar terrestre. Por eso agregamos la
    comparacion equinoccios contra solsticios, que es la hipotesis con
    mecanismo detras.
    """
    verano = tri.loc[tri["mes"].isin([6, 7, 8]), "Kp"].to_numpy()
    invierno = tri.loc[tri["mes"].isin([12, 1, 2]), "Kp"].to_numpy()
    equinoccio = tri.loc[tri["mes"].isin([3, 4, 9, 10]), "Kp"].to_numpy()
    solsticio = tri.loc[tri["mes"].isin([6, 7, 12, 1]), "Kp"].to_numpy()

    por_mes = (tri.groupby("mes")
               .agg(Kp_medio=("Kp", "mean"), Kp_mediana=("Kp", "median"),
                    tasa_tormenta=("tormenta", "mean"), n=("Kp", "size"))
               .reset_index())

    return {
        "verano_vs_invierno": {
            "mann_whitney": fr.prueba_mannwhitney(verano, invierno),
            "welch": fr.prueba_welch(verano, invierno),
            "welch_n_efectivo": fr.prueba_welch(verano, invierno, usar_n_efectivo=True),
            "d_cohen": fr.d_cohen(verano, invierno),
            "ic_diferencia_bloques": fr.ic_bloques_diferencia(verano, invierno, B=3000,
                                                              semilla=semilla),
            "media_verano": float(verano.mean()), "media_invierno": float(invierno.mean()),
        },
        "equinoccio_vs_solsticio": {
            "mann_whitney": fr.prueba_mannwhitney(equinoccio, solsticio),
            "d_cohen": fr.d_cohen(equinoccio, solsticio),
            "ic_diferencia_bloques": fr.ic_bloques_diferencia(equinoccio, solsticio, B=3000,
                                                              semilla=semilla + 1),
            "media_equinoccio": float(equinoccio.mean()),
            "media_solsticio": float(solsticio.mean()),
        },
        "por_mes": por_mes,
    }


# ---------------------------------------------------------------------------
# Bloque 5: regresion (pregunta secundaria 4)
# ---------------------------------------------------------------------------

REZAGO_FISICO = 2  # dias: tiempo tipico de transito Sol-Tierra de una eyeccion coronal


def bloque_regresion(dia: pd.DataFrame, semilla: int = SEMILLA) -> dict:
    """Prediccion de Kp a partir de indices solares rezagados."""
    # Los rezagos se construyen con la funcion que valida la continuidad del
    # calendario. Hacer `.shift(k)` a mano sobre un panel con huecos mezclaria
    # distancias temporales en silencio, y ese es justo el tipo de error que no
    # levanta ninguna excepcion pero cambia las conclusiones.
    df = datos.agregar_columnas_rezagadas(
        dia, list(range(0, 31)), variables=("SN", "F10_7adj_limpio", "Kp_max"))

    curva = regresion.curva_correlacion_rezagos(
        dia, "Kp_max", ("SN", "F10_7adj_limpio"), range(0, 31))
    rezago_optimo = int(curva.loc[curva["corr_SN"].idxmax(), "rezago_dias"])
    # La curva es casi plana entre 0 y 3 dias: los datos NO resuelven el rezago.
    # Se mide la planitud para poder decirlo con un numero en vez de a ojo.
    corr_cerca = curva.loc[curva["rezago_dias"] <= 3, "corr_SN"]
    planitud = float(corr_cerca.max() - corr_cerca.min())

    def _renombrar(k):
        return {f"SN_rez{k}": f"SN_rez{k}", f"F10_7adj_limpio_rez{k}": f"F107_rez{k}"}

    resultados = {}
    for etiqueta, k in [("modelo_fisico", REZAGO_FISICO), ("modelo_optimo", rezago_optimo)]:
        d = df.rename(columns=_renombrar(k))
        x = [f"SN_rez{k}", f"F107_rez{k}", "mes_sin", "mes_cos", "semi_sin", "semi_cos"]
        ols = regresion.ajustar_ols(d, "Kp_max", x)
        cv = regresion.validacion_cruzada(d, "Kp_max", x, k=5, semilla=semilla,
                                          gap=14, columna_persistencia="Kp_max_rez1")
        resultados[etiqueta] = {
            "rezago": k, "ols": ols, "variables": x,
            "supuestos": regresion.pruebas_supuestos(ols.modelo, semilla=semilla),
            "cv": cv, "cv_resumen": regresion.resumen_validacion(cv),
            # Con VIF ~ 7 entre SN y F10.7, los coeficientes individuales no son
            # interpretables por separado. La pregunta con sentido es conjunta.
            "prueba_conjunta_solar": regresion.prueba_conjunta(ols, [f"SN_rez{k}", f"F107_rez{k}"]),
            "prueba_conjunta_estacional": regresion.prueba_conjunta(
                ols, ["mes_sin", "mes_cos", "semi_sin", "semi_cos"]),
            "prueba_conjunta_anual": regresion.prueba_conjunta(ols, ["mes_sin", "mes_cos"]),
            "prueba_conjunta_semianual": regresion.prueba_conjunta(ols, ["semi_sin", "semi_cos"]),
        }

    # La consigna escribe literalmente "Kp ~ sunspot + F10.7 + mes". Nuestro
    # modelo principal sustituye `mes` por el par (sen, cos) de periodo 12, y esa
    # sustitucion hay que justificarla con datos, no solo con un argumento. Aqui
    # se ajusta la especificacion literal, con el mes como factor de 11 variables
    # ficticias, para comprobar que la version parsimoniosa no pierde nada.
    d_mes = df.rename(columns=_renombrar(REZAGO_FISICO)).copy()
    ficticias = pd.get_dummies(d_mes["mes"], prefix="mes", drop_first=True).astype(float)
    d_mes = pd.concat([d_mes, ficticias], axis=1)
    x_mes = ([f"SN_rez{REZAGO_FISICO}", f"F107_rez{REZAGO_FISICO}"]
             + list(ficticias.columns))
    ols_mes = regresion.ajustar_ols(d_mes, "Kp_max", x_mes)
    comparacion_mes = {
        "R2_armonicos": resultados["modelo_fisico"]["ols"].r2,
        "R2_mes_categorico": ols_mes.r2,
        "R2_ajustado_armonicos": resultados["modelo_fisico"]["ols"].r2_ajustado,
        "R2_ajustado_mes_categorico": ols_mes.r2_ajustado,
        "parametros_armonicos": 2,
        "parametros_mes_categorico": int(len(ficticias.columns)),
        "prueba_conjunta_mes": regresion.prueba_conjunta(ols_mes, list(ficticias.columns)),
    }

    # Modelo ampliado: persistencia + recurrencia de 27 dias (rotacion de Bartels).
    # La curva de rezagos y la matriz de Markov senalan ambas estructuras; seria
    # incoherente detectarlas y no ofrecerle al modelo la oportunidad de usarlas.
    d = df.rename(columns=_renombrar(REZAGO_FISICO)).copy()
    d["Kp_max_media7"] = d["Kp_max"].shift(1).rolling(7).mean()
    d["bartels_sin"] = np.sin(2 * np.pi * d["dB"] / 27.0)
    d["bartels_cos"] = np.cos(2 * np.pi * d["dB"] / 27.0)
    x_pers = ["Kp_max_rez1", "Kp_max_rez27", "Kp_max_media7",
              f"SN_rez{REZAGO_FISICO}", f"F107_rez{REZAGO_FISICO}",
              "mes_sin", "mes_cos", "semi_sin", "semi_cos",
              "bartels_sin", "bartels_cos"]
    ols_pers = regresion.ajustar_ols(d, "Kp_max", x_pers)
    cv_pers = regresion.validacion_cruzada(d, "Kp_max", x_pers, k=5, semilla=semilla,
                                           gap=14, columna_persistencia="Kp_max_rez1")

    return {
        "curva_rezagos": curva,
        "rezago_optimo": rezago_optimo,
        "rezago_fisico": REZAGO_FISICO,
        "planitud_curva_rezagos": planitud,
        "modelo_mes_categorico": {"ols": ols_mes, "variables": x_mes,
                                  "comparacion": comparacion_mes},
        **resultados,
        "con_persistencia": {
            "ols": ols_pers, "variables": x_pers, "cv": cv_pers,
            "cv_resumen": regresion.resumen_validacion(cv_pers),
            "supuestos": regresion.pruebas_supuestos(ols_pers.modelo, semilla=semilla),
            "prueba_conjunta_solar": regresion.prueba_conjunta(
                ols_pers, [f"SN_rez{REZAGO_FISICO}", f"F107_rez{REZAGO_FISICO}"]),
            "prueba_conjunta_persistencia": regresion.prueba_conjunta(
                ols_pers, ["Kp_max_rez1", "Kp_max_rez27", "Kp_max_media7"]),
            "prueba_conjunta_bartels": regresion.prueba_conjunta(
                ols_pers, ["bartels_sin", "bartels_cos"]),
        },
    }


# ---------------------------------------------------------------------------
# Bloque 6: cadena de Markov (pregunta secundaria 5)
# ---------------------------------------------------------------------------

def bloque_markov(tri: pd.DataFrame) -> dict:
    return markov.analisis_completo(tri["Kp"])


# ---------------------------------------------------------------------------
# Bloque 7: analisis bayesiano conjugado (obligatorio)
# ---------------------------------------------------------------------------

def bloque_bayes(tri: pd.DataFrame, previo: pd.DataFrame,
                 proporciones: dict, semilla: int = SEMILLA) -> dict:
    """Modelo Beta-Binomial de la tasa de tormentas, con sensibilidad al prior."""
    tasa_previa = float(previo["tormenta"].mean())
    priors = {
        "Jeffreys Beta(1/2,1/2)": bayes.prior_jeffreys(),
        "Uniforme Beta(1,1)": bayes.prior_uniforme(),
        f"Informativo ciclo 23 (m={PESO_PRIOR_INFORMATIVO:g})":
            bayes.prior_informativo(tasa_previa, PESO_PRIOR_INFORMATIVO,
                                    f"ciclo solar 23: p={tasa_previa:.4f}"),
    }

    x_total = int(tri["tormenta"].sum())
    n_total = int(len(tri))
    n_eff_total = proporciones["global"]["n_efectivo"]
    x_eff, n_eff_ajustado = bayes.verosimilitud_efectiva(x_total, n_total, n_eff_total)

    sens_ingenua = bayes.analisis_sensibilidad(priors, x_total, n_total)
    sens_efectiva = bayes.analisis_sensibilidad(priors, x_eff, n_eff_ajustado)

    prior_ref = priors["Jeffreys Beta(1/2,1/2)"]
    post_ref = bayes.actualizar(prior_ref, x_total, n_total, "posterior (Jeffreys, n completo)")
    post_eff = bayes.actualizar(prior_ref, x_eff, n_eff_ajustado,
                                "posterior (Jeffreys, n efectivo)")

    # Posteriores por anio: la "tasa anual" que pide la consigna.
    por_anio = []
    for _, fila in proporciones["tabla"].iterrows():
        xa, na = int(fila["x"]), int(fila["n"])
        xa_e, na_e = bayes.verosimilitud_efectiva(xa, na, fila["n_efectivo"])
        p_a = bayes.actualizar(prior_ref, xa, na)
        p_ae = bayes.actualizar(prior_ref, xa_e, na_e)
        lo, hi = p_a.intervalo_colas_iguales()
        lo_e, hi_e = p_ae.intervalo_colas_iguales()
        por_anio.append({
            "anio": int(fila["anio"]), "x": xa, "n": na,
            "MAP": p_a.moda, "media_post": p_a.media,
            "ic_creible_inf": lo, "ic_creible_sup": hi,
            "MAP_eff": p_ae.moda,
            "ic_creible_eff_inf": lo_e, "ic_creible_eff_sup": hi_e,
            "ic_wilson_inf": fila["wilson_inf"], "ic_wilson_sup": fila["wilson_sup"],
        })

    # Comparacion bayesiana de fases: la pregunta central sin prueba de hipotesis.
    def _post_fase(nombre):
        sub = tri.loc[tri["fase"] == nombre, "tormenta"].to_numpy().astype(float)
        n_e = fr.n_efectivo(sub)
        xe, ne = bayes.verosimilitud_efectiva(int(sub.sum()), len(sub), n_e)
        return bayes.actualizar(prior_ref, xe, ne, f"posterior fase {nombre}"), int(sub.sum()), len(sub)

    post_max, x_max, n_max = _post_fase("maximo")
    post_min, x_min, n_min = _post_fase("minimo")

    return {
        "tasa_ciclo_previo": tasa_previa,
        "n_ciclo_previo": int(len(previo)),
        "priors": priors,
        "datos": {"x": x_total, "n": n_total, "n_efectivo": n_eff_total,
                  "x_efectivo": x_eff, "n_efectivo_ajustado": n_eff_ajustado},
        "sensibilidad_n_completo": sens_ingenua,
        "sensibilidad_n_efectivo": sens_efectiva,
        "posterior_referencia": post_ref,
        "posterior_efectiva": post_eff,
        "por_anio": pd.DataFrame(por_anio),
        "posterior_maximo": post_max, "posterior_minimo": post_min,
        "conteo_fases": {"x_max": x_max, "n_max": n_max, "x_min": x_min, "n_min": n_min},
        "comparacion_fases": bayes.comparar_dos_posteriores(post_max, post_min, semilla=semilla),
        "P_tasa_supera_2pct": bayes.probabilidad_de_exceso(post_eff, 0.02),
        "comparacion_frecuentista": {
            "wilson": proporciones["global"]["wilson"],
            "wilson_efectivo": proporciones["global"]["wilson_efectivo"],
            "bootstrap_bloques": proporciones["global"]["bootstrap_bloques"],
        },
        "barrido_peso_prior": barrido_peso_prior(tasa_previa, x_eff, n_eff_ajustado,
                                                 int(len(previo))),
    }


def barrido_peso_prior(tasa_previa: float, exitos: float, n: float,
                       n_ciclo_previo: int) -> pd.DataFrame:
    """Cuanta confianza en el ciclo anterior hace falta para mover la conclusion.

    Comparar tres priors cuyos tamanos equivalentes son 1, 2 y 500 contra una
    muestra de miles de observaciones no es un analisis de sensibilidad: es
    aritmetica. Que las posteriores coincidan estaba garantizado de antemano y
    no constituye evidencia de robustez.

    El analisis que si informa es este barrido: se aumenta el peso m del prior
    informativo hasta el extremo de tratar los dos ciclos como intercambiables
    (m = numero real de intervalos del ciclo 23) y se observa a partir de que
    punto la posterior deja de estar dominada por los datos. Eso convierte una
    pregunta vaga -- "importa el prior?" -- en una cuantitativa: "cuanta
    confianza en la intercambiabilidad de ciclos solares seria necesaria para
    cambiar la conclusion?".

    Es una pregunta con contenido porque el ciclo 23 tuvo una tasa de tormentas
    del 3.68 %, mas del doble de la observada en 2010-2023.
    """
    filas = []
    for m in [1, 10, 50, 100, 500, 1000, 5000, n_ciclo_previo]:
        prior = bayes.prior_informativo(tasa_previa, float(m))
        post = bayes.actualizar(prior, exitos, n)
        lo, hi = post.intervalo_colas_iguales()
        filas.append({
            "m": int(m),
            "peso_relativo_vs_datos": float(m / n),
            "media_prior": prior.media,
            "MAP_posterior": post.moda,
            "media_posterior": post.media,
            "ic_inf": lo, "ic_sup": hi,
            # Cuanto se corre el MAP respecto del estimador puramente muestral.
            "desplazamiento_relativo": float((post.moda - exitos / n) / (exitos / n)),
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Bloque 8: Metropolis-Hastings (bonus obligatorio del Grupo 1)
# ---------------------------------------------------------------------------

def bloque_mh(tri: pd.DataFrame, n_iter: int = 30_000, n_calentamiento: int = 10_000,
              semilla: int = SEMILLA) -> dict:
    """Posterior conjunta de los parametros de la Gamma para Kp en tormenta."""
    y = exceso_tormenta(tri)

    y_bruto = y - MEDIO_PASO   # el exceso tal como se publica, en multiplos de 1/3

    # Verosimilitud CENSURADA POR INTERVALO: es la que corresponde a un dato
    # redondeado, y es la que el bloque de ajustes demostro que hay que usar.
    # Seria incoherente demostrar que la verosimilitud continua esta mal y
    # despues muestrear justamente esa.
    def objetivo(theta):
        return mh.log_posterior_gamma_censurada(theta, y_bruto, datos.PASO_KP)

    # Se conserva la version continua para poder cuantificar cuanto cambia la
    # respuesta segun la verosimilitud elegida: es parte del resultado.
    def objetivo_continuo(theta):
        return mh.log_posterior_gamma(theta, y)

    # Puntos de partida deliberadamente dispersos: si cuatro cadenas que empiezan
    # lejos terminan en la misma region, la convergencia es creible.
    inicios = [np.array([np.log(a), np.log(t)])
               for a, t in [(0.5, 0.5), (2.0, 0.3), (1.0, 1.0), (4.0, 0.15)]]
    cadenas = mh.varias_cadenas(objetivo, inicios, np.array([0.15, 0.15]),
                                n_iter=n_iter, n_calentamiento=n_calentamiento,
                                semilla=semilla)
    cadenas_continuas = mh.varias_cadenas(objetivo_continuo, inicios,
                                          np.array([0.15, 0.15]),
                                          n_iter=n_iter // 2,
                                          n_calentamiento=n_calentamiento // 2,
                                          semilla=semilla + 500)

    crudas_log = [c.cadena for c in cadenas]
    crudas_nat = [np.exp(c.cadena) for c in cadenas]  # (alfa, theta) en escala natural
    resumen_log = mh.resumen_posterior(crudas_log, ["log alfa", "log theta"])
    resumen_nat = mh.resumen_posterior(crudas_nat, ["alfa (forma)", "theta (escala)"])
    map_log = mh.map_desde_cadena(cadenas)

    # Comparacion con la maxima verosimilitud: con priors debiles y n moderado,
    # el MAP y el MLE deben quedar muy cerca. Si no lo estan, o el prior domina
    # o el muestreador no convergio. Ambos se calculan con la MISMA
    # verosimilitud censurada, para que la comparacion signifique algo.
    mle_censurado = fr.ajustar_discretizado(y_bruto, stats.gamma, "Gamma",
                                            paso=datos.PASO_KP)
    mle = (mle_censurado.parametros[0], mle_censurado.parametros[2])
    mle_continuo = stats.gamma.fit(y, floc=0.0)

    # Distribucion predictiva posterior: para cada muestra de la posterior se
    # simula una observacion. Es la comparacion honesta contra los datos, porque
    # propaga la incertidumbre de los parametros y no solo su valor puntual.
    rng = np.random.default_rng(semilla + 99)
    todas = np.concatenate(crudas_nat, axis=0)
    idx = rng.choice(len(todas), size=min(5000, len(todas)), replace=False)
    # La predictiva se redondea al mismo paso que los datos observados: si el
    # modelo describe Kp, sus simulaciones deben vivir en la misma rejilla.
    predictiva_continua = np.array([rng.gamma(a, t) for a, t in todas[idx]])
    predictiva = np.round(predictiva_continua / datos.PASO_KP) * datos.PASO_KP

    resumen_continuo = mh.resumen_posterior([np.exp(c.cadena) for c in cadenas_continuas],
                                            ["alfa (forma)", "theta (escala)"])
    return {
        "y": y, "y_bruto": y_bruto, "n": int(len(y)),
        "cadenas": cadenas,
        "cadenas_naturales": crudas_nat,
        "cadenas_continuas": [np.exp(c.cadena) for c in cadenas_continuas],
        "resumen_log": resumen_log,
        "resumen_natural": resumen_nat,
        "resumen_verosimilitud_continua": resumen_continuo,
        "MAP_log": map_log,
        "MAP_natural": np.exp(map_log),
        "MAP_natural_corregido": np.exp(mh.map_desde_cadena(cadenas, en_escala_natural=True)),
        "MLE": (float(mle[0]), float(mle[1])),
        "MLE_continuo": (float(mle_continuo[0]), float(mle_continuo[2])),
        "verosimilitud": "censurada por intervalo (paso 1/3)",
        "tasas_aceptacion": [c.tasa_aceptacion for c in cadenas],
        "predictiva": predictiva,
        "cuantiles_predictiva": {q: float(np.quantile(predictiva, q))
                                 for q in (0.5, 0.9, 0.95, 0.99)},
        "cuantiles_observados": {q: float(np.quantile(y, q))
                                 for q in (0.5, 0.9, 0.95, 0.99)},
    }


def validar_mh_contra_conjugada(semilla: int = SEMILLA, n: int = 400) -> dict:
    """Prueba de correccion del muestreador contra un caso con solucion cerrada.

    Se simulan datos de una Gamma con forma conocida, se muestrea la tasa con
    Metropolis-Hastings y se compara contra la posterior analitica
    Gamma(a0 + n*alfa, b0 + sum y). Coincidir en media y en los cuantiles del
    95 % es evidencia fuerte de que el muestreador esta bien implementado.
    """
    rng = np.random.default_rng(semilla)
    alfa_real, lam_real = 2.5, 1.8
    y = rng.gamma(alfa_real, 1.0 / lam_real, size=n)
    a0 = b0 = 0.01

    def objetivo(t):
        return mh.log_posterior_tasa_gamma_conjugada(t, y, alfa_real, a0, b0)

    res = mh.metropolis_hastings(objetivo, np.array([np.log(1.0)]), np.array([0.08]),
                                 n_iter=40_000, n_calentamiento=5_000, semilla=semilla)
    muestras = np.exp(res.cadena[:, 0])
    post = stats.gamma(a=a0 + n * alfa_real, scale=1.0 / (b0 + y.sum()))
    return {
        "lambda_real": lam_real,
        "media_mh": float(muestras.mean()), "media_analitica": float(post.mean()),
        "q025_mh": float(np.percentile(muestras, 2.5)), "q025_analitica": float(post.ppf(0.025)),
        "q975_mh": float(np.percentile(muestras, 97.5)), "q975_analitica": float(post.ppf(0.975)),
        "error_relativo_media": float(abs(muestras.mean() - post.mean()) / post.mean()),
        "ks_contra_analitica": float(stats.kstest(muestras[::20], post.cdf).pvalue),
        "tasa_aceptacion": res.tasa_aceptacion,
        "muestras": muestras, "posterior_analitica": post,
    }
