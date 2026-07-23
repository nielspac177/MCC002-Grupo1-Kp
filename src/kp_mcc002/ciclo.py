"""Fase del ciclo solar: como decidimos que un dia es de maximo o de minimo.

La pregunta central del trabajo compara Kp entre maximos y minimos del ciclo
solar, asi que la definicion de "maximo" y "minimo" es una decision de diseno,
no un detalle tecnico. La fijamos **antes** de mirar Kp, y solo con informacion
solar, para que la clasificacion no pueda contaminarse con el desenlace que
queremos medir.

Regla adoptada
--------------
1. Promediar el numero de manchas SN por mes calendario.
2. Suavizar con la media movil de 13 meses estandar del SIDC, que da medio peso
   a los extremos:  R_s(m) = [R(m-6)/2 + R(m-5) + ... + R(m+5) + R(m+6)/2] / 12.
   Esa ponderacion existe porque 13 meses no divide el ciclo en dos mitades
   simetricas; medio peso en los bordes evita introducir un desfase.
3. Clasificar cada mes por terciles de R_s dentro de la ventana 2010-2023:
   tercil superior = maximo, tercil inferior = minimo, resto = intermedio.
4. Cada intervalo trihorario hereda la fase de su mes.

Se ofrece ademas una segunda regla (`fase_por_ventanas_fisicas`) que no usa
terciles sino las fechas oficiales del ciclo 24, para comprobar que la
conclusion no depende del criterio elegido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAXIMO, INTERMEDIO, MINIMO = "maximo", "intermedio", "minimo"
ORDEN_FASES = [MINIMO, INTERMEDIO, MAXIMO]

# Fechas oficiales del ciclo solar 24 (SIDC / NOAA): minimo en diciembre 2008,
# maximo suavizado en abril 2014, minimo siguiente en diciembre 2019.
MAX_CICLO24 = pd.Timestamp("2014-04-01")
MIN_CICLO24 = pd.Timestamp("2019-12-01")


def sn_mensual(diario: pd.DataFrame) -> pd.DataFrame:
    """Promedio mensual del numero de manchas solares."""
    df = diario.dropna(subset=["SN"]).copy()
    df["mes_periodo"] = df["fecha"].dt.to_period("M")
    men = df.groupby("mes_periodo", as_index=False)["SN"].mean()
    men["mes_fecha"] = men["mes_periodo"].dt.to_timestamp()
    return men.sort_values("mes_fecha").reset_index(drop=True)


def suavizado_13_meses(sn_mes: pd.Series) -> pd.Series:
    """Media movil de 13 meses con medio peso en los extremos (norma SIDC).

    Devuelve NaN en los 6 meses de cada extremo, donde la ventana no cabe. Por
    eso el suavizado se calcula sobre un rango mas amplio que el de estudio y
    luego se recorta: asi 2010 y 2023 tambien quedan clasificados.
    """
    pesos = np.array([0.5] + [1.0] * 11 + [0.5]) / 12.0
    valores = sn_mes.to_numpy(dtype=float)
    n = len(valores)
    salida = np.full(n, np.nan)
    for i in range(6, n - 6):
        ventana = valores[i - 6: i + 7]
        if np.isnan(ventana).any():
            continue
        salida[i] = float(np.dot(ventana, pesos))
    return pd.Series(salida, index=sn_mes.index, name="SN_suave")


def tabla_fases(diario_amplio: pd.DataFrame, anio_inicio: int, anio_fin: int) -> pd.DataFrame:
    """Tabla mes -> (SN suavizado, fase) para la ventana de estudio.

    Parameters
    ----------
    diario_amplio
        Panel diario que debe cubrir al menos 6 meses antes y despues de la
        ventana de estudio, para que el suavizado no deje bordes vacios.
    """
    men = sn_mensual(diario_amplio)
    men["SN_suave"] = suavizado_13_meses(men["SN"])
    men = men.dropna(subset=["SN_suave"])

    dentro = men[(men["mes_fecha"].dt.year >= anio_inicio)
                 & (men["mes_fecha"].dt.year <= anio_fin)].copy()
    q33, q67 = dentro["SN_suave"].quantile([1 / 3, 2 / 3])
    dentro["fase"] = np.select(
        [dentro["SN_suave"] >= q67, dentro["SN_suave"] <= q33],
        [MAXIMO, MINIMO],
        default=INTERMEDIO,
    )
    dentro.attrs["corte_inferior"] = float(q33)
    dentro.attrs["corte_superior"] = float(q67)
    return dentro[["mes_fecha", "mes_periodo", "SN", "SN_suave", "fase"]]


def asignar_fase(df: pd.DataFrame, fases: pd.DataFrame, col_fecha: str = "fecha") -> pd.DataFrame:
    """Pega la columna `fase` a un panel usando el mes calendario como llave."""
    out = df.copy()
    out["mes_periodo"] = out[col_fecha].dt.to_period("M")
    mapa = fases.set_index("mes_periodo")["fase"]
    out["fase"] = out["mes_periodo"].map(mapa)
    suave = fases.set_index("mes_periodo")["SN_suave"]
    out["SN_suave"] = out["mes_periodo"].map(suave)
    return out.drop(columns="mes_periodo")


def fase_por_ventanas_fisicas(df: pd.DataFrame, ancho_anios: float = 1.5,
                              col_fecha: str = "fecha") -> pd.Series:
    """Regla alternativa: ventanas fijas alrededor del maximo y minimo del ciclo 24.

    No usa los datos para elegir los cortes, solo las fechas publicadas por el
    SIDC. Sirve como analisis de robustez de la clasificacion por terciles.
    """
    dias = pd.Timedelta(days=int(ancho_anios * 365.25))
    fecha = df[col_fecha]
    es_max = (fecha >= MAX_CICLO24 - dias) & (fecha <= MAX_CICLO24 + dias)
    es_min = (fecha >= MIN_CICLO24 - dias) & (fecha <= MIN_CICLO24 + dias)
    return pd.Series(
        np.select([es_max, es_min], [MAXIMO, MINIMO], default=INTERMEDIO),
        index=df.index, name="fase_fisica",
    )
