"""Lectura de los archivos crudos y armado del panel de analisis.

Dos granularidades conviven en este proyecto y conviene no confundirlas:

* **Panel trihorario** (`panel_trihorario`): una fila por intervalo de 3 h UT.
  Es la resolucion nativa del indice Kp: 8 valores por dia UT. Sobre este panel
  se calculan la proporcion de intervalos con tormenta y los ajustes de cola.

* **Panel diario** (`panel_diario`): una fila por dia UT. Es la resolucion de
  los indices solares (SN, F10.7). Sobre este panel se ajusta la regresion.

La conversion entre ambas es la fuente de error mas comun en este dataset: el
Kp es trihorario y el numero de manchas es diario, de modo que unir sin cuidado
replica 8 veces la misma observacion solar y exagera el tamano de muestra.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DIR_RAW = RAIZ / "data" / "raw"

ARCHIVO_KP = DIR_RAW / "kp_ap_sn_f107_since_1932.txt"
ARCHIVO_SILSO = DIR_RAW / "silso_sn_d_tot_v2.0.txt"

# Ventana de estudio fijada por la consigna del Grupo 1.
ANIO_INICIO = 2010
ANIO_FIN = 2023

# Ciclo solar 23, usado para construir el prior informativo del analisis
# bayesiano. Minimos oficiales (SIDC): mayo 1996 y diciembre 2008.
CICLO_PREVIO = (1996, 2008)

# Umbral de tormenta geomagnetica. Kp >= 5 corresponde a G1 o superior en la
# escala NOAA de tormentas geomagneticas.
UMBRAL_TORMENTA = 5.0

# Paso de discretizacion del indice Kp: los valores publicados son multiplos
# de 1/3 (0, 0.333, 0.667, 1.000, ...).
PASO_KP = 1.0 / 3.0

COLUMNAS_KP = [f"Kp_{h:02d}" for h in range(0, 24, 3)]
COLUMNAS_AP = [f"ap_{h:02d}" for h in range(0, 24, 3)]

_COLS_GFZ = (
    ["anio", "mes", "dia", "dias", "dias_m", "BSR", "dB"]
    + COLUMNAS_KP
    + COLUMNAS_AP
    + ["Ap", "SN", "F10_7obs", "F10_7adj", "D"]
)


def leer_gfz(ruta: Path | str = ARCHIVO_KP) -> pd.DataFrame:
    """Lee el archivo diario de GFZ (una fila por dia UT desde 1932).

    El codigo de dato faltante en el archivo es -1; lo convertimos a NaN salvo
    en las columnas donde -1 no es un centinela (ninguna, en este formato).
    """
    df = pd.read_csv(ruta, sep=r"\s+", comment="#", header=None, names=_COLS_GFZ)
    df["fecha"] = pd.to_datetime(df[["anio", "mes", "dia"]].rename(
        columns={"anio": "year", "mes": "month", "dia": "day"}))
    for col in COLUMNAS_KP + COLUMNAS_AP + ["Ap", "SN", "F10_7obs", "F10_7adj"]:
        df.loc[df[col] < 0, col] = np.nan
    return df


def leer_silso(ruta: Path | str = ARCHIVO_SILSO) -> pd.DataFrame:
    """Lee el numero diario total de manchas solares de WDC-SILSO (respaldo).

    Sirve para dos cosas: verificar de forma independiente la columna SN del
    archivo de GFZ (que es una copia de esta serie) y disponer de la desviacion
    estandar diaria, que GFZ no distribuye.
    """
    cols = ["anio", "mes", "dia", "anio_frac", "SN_silso", "SN_std", "n_obs", "definitivo"]
    df = pd.read_csv(ruta, sep=r"\s+", header=None, names=cols, low_memory=False)
    df["fecha"] = pd.to_datetime(df[["anio", "mes", "dia"]].rename(
        columns={"anio": "year", "mes": "month", "dia": "day"}))
    df.loc[df["SN_silso"] < 0, "SN_silso"] = np.nan
    df.loc[df["SN_std"] < 0, "SN_std"] = np.nan
    df["definitivo"] = df["definitivo"].isna()  # '*' marca valor provisional
    return df[["fecha", "SN_silso", "SN_std", "n_obs", "definitivo"]]


def panel_diario(anio_inicio: int = ANIO_INICIO, anio_fin: int = ANIO_FIN) -> pd.DataFrame:
    """Panel con una fila por dia UT dentro de la ventana de estudio.

    Columnas derivadas
    ------------------
    Kp_max   maximo de los 8 valores trihorarios del dia (severidad diaria)
    Kp_med   media diaria de Kp
    n_tormenta  numero de intervalos de 3 h del dia con Kp >= 5
    """
    df = leer_gfz()
    df = df[(df["anio"] >= anio_inicio) & (df["anio"] <= anio_fin)].copy()
    df["Kp_max"] = df[COLUMNAS_KP].max(axis=1)
    df["Kp_med"] = df[COLUMNAS_KP].mean(axis=1)
    df["n_tormenta"] = (df[COLUMNAS_KP] >= UMBRAL_TORMENTA).sum(axis=1)
    # Estacionalidad en armonicos. El par de periodo 12 meses captura una
    # variacion anual (un maximo y un minimo al ano). El de periodo 6 meses
    # captura una variacion SEMIANUAL, con dos maximos: es la forma que predice
    # el efecto Russell-McPherron, segun el cual el acoplamiento entre el viento
    # solar y la magnetosfera es maximo cerca de ambos equinoccios. Sin el
    # segundo par, ningun modelo lineal puede representar ese patron, por muchos
    # terminos anuales que se le agreguen.
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)
    df["semi_sin"] = np.sin(4 * np.pi * df["mes"] / 12)
    df["semi_cos"] = np.cos(4 * np.pi * df["mes"] / 12)
    return df.sort_values("fecha").reset_index(drop=True)


def panel_trihorario(anio_inicio: int = ANIO_INICIO, anio_fin: int = ANIO_FIN) -> pd.DataFrame:
    """Panel con una fila por intervalo de 3 h UT (resolucion nativa de Kp).

    Se construye desde el panel diario con `melt`, ordenando por instante. Las
    columnas solares del dia se arrastran, pero quedan marcadas como diarias
    para recordar que se repiten 8 veces y no aportan 8 observaciones nuevas.
    """
    diario = panel_diario(anio_inicio, anio_fin)
    largo = diario.melt(
        id_vars=["fecha", "anio", "mes", "dia", "SN", "F10_7obs", "F10_7adj", "Ap", "D"],
        value_vars=COLUMNAS_KP,
        var_name="intervalo",
        value_name="Kp",
    )
    largo["hora"] = largo["intervalo"].str.removeprefix("Kp_").astype(int)
    largo["instante"] = largo["fecha"] + pd.to_timedelta(largo["hora"], unit="h")
    largo["tormenta"] = (largo["Kp"] >= UMBRAL_TORMENTA).astype("Int64")
    largo = largo.sort_values("instante").reset_index(drop=True)
    return largo[
        ["instante", "fecha", "anio", "mes", "dia", "hora", "Kp", "tormenta",
         "SN", "F10_7obs", "F10_7adj", "Ap", "D"]
    ]


def serie_ciclo_previo(anios: tuple[int, int] = CICLO_PREVIO) -> pd.DataFrame:
    """Panel trihorario del ciclo solar previo, para el prior informativo.

    Se mantiene deliberadamente fuera de la ventana de estudio: un prior debe
    construirse con informacion anterior a los datos que va a actualizar, no
    con los mismos datos (eso seria usar la evidencia dos veces).
    """
    return panel_trihorario(anios[0], anios[1])


def agregar_columnas_rezagadas(diario: pd.DataFrame, rezagos: list[int],
                               variables: tuple[str, ...] = ("SN", "F10_7adj")) -> pd.DataFrame:
    """Anade columnas rezagadas k dias de las variables solares indicadas.

    El rezago se aplica sobre el calendario ya ordenado y sin huecos; si
    hubiera dias faltantes el `shift` mezclaria distancias temporales, asi que
    primero verificamos la continuidad diaria.
    """
    df = diario.sort_values("fecha").reset_index(drop=True).copy()
    saltos = df["fecha"].diff().dropna().dt.days
    if not (saltos == 1).all():
        raise ValueError("El panel diario tiene huecos: el rezago por posicion no es valido.")
    for var in variables:
        for k in rezagos:
            df[f"{var}_rez{k}"] = df[var].shift(k)
    return df
