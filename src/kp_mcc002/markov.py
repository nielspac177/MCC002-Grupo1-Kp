"""Cadena de Markov de bajo orden sobre el indice Kp: motivacion, no modelo final.

La consigna pide justificar el uso de una cadena de Markov de bajo orden sin
implementar el modelo completo. La justificacion no es estetica: es la misma
dependencia temporal que obliga a corregir los intervalos de confianza.

Discretizamos Kp en tres estados operativos:

    calma    Kp < 3          condiciones geomagneticas tranquilas
    activo   3 <= Kp < 5     perturbacion sin llegar a tormenta
    tormenta Kp >= 5         tormenta geomagnetica (G1 o superior, NOAA)

y estimamos la matriz de transicion empirica entre intervalos trihorarios
consecutivos. Dos comprobaciones dicen si la hipotesis markoviana es razonable:

1. Comparar P(estado siguiente | estado actual) con la frecuencia marginal
   P(estado siguiente). Si coincidieran, la serie no tendria memoria y la
   independencia seria defendible. La prueba chi-cuadrado de independencia
   cuantifica esa distancia.
2. Comparar la distribucion estacionaria de la matriz estimada con la
   distribucion empirica observada. Si la cadena de orden 1 captura la
   dinamica, ambas deben coincidir.

Que la matriz tenga diagonal dominante es exactamente lo que invalida tratar
los intervalos como independientes: saber que ahora hay tormenta cambia por
completo la probabilidad de tormenta dentro de tres horas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ESTADOS = ["calma", "activo", "tormenta"]
CORTES = [-np.inf, 3.0, 5.0, np.inf]


def discretizar(kp: pd.Series) -> pd.Series:
    """Convierte Kp continuo en los tres estados operativos."""
    return pd.cut(kp, bins=CORTES, labels=ESTADOS, right=False, ordered=True)


def matriz_transicion(estados: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matriz de conteos y matriz de probabilidades de transicion de orden 1.

    La fila i de la matriz de probabilidades es P(siguiente = j | actual = i);
    por construccion suma 1.
    """
    s = pd.Categorical(estados, categories=ESTADOS, ordered=True)
    actual, siguiente = s[:-1], s[1:]
    conteos = pd.crosstab(pd.Series(actual, name="actual"),
                          pd.Series(siguiente, name="siguiente"))
    conteos = conteos.reindex(index=ESTADOS, columns=ESTADOS, fill_value=0)
    probs = conteos.div(conteos.sum(axis=1), axis=0)
    return conteos, probs


def prueba_independencia(conteos: pd.DataFrame) -> dict:
    """Chi-cuadrado sobre la tabla de transiciones.

    La hipotesis nula es que el estado siguiente no depende del actual, o sea
    que la serie es una sucesion de sorteos independientes. Rechazarla es la
    justificacion formal de que hace falta memoria en el modelo.
    """
    chi2, p, gl, esperado = stats.chi2_contingency(conteos.to_numpy())
    n = conteos.to_numpy().sum()
    k = min(conteos.shape)
    v_cramer = np.sqrt(chi2 / (n * (k - 1)))
    return {"chi2": float(chi2), "p_valor": float(p), "grados_libertad": int(gl),
            "V_de_Cramer": float(v_cramer), "n_transiciones": int(n)}


def distribucion_estacionaria(probs: pd.DataFrame) -> pd.Series:
    """Vector pi que cumple pi P = pi, obtenido del autovector izquierdo de P.

    Se resuelve como problema de autovalores de P transpuesta con autovalor 1 y
    despues se normaliza para que sume uno.
    """
    P = probs.to_numpy(dtype=float)
    valores, vectores = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(valores - 1.0)))
    v = np.real(vectores[:, idx])
    v = np.abs(v)
    return pd.Series(v / v.sum(), index=probs.index, name="estacionaria")


def tiempo_permanencia(probs: pd.DataFrame) -> pd.Series:
    """Duracion media esperada en cada estado, en numero de intervalos de 3 h.

    Si la probabilidad de quedarse es p_ii, el numero de pasos hasta salir sigue
    una geometrica de media 1/(1 - p_ii). Convertido a horas da una lectura
    fisica: cuanto dura tipicamente una tormenta.
    """
    p_ii = np.diag(probs.to_numpy())
    with np.errstate(divide="ignore"):
        pasos = 1.0 / (1.0 - p_ii)
    return pd.Series(pasos, index=probs.index, name="pasos_medios")


def analisis_completo(kp: pd.Series) -> dict:
    """Ejecuta el diagnostico markoviano y arma el resumen para el informe."""
    estados = discretizar(kp.dropna())
    conteos, probs = matriz_transicion(estados)
    empirica = estados.value_counts(normalize=True).reindex(ESTADOS)
    estacionaria = distribucion_estacionaria(probs)
    permanencia = tiempo_permanencia(probs)
    return {
        "conteos": conteos,
        "transicion": probs,
        "empirica": empirica,
        "estacionaria": estacionaria,
        "pasos_medios": permanencia,
        "horas_medias": permanencia * 3.0,
        "independencia": prueba_independencia(conteos),
    }
