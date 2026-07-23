"""Limpieza y preprocesamiento, con cada decision justificada.

Este dataset esta curado en origen, asi que la limpieza no consiste en rellenar
huecos a ciegas sino en detectar un artefacto fisico concreto y decidir que
hacer con el.

Los tres problemas reales que tiene la ventana 2010-2023
--------------------------------------------------------
1. **Codigo centinela -1.** El formato de GFZ marca dato faltante con -1. Si no
   se convierte a NaN, un flujo solar de -1 sfu entra a la regresion como si
   fuera una medicion. Ya se resuelve al leer (`datos.leer_gfz`).

2. **Rafagas de radio en F10.7.** El flujo F10.7 se mide una vez al dia, al
   mediodia local de Penticton. Si en ese instante ocurre una fulguracion con
   emision en radio, la medicion registra la rafaga y no el nivel de fondo del
   Sol. El caso extremo de la ventana es el 7 de marzo de 2011, con 924.4 sfu:
   un valor imposible como flujo de fondo (el rango tipico va de 64 a 300 sfu)
   y unas cuatro veces el nivel de los dias vecinos. Detectarlos con un tope
   fijo seria arbitrario, asi que usamos un criterio robusto y local: se marca
   el dia cuyo valor se aparta mas de `umbral` sfu de la mediana de su ventana
   de +/- 3 dias. La mediana es resistente, de modo que el propio valor
   anomalo no arrastra el punto de comparacion.

3. **Kp es discreto.** Los valores publicados son multiplos de 1/3. No es un
   defecto que haya que corregir, pero condiciona el analisis: ajustar
   densidades continuas a datos discretos exige una correccion de continuidad,
   y las pruebas basadas en rangos tienen muchos empates.

Que NO hacemos y por que
------------------------
* No imputamos Kp. No falta ningun valor en 2010-2023 y, si faltara, inventar
  actividad geomagnetica contaminaria justo la variable de interes.
* No eliminamos los Kp altos como "atipicos". Las tormentas son la cola que el
  trabajo estudia; descartarlas por ser extremas seria borrar el fenomeno.
* No rellenamos los 8 dias sin F10.7. Se dejan como NaN y las funciones de
  regresion los descartan por lista, lo que se reporta explicitamente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Rango fisicamente plausible del flujo solar F10.7 de fondo, en s.f.u.
F107_MIN_PLAUSIBLE = 60.0
F107_MAX_PLAUSIBLE = 400.0


def marcar_rafagas_f107(diario: pd.DataFrame, umbral_sfu: float = 50.0,
                        ventana_dias: int = 7,
                        columnas: tuple[str, ...] = ("F10_7obs", "F10_7adj")) -> pd.DataFrame:
    """Marca como rafaga cada dia cuyo F10.7 se aleja de su mediana local.

    Devuelve una copia con dos columnas nuevas por variable: `<var>_limpio`
    (con NaN donde hay rafaga) y `rafaga_f107` (bandera booleana por dia).
    Se conserva la columna original para poder auditar la decision.
    """
    df = diario.sort_values("fecha").reset_index(drop=True).copy()
    bandera = pd.Series(False, index=df.index)

    for col in columnas:
        mediana_local = (df[col].rolling(ventana_dias, center=True, min_periods=3)
                         .median())
        desvio = (df[col] - mediana_local).abs()
        es_rafaga = (desvio > umbral_sfu) | (df[col] > F107_MAX_PLAUSIBLE)
        es_rafaga = es_rafaga.fillna(False)
        df[f"{col}_limpio"] = df[col].where(~es_rafaga)
        bandera = bandera | es_rafaga

    df["rafaga_f107"] = bandera
    return df


def reporte_limpieza(crudo: pd.DataFrame, limpio: pd.DataFrame,
                     columnas_kp: list[str]) -> pd.DataFrame:
    """Tabla de trazabilidad: que se toco, cuanto y con que criterio."""
    n = len(crudo)
    filas = [
        {"paso": "1. Centinelas -1 a NaN",
         "variable": "Kp, ap, Ap, SN, F10.7",
         # La conversion ocurre al leer (datos.leer_gfz), asi que aqui se cuentan
         # las celdas que quedaron como NaN por haber sido -1 en el archivo.
         "afectados": int(crudo[columnas_kp + ["SN", "F10_7obs", "F10_7adj"]].isna().sum().sum()),
         "criterio": "el formato GFZ codifica dato faltante como -1",
         "accion": "convertido a NaN al leer el archivo"},
        {"paso": "2. Rafagas de radio en F10.7",
         "variable": "F10_7obs, F10_7adj",
         "afectados": int(limpio["rafaga_f107"].sum()),
         "criterio": f"|F10.7 - mediana movil de 7 dias| > 50 sfu, o valor > {F107_MAX_PLAUSIBLE:.0f} sfu",
         "accion": "marcado y excluido de la regresion (valor original conservado)"},
        {"paso": "3. Faltantes de F10.7 en origen",
         "variable": "F10_7adj",
         "afectados": int(crudo["F10_7adj"].isna().sum()),
         "criterio": "dias sin medicion en Penticton",
         "accion": "se dejan como NaN; descartados por lista en la regresion"},
        {"paso": "4. Faltantes de Kp",
         "variable": columnas_kp,
         "afectados": int(crudo[columnas_kp].isna().sum().sum()),
         "criterio": "ninguno: la serie definitiva esta completa",
         "accion": "sin accion"},
        {"paso": "5. Valores no definitivos",
         "variable": "D",
         "afectados": int((crudo["D"] < 2).sum()),
         "criterio": "D<2 marca Kp o SN provisional",
         "accion": "sin accion: la ventana 2010-2023 es integramente definitiva"},
    ]
    tabla = pd.DataFrame(filas)
    tabla["porcentaje_de_dias"] = (tabla["afectados"] / n * 100).round(3)
    return tabla


def verificar_consistencia_sn(diario: pd.DataFrame, silso: pd.DataFrame) -> dict:
    """Contrasta la columna SN de GFZ contra la fuente original de SILSO.

    Es una verificacion cruzada barata y valiosa: GFZ copia el numero de
    manchas de SILSO, asi que ambas series deberian coincidir. Una discrepancia
    indicaria versiones distintas del dataset o un error de lectura de columnas.
    """
    m = diario[["fecha", "SN"]].merge(silso[["fecha", "SN_silso"]], on="fecha", how="inner")
    dif = (m["SN"] - m["SN_silso"]).abs()
    return {
        "dias_comparados": int(len(m)),
        "dias_identicos": int((dif == 0).sum()),
        "porcentaje_identico": float((dif == 0).mean() * 100),
        "diferencia_maxima": float(dif.max()),
        "correlacion": float(m["SN"].corr(m["SN_silso"])),
    }
