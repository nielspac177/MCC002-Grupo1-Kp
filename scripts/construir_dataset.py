#!/usr/bin/env python3
"""Construye los datasets analiticos a partir de los archivos crudos.

Salidas
-------
data/dataset_principal.csv   una fila por intervalo de 3 h UT, 2010-2023
data/dataset_diario.csv      una fila por dia UT, 2010-2023
data/dataset_ciclo_previo.csv  intervalos de 3 h del ciclo 23 (prior bayesiano)
data/reporte_limpieza.csv    trazabilidad de cada decision de limpieza
data/DICCIONARIO.md          diccionario de variables

Uso:  python scripts/construir_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402

from kp_mcc002 import ciclo, datos, limpieza  # noqa: E402

DIR_DATOS = RAIZ / "data"


def main() -> int:
    print("[1/6] leyendo panel diario y trihorario 2010-2023 ...")
    diario = datos.panel_diario()
    trihorario = datos.panel_trihorario()

    print("[2/6] limpieza de rafagas de radio en F10.7 ...")
    diario_limpio = limpieza.marcar_rafagas_f107(diario)
    reporte = limpieza.reporte_limpieza(diario, diario_limpio, datos.COLUMNAS_KP)
    print(reporte[["paso", "afectados", "porcentaje_de_dias"]].to_string(index=False))

    print("[3/6] verificacion cruzada de SN contra SILSO ...")
    silso = datos.leer_silso()
    consistencia = limpieza.verificar_consistencia_sn(diario, silso)
    print(f"      {consistencia['porcentaje_identico']:.2f} % de dias identicos, "
          f"correlacion {consistencia['correlacion']:.6f}")

    print("[4/6] fase del ciclo solar por suavizado de 13 meses ...")
    # El suavizado necesita 6 meses de margen a cada lado de la ventana.
    amplio = datos.panel_diario(datos.ANIO_INICIO - 2, datos.ANIO_FIN + 2)
    fases = ciclo.tabla_fases(amplio, datos.ANIO_INICIO, datos.ANIO_FIN)
    print(f"      cortes de tercil: {fases.attrs['corte_inferior']:.1f} y "
          f"{fases.attrs['corte_superior']:.1f} manchas suavizadas")
    print("      meses por fase:", fases["fase"].value_counts().to_dict())

    diario_final = ciclo.asignar_fase(diario_limpio, fases)
    diario_final["fase_fisica"] = ciclo.fase_por_ventanas_fisicas(diario_final)
    trihorario_final = ciclo.asignar_fase(trihorario, fases)
    trihorario_final["fase_fisica"] = ciclo.fase_por_ventanas_fisicas(trihorario_final)

    print("[5/6] panel del ciclo solar previo (1996-2008) para el prior ...")
    previo = datos.serie_ciclo_previo()
    print(f"      {len(previo)} intervalos, tasa de tormenta "
          f"{previo['tormenta'].mean():.5f}")

    print("[6/6] escribiendo archivos ...")
    trihorario_final.to_csv(DIR_DATOS / "dataset_principal.csv", index=False)
    diario_final.to_csv(DIR_DATOS / "dataset_diario.csv", index=False)
    previo.to_csv(DIR_DATOS / "dataset_ciclo_previo.csv", index=False)
    fases.to_csv(DIR_DATOS / "fases_ciclo.csv", index=False)
    reporte.to_csv(DIR_DATOS / "reporte_limpieza.csv", index=False)

    meta = {
        "ventana": [datos.ANIO_INICIO, datos.ANIO_FIN],
        "filas_trihorario": int(len(trihorario_final)),
        "filas_diario": int(len(diario_final)),
        "filas_ciclo_previo": int(len(previo)),
        "umbral_tormenta_Kp": datos.UMBRAL_TORMENTA,
        "cortes_tercil_SN_suavizado": [fases.attrs["corte_inferior"],
                                       fases.attrs["corte_superior"]],
        "meses_por_fase": fases["fase"].value_counts().to_dict(),
        "verificacion_SN_vs_SILSO": consistencia,
    }
    (DIR_DATOS / "metadatos_dataset.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    escribir_diccionario(trihorario_final, diario_final)
    print(f"      dataset_principal.csv: {len(trihorario_final)} filas x "
          f"{trihorario_final.shape[1]} columnas")
    return 0


DESCRIPCIONES = {
    "instante": ("datetime UTC", "Inicio del intervalo de 3 h UT"),
    "fecha": ("date", "Dia UT al que pertenece el intervalo"),
    "anio": ("int", "Ano calendario"),
    "mes": ("int 1-12", "Mes calendario"),
    "dia": ("int 1-31", "Dia del mes"),
    "hora": ("int {0,3,...,21}", "Hora UT de inicio del intervalo"),
    "Kp": ("float, multiplos de 1/3, rango 0-9", "Indice planetario Kp de 3 h (cuasi logaritmico)"),
    "tormenta": ("0/1", "Indicador de Kp >= 5 (tormenta geomagnetica G1+ NOAA)"),
    "SN": ("int >= 0", "Numero diario total de manchas solares, version 2.0"),
    "F10_7obs": ("float, s.f.u.", "Flujo solar en 10.7 cm observado al mediodia"),
    "F10_7adj": ("float, s.f.u.", "Flujo solar en 10.7 cm ajustado a 1 UA"),
    "F10_7obs_limpio": ("float, s.f.u.", "F10_7obs con las rafagas de radio puestas a NaN"),
    "F10_7adj_limpio": ("float, s.f.u.", "F10_7adj con las rafagas de radio puestas a NaN"),
    "rafaga_f107": ("bool", "Dia marcado como contaminado por rafaga de radio"),
    "Ap": ("int, nT", "Amplitud planetaria diaria equivalente (escala lineal)"),
    "D": ("int {0,1,2}", "2 = Kp y SN definitivos; 1 = SN provisional; 0 = ambos provisionales"),
    "Kp_max": ("float", "Maximo de los 8 valores de Kp del dia"),
    "Kp_med": ("float", "Media de los 8 valores de Kp del dia"),
    "n_tormenta": ("int 0-8", "Intervalos del dia con Kp >= 5"),
    "mes_sin": ("float [-1,1]", "sen(2 pi mes / 12): armonico estacional anual"),
    "mes_cos": ("float [-1,1]", "cos(2 pi mes / 12): armonico estacional anual"),
    "semi_sin": ("float [-1,1]", "sen(4 pi mes / 12): armonico semianual (efecto Russell-McPherron)"),
    "semi_cos": ("float [-1,1]", "cos(4 pi mes / 12): armonico semianual (efecto Russell-McPherron)"),
    "fase": ("{minimo, intermedio, maximo}", "Fase del ciclo por terciles del SN suavizado a 13 meses"),
    "fase_fisica": ("{minimo, intermedio, maximo}", "Fase por ventanas fijas del ciclo 24 (robustez)"),
    "SN_suave": ("float", "Numero de manchas suavizado a 13 meses (norma SIDC)"),
    "dias": ("int", "Dias transcurridos desde 1932-01-01 (columna original de GFZ)"),
    "dias_m": ("float", "Idem, referido al mediodia del dia UT"),
    "BSR": ("int", "Numero de rotacion solar de Bartels (periodos de 27 dias)"),
    "dB": ("int 1-27", "Dia dentro de la rotacion de Bartels"),
}


def escribir_diccionario(trihorario: pd.DataFrame, diario: pd.DataFrame) -> None:
    lineas = [
        "# Diccionario de variables",
        "",
        "Documento generado por `scripts/construir_dataset.py`. No debe editarse a mano:",
        "cualquier modificacion se pierde en la siguiente ejecucion del flujo.",
        "",
        "## Unidades y convenciones",
        "",
        "Todas las marcas temporales se expresan en tiempo universal (UT).",
        "",
        "El indice Kp carece de unidades y se define sobre una escala cuasi logaritmica,",
        "en pasos de un tercio entre 0 y 9. Su equivalente en escala lineal es `ap`, y la",
        "media diaria de este ultimo es `Ap`, ambos expresados en nanoteslas. La media",
        "aritmetica de Kp y la de ap no describen la misma magnitud, dado que la escala",
        "logaritmica comprime los eventos de mayor amplitud.",
        "",
        "La unidad de flujo solar (s.f.u.) equivale a 1e-22 W m^-2 Hz^-1. El umbral de",
        "tormenta geomagnetica se fija en Kp >= 5, valor que corresponde a la categoria G1",
        "o superior de la escala de NOAA.",
        "",
        "## `dataset_principal.csv` (una fila por intervalo de 3 h UT)",
        "",
        "| Variable | Tipo / rango | Descripcion |",
        "|---|---|---|",
    ]
    for col in trihorario.columns:
        tipo, desc = DESCRIPCIONES.get(col, ("-", "-"))
        lineas.append(f"| `{col}` | {tipo} | {desc} |")

    lineas += ["", "## `dataset_diario.csv` (una fila por dia UT)", "",
               "| Variable | Tipo / rango | Descripcion |", "|---|---|---|"]
    for col in diario.columns:
        tipo, desc = DESCRIPCIONES.get(col, ("-", "-"))
        lineas.append(f"| `{col}` | {tipo} | {desc} |")

    lineas += [
        "",
        "## Fuentes y licencias",
        "",
        "| Fuente | Contenido | Licencia | Cita |",
        "|---|---|---|---|",
        "| GFZ Potsdam, Observatorio de Niemegk | Kp, ap, Ap, SN, F10.7 diarios desde 1932 | CC BY 4.0 | Matzka et al. (2021), doi:10.1029/2020SW002641 |",
        "| WDC-SILSO, Real Observatorio de Belgica | Numero diario de manchas solares v2.0 | CC BY-NC 4.0 | Clette y Lefevre (2016), doi:10.1007/s11207-016-1014-y |",
        "",
        "La licencia CC BY-NC del numero de manchas solares restringe el uso comercial. El",
        "presente trabajo es academico y carece de fines de lucro, y ambas fuentes se citan",
        "en el informe y en el notebook.",
        "",
    ]
    (RAIZ / "data" / "DICCIONARIO.md").write_text("\n".join(lineas), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
