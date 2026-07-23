"""Pruebas de integridad de los datos y de las piezas del flujo.

Estas pruebas son las que protegen contra el error silencioso: un corrimiento
de columnas al leer un archivo de ancho fijo, un rezago aplicado sobre un panel
con huecos, una fase asignada al mes equivocado. Ninguno de esos fallos lanza
una excepcion; todos cambian las conclusiones.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kp_mcc002 import ciclo, datos, limpieza, markov, regresion

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"

requiere_datos = pytest.mark.skipif(
    not (DIR_DATOS / "dataset_principal.csv").exists(),
    reason="ejecute antes: python scripts/descargar_datos.py && python scripts/construir_dataset.py")


@pytest.fixture(scope="module")
def paneles():
    tri = pd.read_csv(DIR_DATOS / "dataset_principal.csv",
                      parse_dates=["instante", "fecha"])
    dia = pd.read_csv(DIR_DATOS / "dataset_diario.csv", parse_dates=["fecha"])
    return tri, dia


# --- Integridad del panel ----------------------------------------------------

@requiere_datos
def test_la_ventana_tiene_exactamente_los_dias_esperados(paneles):
    """2010-2023: 14 anos con 3 bisiestos = 5113 dias = 40904 intervalos."""
    tri, dia = paneles
    assert len(dia) == 5113
    assert len(tri) == 5113 * 8 == 40904


@requiere_datos
def test_no_faltan_valores_de_kp(paneles):
    tri, _ = paneles
    assert tri["Kp"].isna().sum() == 0


@requiere_datos
def test_kp_esta_en_rango_y_es_multiplo_de_un_tercio(paneles):
    """Si las columnas se hubieran leido corridas, esto fallaria de inmediato."""
    tri, _ = paneles
    assert tri["Kp"].between(0, 9).all()
    # GFZ publica los valores redondeados a tres decimales (0.333 en vez de 1/3),
    # asi que la tolerancia debe absorber ese redondeo de 0.001 y nada mas.
    residuo = np.abs(tri["Kp"].to_numpy() * 3 - np.round(tri["Kp"].to_numpy() * 3))
    assert residuo.max() < 5e-3


@requiere_datos
def test_la_serie_trihoraria_es_continua_y_esta_ordenada(paneles):
    tri, _ = paneles
    saltos = tri["instante"].diff().dropna()
    assert (saltos == pd.Timedelta(hours=3)).all()


@requiere_datos
def test_kp_max_diario_coincide_con_el_maximo_de_los_ocho_intervalos(paneles):
    """Verificacion cruzada entre las dos granularidades del proyecto."""
    tri, dia = paneles
    recalculado = tri.groupby("fecha")["Kp"].max().reset_index(name="Kp_max_recalc")
    unido = dia[["fecha", "Kp_max"]].merge(recalculado, on="fecha")
    assert np.allclose(unido["Kp_max"], unido["Kp_max_recalc"])


@requiere_datos
def test_todos_los_valores_son_definitivos(paneles):
    """La ventana 2010-2023 debe ser integramente definitiva (D = 2)."""
    _, dia = paneles
    assert (dia["D"] == 2).all()


@requiere_datos
def test_la_bandera_de_tormenta_coincide_con_el_umbral(paneles):
    tri, _ = paneles
    assert (tri["tormenta"] == (tri["Kp"] >= datos.UMBRAL_TORMENTA).astype(int)).all()


# --- Fase del ciclo ----------------------------------------------------------

def test_suavizado_de_trece_meses_conserva_una_serie_constante():
    """Los pesos deben sumar 1: una constante se suaviza a si misma."""
    s = pd.Series(np.full(40, 7.0))
    suave = ciclo.suavizado_13_meses(s).dropna()
    assert np.allclose(suave, 7.0)


def test_suavizado_deja_nan_en_los_bordes():
    s = pd.Series(np.arange(30, dtype=float))
    suave = ciclo.suavizado_13_meses(s)
    assert suave[:6].isna().all() and suave[-6:].isna().all()
    assert suave[6:-6].notna().all()


def test_suavizado_es_simetrico_y_no_desfasa():
    """Sobre una serie lineal, el suavizado debe devolver el mismo valor central."""
    s = pd.Series(np.arange(40, dtype=float) * 2.5)
    suave = ciclo.suavizado_13_meses(s)
    assert suave[20] == pytest.approx(s[20])


@requiere_datos
def test_las_fases_particionan_la_ventana_en_terciles(paneles):
    tri, _ = paneles
    conteo = tri["fase"].value_counts()
    assert set(conteo.index) == {"minimo", "intermedio", "maximo"}
    # Terciles por mes: los tres grupos deben quedar casi iguales.
    assert conteo.max() / conteo.min() < 1.05


@requiere_datos
def test_la_fase_de_maximo_tiene_mas_manchas_que_la_de_minimo(paneles):
    """Comprobacion de cordura: si esto fallara, la clasificacion esta invertida."""
    _, dia = paneles
    assert (dia.loc[dia["fase"] == "maximo", "SN"].mean()
            > dia.loc[dia["fase"] == "minimo", "SN"].mean())


# --- Limpieza ----------------------------------------------------------------

def test_detecta_una_rafaga_de_radio_inyectada():
    fechas = pd.date_range("2015-01-01", periods=40, freq="D")
    df = pd.DataFrame({"fecha": fechas,
                       "F10_7obs": np.full(40, 100.0),
                       "F10_7adj": np.full(40, 100.0)})
    df.loc[20, ["F10_7obs", "F10_7adj"]] = 900.0
    limpio = limpieza.marcar_rafagas_f107(df)
    assert limpio.loc[20, "rafaga_f107"]
    assert bool(limpio["rafaga_f107"].sum() == 1)
    assert np.isnan(limpio.loc[20, "F10_7adj_limpio"])


def test_no_marca_variacion_solar_legitima():
    """Una subida gradual del ciclo no debe confundirse con una rafaga."""
    fechas = pd.date_range("2015-01-01", periods=60, freq="D")
    df = pd.DataFrame({"fecha": fechas,
                       "F10_7obs": np.linspace(80, 130, 60),
                       "F10_7adj": np.linspace(80, 130, 60)})
    limpio = limpieza.marcar_rafagas_f107(df)
    assert not limpio["rafaga_f107"].any()


# --- Rezagos -----------------------------------------------------------------

def test_el_rezago_falla_si_el_panel_tiene_huecos():
    """Proteccion contra el error silencioso mas peligroso del flujo."""
    fechas = pd.to_datetime(["2015-01-01", "2015-01-02", "2015-01-05"])
    df = pd.DataFrame({"fecha": fechas, "SN": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="huecos"):
        datos.agregar_columnas_rezagadas(df, [1], variables=("SN",))


def test_el_rezago_desplaza_en_la_direccion_correcta():
    """SN_rez1 en el dia t debe ser el SN del dia t-1, no del t+1."""
    fechas = pd.date_range("2015-01-01", periods=5, freq="D")
    df = pd.DataFrame({"fecha": fechas, "SN": [10.0, 20, 30, 40, 50]})
    salida = datos.agregar_columnas_rezagadas(df, [1], variables=("SN",))
    assert salida.loc[3, "SN_rez1"] == 30.0


def test_regla_de_newey_west_crece_con_la_muestra():
    assert regresion.rezago_newey_west(100) < regresion.rezago_newey_west(10_000)


# --- Cadena de Markov --------------------------------------------------------

def test_las_filas_de_la_matriz_de_transicion_suman_uno():
    rng = np.random.default_rng(0)
    kp = pd.Series(rng.choice([0.0, 3.5, 6.0], size=5000, p=[0.8, 0.15, 0.05]))
    _, P = markov.matriz_transicion(markov.discretizar(kp))
    assert np.allclose(P.sum(axis=1), 1.0)


def test_la_distribucion_estacionaria_es_punto_fijo():
    rng = np.random.default_rng(1)
    kp = pd.Series(rng.choice([0.0, 3.5, 6.0], size=20_000, p=[0.8, 0.15, 0.05]))
    _, P = markov.matriz_transicion(markov.discretizar(kp))
    pi = markov.distribucion_estacionaria(P)
    assert np.allclose(pi.to_numpy() @ P.to_numpy(), pi.to_numpy(), atol=1e-10)
    assert pi.sum() == pytest.approx(1.0)


def test_una_serie_independiente_no_rechaza_la_independencia():
    """Control negativo: sin memoria, chi-cuadrado no debe encontrar estructura."""
    rng = np.random.default_rng(2)
    kp = pd.Series(rng.choice([0.0, 3.5, 6.0], size=30_000, p=[0.8, 0.15, 0.05]))
    conteos, _ = markov.matriz_transicion(markov.discretizar(kp))
    assert markov.prueba_independencia(conteos)["p_valor"] > 0.01


def test_la_discretizacion_respeta_los_umbrales():
    kp = pd.Series([0.0, 2.999, 3.0, 4.999, 5.0, 9.0])
    estados = markov.discretizar(kp).tolist()
    assert estados == ["calma", "calma", "activo", "activo", "tormenta", "tormenta"]


@requiere_datos
def test_la_estacionaria_reproduce_la_distribucion_empirica(paneles):
    """Si la cadena de orden 1 describe bien la serie, ambas deben coincidir."""
    tri, _ = paneles
    res = markov.analisis_completo(tri["Kp"])
    assert np.allclose(res["estacionaria"].to_numpy(),
                       res["empirica"].to_numpy(), atol=1e-3)
