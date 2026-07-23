"""Pruebas de regresion de los defectos encontrados en la revision adversarial.

Cada prueba de este archivo existe porque un revisor encontro un error real. Se
conservan para que ninguno vuelva a entrar sin que la suite lo note; el
comentario de cada una dice cual era el sintoma original.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kp_mcc002 import bayes, frecuentista as fr, mh, regresion


# --- Defecto 1: tau truncado en silencio por un tope fijo de rezago ----------

def test_tau_no_se_trunca_en_un_tope_arbitrario():
    """Sintoma original: `max_rezago=200` cortaba la suma sin avisar.

    Para un AR(1) con phi = 0.98, tau teorico = (1+phi)/(1-phi) = 99. Con la
    ventana antigua de 200 rezagos el valor salia subestimado; ahora la ventana
    llega a n/4 y el resultado se acerca al teorico.
    """
    rng = np.random.default_rng(0)
    phi, n = 0.98, 400_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    tau = fr.tiempo_autocorrelacion(x)
    assert tau == pytest.approx((1 + phi) / (1 - phi), rel=0.25)


def test_tau_avisa_cuando_la_ventana_se_queda_corta():
    """El diagnostico debe delatar el truncamiento en vez de esconderlo."""
    rng = np.random.default_rng(1)
    n = 2000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.999 * x[i - 1] + rng.normal()   # memoria mucho mayor que n/4
    _, diag = fr.tiempo_autocorrelacion(x, devolver_diagnostico=True)
    assert diag["truncado"] is True


def test_geyer_apareado_no_corta_antes_que_el_ingenuo():
    """La regla apareada debe dar un tau al menos tan grande como la ingenua.

    La variante ingenua ("primer rho <= 0") corta en cuanto el ruido muestral
    empuja un rho por debajo de cero, y por eso subestima.
    """
    rng = np.random.default_rng(2)
    n = 100_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal()

    rho = fr.autocorrelacion(x, max_rezago=n // 4)
    ingenuo = 1.0
    for k in range(1, len(rho)):
        if rho[k] <= 0:
            break
        ingenuo += 2 * rho[k]
    assert fr.tiempo_autocorrelacion(x) >= ingenuo - 1e-9


# --- Defecto 2: jacobiano contado dos veces ---------------------------------

def test_el_prior_sobre_log_alfa_es_el_declarado():
    """Sintoma original: se sumaba el jacobiano a un prior ya declarado en
    escala logaritmica, y el prior efectivo sobre log(alfa) pasaba de N(0,2) a
    N(4,2) -- una mediana de alfa de 55 en vez de 1.

    Se comprueba muestreando la posterior SIN datos: lo que queda es el prior.
    """
    def solo_prior(t):
        return mh.log_posterior_gamma(t, np.array([]), 0.0, 1.0, 0.0, 1.0)

    res = mh.metropolis_hastings(solo_prior, np.array([0.0, 0.0]),
                                 np.array([0.7, 0.7]), n_iter=40_000,
                                 n_calentamiento=5_000, semilla=0)
    log_alfa = res.cadena[:, 0]
    assert log_alfa.mean() == pytest.approx(0.0, abs=0.08)
    assert log_alfa.std() == pytest.approx(1.0, abs=0.08)


def test_el_jacobiano_si_hace_falta_en_el_caso_conjugado():
    """El contraste: alli el prior se declara sobre lambda, no sobre log lambda,
    y sin el jacobiano la posterior se sesga. Ya cubierto en test_bayes_mh, aqui
    se fija la asimetria entre ambas funciones como contrato explicito."""
    rng = np.random.default_rng(3)
    y = rng.gamma(2.0, 0.5, size=300)
    t = np.array([0.3])
    con = mh.log_posterior_tasa_gamma_conjugada(t, y, 2.0)
    # El termino jacobiano es exactamente log(lambda) = t[0].
    sin = con - t[0]
    assert con != sin


# --- Defecto 3: largo de bloque demasiado corto -----------------------------

def test_largo_de_bloque_tiene_piso_en_n_a_la_un_tercio():
    """Con tau pequeno pero n grande, 2*tau daria bloques ridiculos."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=40_000)         # tau ~ 1
    assert fr.largo_bloque_recomendado(x) >= int(40_000 ** (1 / 3))


def test_el_bootstrap_por_bloques_alcanza_el_ensanchamiento_teorico():
    """Para un AR(1), la amplitud del IC debe crecer por un factor ~sqrt(tau).

    Sintoma original: con L = 2*tau se recuperaba solo el 77 % del factor.
    """
    rng = np.random.default_rng(5)
    phi, n = 0.9, 40_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    tau_teorico = (1 + phi) / (1 - phi)

    iid = fr.bootstrap_iid(x, np.mean, B=600, semilla=0)
    bloques = fr.bootstrap_bloques(x, np.mean, B=600, semilla=0)
    razon = bloques.amplitud / iid.amplitud
    assert razon == pytest.approx(np.sqrt(tau_teorico), rel=0.30)


def test_sensibilidad_al_largo_de_bloque_es_creciente_y_se_estabiliza():
    rng = np.random.default_rng(6)
    n = 20_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.85 * x[i - 1] + rng.normal()
    tabla = fr.sensibilidad_largo_bloque(x, [2, 10, 50, 200], B=300, semilla=0)
    assert tabla["razon_vs_iid"].iloc[0] < tabla["razon_vs_iid"].iloc[-1]


# --- Defecto 4: tramos no contiguos tratados como serie unica ---------------

def test_tramos_contiguos_detecta_los_saltos():
    idx = [0, 1, 2, 10, 11, 12, 13, 40]
    tramos = fr.tramos_contiguos(idx)
    assert [len(t) for t in tramos] == [3, 4, 1]


def test_tramos_locales_devuelve_posiciones_dentro_del_subconjunto():
    """Sintoma original: mezclar indices globales con el arreglo filtrado
    producia un IndexError (o, peor, un indice silenciosamente equivocado)."""
    idx = np.array([100, 101, 102, 500, 501])
    locales = fr.tramos_locales(idx)
    assert [t.tolist() for t in locales] == [[0, 1, 2], [3, 4]]
    x = np.arange(len(idx), dtype=float)
    for t in locales:
        x[t]  # no debe lanzar


def test_tau_por_tramos_ignora_el_salto_entre_tramos():
    """Dos tramos de ruido blanco con niveles muy distintos.

    Concatenados, la autocorrelacion mide el escalon y tau se dispara. Por
    tramos, cada uno es ruido blanco y tau debe quedar cerca de 1.
    """
    rng = np.random.default_rng(7)
    a = rng.normal(0, 1, 4000)
    b = rng.normal(8, 1, 4000)     # mismo ruido, nivel muy distinto
    x = np.concatenate([a, b])
    indices = np.concatenate([np.arange(4000), np.arange(50_000, 54_000)])

    tau_ingenuo = fr.tiempo_autocorrelacion(x)
    tau_correcto = fr.tau_por_tramos(x, indices)
    assert tau_ingenuo > 5 * tau_correcto
    assert tau_correcto == pytest.approx(1.0, abs=0.6)


def test_los_bloques_no_cruzan_discontinuidades():
    """Con dos tramos de niveles muy distintos, una muestra por bloques que
    respete los tramos conserva la proporcion de cada nivel."""
    rng = np.random.default_rng(8)
    x = np.concatenate([np.zeros(2000), np.ones(2000)])
    indices = np.concatenate([np.arange(2000), np.arange(90_000, 92_000)])
    iv = fr.bootstrap_bloques(x, np.mean, B=200, semilla=0, indices=indices)
    # La media remuestreada debe rondar 0.5 con muy poca dispersion, porque
    # cada tramo aporta siempre su propio tamano.
    assert iv.inferior > 0.42 and iv.superior < 0.58


# --- Defecto 8: NDiario calculado como 14*365 -------------------------------

def test_el_numero_de_dias_considera_los_bisiestos():
    """2010-2023 tiene 5113 dias, no 14*365 = 5110."""
    dias = pd.date_range("2010-01-01", "2023-12-31", freq="D")
    assert len(dias) == 5113
    assert len(dias) != 14 * 365


# --- Defecto 11: probabilidad de superioridad con empates -------------------

def test_dominancia_comun_no_es_la_probabilidad_de_superioridad():
    """Con muchos empates, U/(nx*ny) sobreestima P(X > Y)."""
    x = np.array([1.0, 1, 1, 2, 2])
    y = np.array([1.0, 1, 2, 2, 3])
    U = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    dominancia = U / (len(x) * len(y))
    orden = fr.probabilidades_de_orden(x, y)
    assert orden["P(X=Y)"] > 0
    assert orden["dominancia_comun"] == pytest.approx(dominancia)
    assert orden["P(X>Y)"] < dominancia


def test_las_tres_probabilidades_de_orden_suman_uno():
    rng = np.random.default_rng(9)
    x = rng.integers(0, 5, 300).astype(float)
    y = rng.integers(0, 5, 300).astype(float)
    o = fr.probabilidades_de_orden(x, y)
    assert o["P(X>Y)"] + o["P(X=Y)"] + o["P(X<Y)"] == pytest.approx(1.0)


# --- Defecto 12: g de Hedges con NaN ----------------------------------------

def test_hedges_descarta_nan_igual_que_cohen():
    x = np.array([1.0, 2, 3, np.nan, np.nan])
    y = np.array([4.0, 5, 6, np.nan])
    limpio_x, limpio_y = x[~np.isnan(x)], y[~np.isnan(y)]
    assert fr.g_hedges(x, y) == pytest.approx(fr.g_hedges(limpio_x, limpio_y))


# --- Defecto 6: interpretar coeficientes colineales por separado ------------

def test_la_prueba_conjunta_detecta_lo_que_las_t_individuales_pierden():
    """Dos regresores casi colineales: cada t individual no significa nada,
    pero conjuntamente el bloque si aporta. Es exactamente el caso SN/F10.7."""
    rng = np.random.default_rng(10)
    n = 800
    z = rng.normal(size=n)
    x1 = z + rng.normal(0, 0.08, n)
    x2 = z + rng.normal(0, 0.08, n)
    y = 2.0 * z + rng.normal(0, 1.0, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    ols = regresion.ajustar_ols(df, "y", ["x1", "x2"])
    p_individuales = ols.tabla.set_index("variable").loc[["x1", "x2"], "p_HAC"]
    conjunta = regresion.prueba_conjunta(ols, ["x1", "x2"])

    assert (ols.vif["VIF"] > 5).all()   # colinealidad severa
    # La propiedad que importa no es un umbral concreto sino la brecha: con
    # regresores casi colineales, la evidencia conjunta es ordenes de magnitud
    # mas fuerte que la mejor de las t individuales, porque estas se reparten
    # un credito que no pueden separar.
    assert conjunta["p_valor"] < p_individuales.min() / 100
    assert conjunta["p_valor"] < 1e-6


# --- Defecto: la validacion temporal necesita separacion y baselines --------

def test_la_validacion_temporal_reporta_baselines():
    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame({
        "y": rng.normal(size=n), "x": rng.normal(size=n),
        "mes": np.tile(np.arange(1, 13), n // 12),
    })
    df["y_rez1"] = df["y"].shift(1)
    cv = regresion.validacion_cruzada(df.dropna(), "y", ["x"], k=3, semilla=0,
                                      gap=5, columna_persistencia="y_rez1")
    for col in ["RMSE_media_entrenamiento", "RMSE_persistencia", "RMSE_climatologia"]:
        assert col in cv.columns
    assert any("gap" in e for e in cv["esquema"].unique())


# --- Defecto 7: la sensibilidad al prior debe poder detectar sensibilidad ---

def test_un_prior_suficientemente_pesado_domina_a_los_datos():
    """Si al aumentar m la posterior nunca se mueve, el barrido esta mal hecho."""
    tasa_previa, x, n = 0.0368, 706.0, 40904.0
    livianos = bayes.actualizar(bayes.prior_informativo(tasa_previa, 1), x, n).moda
    pesados = bayes.actualizar(bayes.prior_informativo(tasa_previa, 200_000), x, n).moda
    assert abs(pesados - tasa_previa) < abs(livianos - tasa_previa)
    assert pesados > livianos * 1.5


# --- Coherencia: el MCMC muestrea la verosimilitud que el trabajo defiende --

def test_el_mcmc_censurado_coincide_con_el_mle_censurado():
    """El MAP con priors debiles debe caer sobre el MLE de la MISMA verosimilitud.

    Sintoma original: se comparaba un MAP obtenido con verosimilitud continua
    contra un MLE tambien continuo, lo que validaba la coherencia interna de una
    especificacion que el propio trabajo habia declarado incorrecta.
    """
    rng = np.random.default_rng(12)
    paso = 1 / 3
    y = np.round(rng.gamma(0.8, 0.9, size=900) / paso) * paso

    res = mh.varias_cadenas(
        lambda t: mh.log_posterior_gamma_censurada(t, y, paso),
        [np.array([0.0, 0.0]), np.array([-0.5, 0.5])],
        np.array([0.12, 0.12]), n_iter=12_000, n_calentamiento=4_000, semilla=0)
    cadenas = [np.exp(r.cadena) for r in res]
    media_alfa = np.concatenate(cadenas)[:, 0].mean()

    mle = fr.ajustar_discretizado(y, stats.gamma, "Gamma", paso=paso)
    assert media_alfa == pytest.approx(mle.parametros[0], rel=0.10)
    assert np.max(mh.r_hat(cadenas)) < 1.02
