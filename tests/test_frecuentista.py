"""Pruebas de los procedimientos frecuentistas.

Estrategia: cada funcion escrita a mano se compara contra una implementacion de
referencia (statsmodels, scipy) o contra un caso con respuesta analitica
conocida. Escribir el codigo desde cero es didactico; verificarlo contra una
referencia es lo que lo vuelve confiable.
"""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from kp_mcc002 import frecuentista as fr


# --- Intervalos para una proporcion -----------------------------------------

@pytest.mark.parametrize("exitos,n", [(5, 100), (706, 40904), (0, 50), (49, 50), (1, 3)])
def test_wilson_coincide_con_statsmodels(exitos, n):
    """Nuestra formula de Wilson debe dar lo mismo que la referencia."""
    nuestro = fr.ic_wilson(exitos, n)
    lo, hi = proportion_confint(exitos, n, alpha=0.05, method="wilson")
    assert nuestro.inferior == pytest.approx(lo, abs=1e-10)
    assert nuestro.superior == pytest.approx(hi, abs=1e-10)


def test_wilson_no_se_sale_del_intervalo_unitario():
    """Con cero exitos, Wald puede dar un intervalo degenerado; Wilson no."""
    w = fr.ic_wilson(0, 200)
    assert 0.0 <= w.inferior < w.superior <= 1.0
    assert w.superior > 0  # sigue habiendo incertidumbre pese a no observar exitos


def test_wilson_con_n_efectivo_es_mas_ancho():
    """Menos informacion efectiva tiene que producir un intervalo mas ancho."""
    completo = fr.ic_wilson(706, 40904)
    efectivo = fr.ic_wilson(706, 40904, n_eff=9477)
    assert efectivo.amplitud > completo.amplitud


# --- Autocorrelacion y tamano efectivo --------------------------------------

def test_ruido_blanco_tiene_n_efectivo_cercano_a_n():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20_000)
    assert fr.n_efectivo(x) == pytest.approx(20_000, rel=0.20)


def test_ar1_reduce_el_n_efectivo_segun_la_teoria():
    """Para un AR(1) con parametro phi, tau = (1+phi)/(1-phi)."""
    rng = np.random.default_rng(1)
    phi, n = 0.8, 200_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    tau_teorico = (1 + phi) / (1 - phi)   # = 9
    assert fr.tiempo_autocorrelacion(x) == pytest.approx(tau_teorico, rel=0.15)


# --- Bootstrap ---------------------------------------------------------------

def test_bootstrap_iid_reproduce_el_error_estandar_analitico():
    """El bootstrap estima la variabilidad del estadistico *en esta muestra*.

    Por eso no se comprueba que el intervalo contenga la media poblacional (no
    tiene por que: eso solo ocurre en el 95 % de las muestras), sino que su
    semiamplitud coincida con 1.96 * s/sqrt(n), que es lo que el bootstrap
    debe reproducir cuando los datos son independientes.
    """
    rng = np.random.default_rng(2)
    x = rng.normal(loc=3.0, scale=1.0, size=2000)
    ic = fr.bootstrap_iid(x, np.mean, B=4000, semilla=0)
    assert ic.estimacion == pytest.approx(x.mean())
    assert ic.inferior < x.mean() < ic.superior
    semiamplitud_analitica = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert ic.amplitud / 2 == pytest.approx(semiamplitud_analitica, rel=0.08)


def test_bootstrap_cubre_la_media_verdadera_en_la_mayoria_de_muestras():
    """La propiedad correcta del intervalo: cobertura cercana al 95 %."""
    cubiertos = 0
    repeticiones = 60
    for s in range(repeticiones):
        rng = np.random.default_rng(1000 + s)
        x = rng.normal(loc=3.0, scale=1.0, size=400)
        ic = fr.bootstrap_iid(x, np.mean, B=400, semilla=s)
        cubiertos += ic.inferior < 3.0 < ic.superior
    assert cubiertos / repeticiones > 0.85


def test_bootstrap_por_bloques_es_mas_ancho_en_series_dependientes():
    """El punto pedagogico del proyecto, comprobado numericamente."""
    rng = np.random.default_rng(3)
    n = 20_000
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal()
    iid = fr.bootstrap_iid(x, np.mean, B=500, semilla=0)
    bloques = fr.bootstrap_bloques(x, np.mean, B=500, semilla=0)
    assert bloques.amplitud > 1.5 * iid.amplitud


def test_bootstrap_por_bloques_iguala_al_iid_si_no_hay_dependencia():
    rng = np.random.default_rng(4)
    x = rng.normal(size=5000)
    iid = fr.bootstrap_iid(x, np.mean, B=500, semilla=0)
    bloques = fr.bootstrap_bloques(x, np.mean, B=500, semilla=0, largo_bloque=1)
    assert bloques.amplitud == pytest.approx(iid.amplitud, rel=0.15)


# --- Tamanos de efecto -------------------------------------------------------

def test_d_de_cohen_en_caso_conocido():
    """Dos normales separadas por una desviacion estandar dan d = 1."""
    rng = np.random.default_rng(5)
    x = rng.normal(1.0, 1.0, 100_000)
    y = rng.normal(0.0, 1.0, 100_000)
    assert fr.d_cohen(x, y) == pytest.approx(1.0, abs=0.02)


def test_d_de_cohen_es_antisimetrico():
    x, y = [1.0, 2, 3, 4], [2.0, 3, 4, 5]
    assert fr.d_cohen(x, y) == pytest.approx(-fr.d_cohen(y, x))


def test_hedges_corrige_hacia_cero():
    x, y = [1.0, 2, 3], [4.0, 5, 6]
    assert abs(fr.g_hedges(x, y)) < abs(fr.d_cohen(x, y))


def test_rango_biserial_en_separacion_total():
    """Si todo x supera a todo y, la probabilidad de superioridad es 1 y r = 1."""
    x, y = np.arange(10, 20), np.arange(0, 10)
    U = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    assert fr.r_rango_biserial(U, len(x), len(y)) == pytest.approx(1.0)


def test_rango_biserial_es_cero_en_grupos_identicos():
    x = y = np.arange(50)
    U = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    assert fr.r_rango_biserial(U, len(x), len(y)) == pytest.approx(0.0)


# --- Pruebas de hipotesis ----------------------------------------------------

def test_welch_coincide_con_scipy():
    rng = np.random.default_rng(6)
    x, y = rng.normal(0, 1, 500), rng.normal(0.3, 2, 700)
    nuestro = fr.prueba_welch(x, y)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert nuestro.estadistico == pytest.approx(ref.statistic, rel=1e-10)
    assert nuestro.p_valor == pytest.approx(ref.pvalue, rel=1e-8)


def test_welch_con_n_efectivo_reduce_el_estadistico_en_series_dependientes():
    rng = np.random.default_rng(7)
    def ar1(phi, n, mu):
        x = np.empty(n); x[0] = rng.normal() + mu
        for i in range(1, n):
            x[i] = mu + phi * (x[i - 1] - mu) + rng.normal()
        return x
    x, y = ar1(0.85, 10_000, 0.2), ar1(0.85, 10_000, 0.0)
    normal = fr.prueba_welch(x, y)
    corregido = fr.prueba_welch(x, y, usar_n_efectivo=True)
    assert abs(corregido.estadistico) < abs(normal.estadistico)
    assert corregido.p_valor > normal.p_valor


def test_mannwhitney_coincide_con_scipy():
    rng = np.random.default_rng(8)
    x, y = rng.gamma(2, 1, 400), rng.gamma(2.4, 1, 350)
    nuestro = fr.prueba_mannwhitney(x, y)
    ref = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    assert nuestro.estadistico == pytest.approx(ref.statistic)
    assert nuestro.p_valor == pytest.approx(ref.pvalue)


# --- Ajustes por maxima verosimilitud ---------------------------------------

def test_mle_recupera_los_parametros_verdaderos():
    rng = np.random.default_rng(9)
    y = stats.gamma.rvs(a=1.5, scale=0.5, size=20_000, random_state=rng)
    aj = fr.ajustar_distribucion(y, stats.gamma, "Gamma", floc=0.0, B_ks=0)
    assert aj.parametros[0] == pytest.approx(1.5, rel=0.06)
    assert aj.parametros[2] == pytest.approx(0.5, rel=0.06)


def test_aic_cuenta_los_parametros_libres_correctamente():
    """Con floc fijo, la Gamma tiene 2 parametros libres: AIC = 4 - 2 logL."""
    rng = np.random.default_rng(10)
    y = stats.gamma.rvs(a=2.0, scale=1.0, size=500, random_state=rng)
    aj = fr.ajustar_distribucion(y, stats.gamma, "Gamma", floc=0.0, B_ks=0)
    assert aj.aic == pytest.approx(2 * 2 - 2 * aj.log_verosimilitud)


def test_bondad_de_ajuste_rechaza_una_familia_equivocada():
    """Datos claramente lognormales no deben pasar como Weibull."""
    rng = np.random.default_rng(11)
    y = stats.lognorm.rvs(s=1.2, scale=1.0, size=1500, random_state=rng)
    weibull = fr.ajustar_distribucion(y, stats.weibull_min, "Weibull", floc=0.0,
                                      B_ks=60, semilla=0)
    lognormal = fr.ajustar_distribucion(y, stats.lognorm, "Lognormal", floc=0.0,
                                        B_ks=60, semilla=0)
    assert lognormal.aic < weibull.aic
    assert lognormal.ks_estadistico < weibull.ks_estadistico


# --- Verosimilitud censurada por intervalo ----------------------------------

def test_ajuste_discretizado_recupera_parametros_de_datos_redondeados():
    """Este es el aporte metodologico del bloque de ajustes: al redondear los
    datos, el MLE continuo se sesga y el censurado por intervalo no."""
    rng = np.random.default_rng(12)
    paso = 1 / 3
    y = stats.gamma.rvs(a=1.4, scale=0.6, size=8000, random_state=rng)
    y_red = np.round(y / paso) * paso

    censurado = fr.ajustar_discretizado(y_red, stats.gamma, "Gamma", paso=paso)
    continuo = stats.gamma.fit(y_red + paso / 2, floc=0.0)

    error_censurado = abs(censurado.parametros[0] - 1.4) + abs(censurado.parametros[2] - 0.6)
    error_continuo = abs(continuo[0] - 1.4) + abs(continuo[2] - 0.6)
    assert error_censurado < error_continuo


def test_ajuste_discretizado_admite_ceros_exactos():
    """La celda del cero es [0 - h, 0 + h], perfectamente valida: no hace falta
    ningun desplazamiento artificial para evitar log(0)."""
    rng = np.random.default_rng(13)
    paso = 1 / 3
    y = np.round(stats.gamma.rvs(a=0.8, scale=0.5, size=1000,
                                 random_state=rng) / paso) * paso
    assert (y == 0).sum() > 0
    aj = fr.ajustar_discretizado(y, stats.gamma, "Gamma", paso=paso)
    assert np.isfinite(aj.log_verosimilitud)


# --- Descriptivos ------------------------------------------------------------

def test_resumen_reporta_la_forma_de_la_normal():
    rng = np.random.default_rng(14)
    x = rng.normal(size=200_000)
    r = fr.resumen(x)
    assert r["asimetria"] == pytest.approx(0.0, abs=0.03)
    assert r["curtosis_exceso"] == pytest.approx(0.0, abs=0.05)
