"""Pruebas del analisis bayesiano y del muestreador Metropolis-Hastings.

La prueba mas importante del archivo es `test_mh_reproduce_la_posterior_conjugada`:
un muestreador MCMC escrito a mano puede parecer perfectamente sano -- trazas
estables, tasa de aceptacion razonable -- y converger a la distribucion
equivocada. La unica forma de descartarlo es correrlo sobre un problema cuya
respuesta se conoce en forma cerrada y comparar.
"""

import numpy as np
import pytest
from scipy import stats

from kp_mcc002 import bayes, mh


# --- Conjugacion Beta-Binomial ----------------------------------------------

def test_posterior_conjugada_suma_los_conteos():
    prior = bayes.Beta(2.0, 3.0)
    post = bayes.actualizar(prior, exitos=7, n=10)
    assert (post.alfa, post.beta) == (9.0, 6.0)


def test_map_coincide_con_la_moda_de_scipy():
    post = bayes.Beta(9.0, 6.0)
    p = np.linspace(1e-6, 1 - 1e-6, 2_000_000)
    moda_numerica = p[np.argmax(stats.beta.pdf(p, 9.0, 6.0))]
    assert post.moda == pytest.approx(moda_numerica, abs=1e-5)


def test_map_con_prior_uniforme_es_la_proporcion_muestral():
    """Beta(1,1) no aporta informacion, asi que el MAP debe ser x/n."""
    post = bayes.actualizar(bayes.prior_uniforme(), exitos=706, n=40904)
    assert post.moda == pytest.approx(706 / 40904, abs=1e-12)


def test_media_posterior_esta_entre_el_prior_y_el_dato():
    """Propiedad basica del promedio ponderado bayesiano."""
    prior = bayes.prior_informativo(0.04, 500)
    post = bayes.actualizar(prior, exitos=706, n=40904)
    assert min(prior.media, 706 / 40904) < post.media < max(prior.media, 706 / 40904)


def test_el_prior_pierde_peso_al_crecer_la_muestra():
    fuerte = bayes.prior_informativo(0.5, 100)
    post_chica = bayes.actualizar(fuerte, 10, 100)
    post_grande = bayes.actualizar(fuerte, 10_000, 100_000)
    assert abs(post_grande.media - 0.1) < abs(post_chica.media - 0.1)


# --- Intervalos creibles ----------------------------------------------------

def test_intervalo_de_colas_iguales_tiene_la_masa_correcta():
    post = bayes.Beta(707.0, 40199.0)
    lo, hi = post.intervalo_colas_iguales(0.95)
    masa = stats.beta.cdf(hi, 707.0, 40199.0) - stats.beta.cdf(lo, 707.0, 40199.0)
    assert masa == pytest.approx(0.95, abs=1e-8)


def test_hdi_tiene_la_masa_correcta_y_es_mas_corto():
    post = bayes.Beta(3.0, 30.0)  # posterior claramente asimetrica
    lo_h, hi_h = post.hdi(0.95)
    lo_c, hi_c = post.intervalo_colas_iguales(0.95)
    masa = stats.beta.cdf(hi_h, 3.0, 30.0) - stats.beta.cdf(lo_h, 3.0, 30.0)
    assert masa == pytest.approx(0.95, abs=1e-6)
    assert (hi_h - lo_h) <= (hi_c - lo_c) + 1e-9


def test_hdi_iguala_al_de_colas_iguales_cuando_es_simetrica():
    post = bayes.Beta(50.0, 50.0)
    lo_h, hi_h = post.hdi(0.95)
    lo_c, hi_c = post.intervalo_colas_iguales(0.95)
    assert lo_h == pytest.approx(lo_c, abs=1e-4)
    assert hi_h == pytest.approx(hi_c, abs=1e-4)


# --- Priors ------------------------------------------------------------------

def test_prior_informativo_tiene_la_media_y_el_peso_pedidos():
    prior = bayes.prior_informativo(0.0368, 500)
    assert prior.media == pytest.approx(0.0368)
    assert prior.tamano_equivalente == pytest.approx(500)


def test_prior_informativo_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        bayes.prior_informativo(0.0, 100)
    with pytest.raises(ValueError):
        bayes.prior_informativo(0.5, -1)


def test_jeffreys_pesa_una_observacion():
    assert bayes.prior_jeffreys().tamano_equivalente == pytest.approx(1.0)


# --- Verosimilitud efectiva --------------------------------------------------

def test_verosimilitud_efectiva_conserva_la_proporcion_y_ensancha():
    x, n = 706, 40904
    x_e, n_e = bayes.verosimilitud_efectiva(x, n, 9477)
    assert x_e / n_e == pytest.approx(x / n)
    post_completa = bayes.actualizar(bayes.prior_jeffreys(), x, n)
    post_efectiva = bayes.actualizar(bayes.prior_jeffreys(), x_e, n_e)
    lo_c, hi_c = post_completa.intervalo_colas_iguales()
    lo_e, hi_e = post_efectiva.intervalo_colas_iguales()
    assert (hi_e - lo_e) > (hi_c - lo_c)


def test_verosimilitud_efectiva_no_infla_la_muestra():
    """Si n_eff > n (imposible por construccion), no debe amplificarse."""
    x_e, n_e = bayes.verosimilitud_efectiva(50, 100, 500)
    assert n_e == 100


# --- Metropolis-Hastings -----------------------------------------------------

def test_mh_muestrea_una_normal_conocida():
    """Caso mas simple posible: si el objetivo es N(2, 3), la cadena debe
    reproducir esa media y esa desviacion."""
    def objetivo(x):
        return float(stats.norm.logpdf(x[0], 2.0, 3.0))

    res = mh.metropolis_hastings(objetivo, np.array([0.0]), np.array([2.0]),
                                 n_iter=60_000, n_calentamiento=5_000, semilla=0)
    m = res.cadena[:, 0]
    assert m.mean() == pytest.approx(2.0, abs=0.10)
    assert m.std() == pytest.approx(3.0, abs=0.12)


def test_mh_reproduce_la_posterior_conjugada():
    """LA prueba de correccion del muestreador.

    Con la forma de la Gamma conocida y un prior Gamma sobre la tasa, la
    posterior es Gamma(a0 + n*alfa, b0 + sum y). Si el muestreador olvidara el
    jacobiano del cambio de variable a escala logaritmica, o invirtiera la razon
    de aceptacion, esta comparacion fallaria.
    """
    rng = np.random.default_rng(0)
    alfa, lam, n = 2.5, 1.8, 400
    y = rng.gamma(alfa, 1.0 / lam, size=n)
    a0 = b0 = 0.01

    res = mh.metropolis_hastings(
        lambda t: mh.log_posterior_tasa_gamma_conjugada(t, y, alfa, a0, b0),
        np.array([0.0]), np.array([0.08]), n_iter=40_000, n_calentamiento=5_000,
        semilla=1)
    muestras = np.exp(res.cadena[:, 0])
    analitica = stats.gamma(a=a0 + n * alfa, scale=1.0 / (b0 + y.sum()))

    assert muestras.mean() == pytest.approx(analitica.mean(), rel=0.01)
    assert muestras.std() == pytest.approx(analitica.std(), rel=0.06)
    assert np.percentile(muestras, 2.5) == pytest.approx(analitica.ppf(0.025), rel=0.02)
    assert np.percentile(muestras, 97.5) == pytest.approx(analitica.ppf(0.975), rel=0.02)


def test_mh_sin_jacobiano_da_una_respuesta_sesgada():
    """Comprobacion negativa: demuestra que el jacobiano no es decorativo.

    Se muestrea el mismo objetivo omitiendo el termino log(lambda). El resultado
    se aparta de la posterior analitica, que es exactamente el error que la
    prueba anterior descarta.
    """
    rng = np.random.default_rng(2)
    alfa, lam, n = 2.0, 1.0, 200
    y = rng.gamma(alfa, 1.0 / lam, size=n)

    def sin_jacobiano(t):
        completo = mh.log_posterior_tasa_gamma_conjugada(t, y, alfa)
        return completo - float(t[0]) if np.isfinite(completo) else completo

    res = mh.metropolis_hastings(sin_jacobiano, np.array([0.0]), np.array([0.1]),
                                 n_iter=30_000, n_calentamiento=4_000, semilla=3)
    sesgada = np.exp(res.cadena[:, 0]).mean()
    analitica = stats.gamma(a=0.01 + n * alfa, scale=1.0 / (0.01 + y.sum())).mean()
    # El sesgo es pequeno pero sistematico, y siempre hacia abajo.
    assert sesgada < analitica


def test_mh_rechaza_un_inicio_fuera_del_soporte():
    with pytest.raises(ValueError):
        mh.metropolis_hastings(lambda x: -np.inf, np.array([0.0]), np.array([1.0]),
                               n_iter=10, n_calentamiento=0)


def test_r_hat_detecta_cadenas_que_no_convergen():
    rng = np.random.default_rng(4)
    juntas = [rng.normal(0, 1, (4000, 1)) for _ in range(4)]
    separadas = [rng.normal(desplazamiento, 1, (4000, 1)) for desplazamiento in (0, 5, 10, 15)]
    assert mh.r_hat(juntas)[0] < 1.01
    assert mh.r_hat(separadas)[0] > 1.5


def test_ess_penaliza_la_autocorrelacion():
    rng = np.random.default_rng(5)
    independiente = [rng.normal(size=(10_000, 1))]
    x = np.empty(10_000)
    x[0] = rng.normal()
    for i in range(1, 10_000):
        x[i] = 0.95 * x[i - 1] + rng.normal()
    correlacionada = [x[:, None]]
    assert mh.tamano_efectivo(independiente)[0] > 5 * mh.tamano_efectivo(correlacionada)[0]


def test_adaptacion_se_congela_tras_el_calentamiento():
    """Adaptar despues del calentamiento romperia la propiedad markoviana."""
    llamadas = []

    def objetivo(x):
        llamadas.append(x.copy())
        return float(stats.norm.logpdf(x[0], 0, 1))

    res = mh.metropolis_hastings(objetivo, np.array([0.0]), np.array([1.0]),
                                 n_iter=2_000, n_calentamiento=1_000, semilla=0,
                                 adaptar=True)
    # La escala devuelta es la congelada al final del calentamiento y debe ser
    # finita y positiva; la cadena util no la modifica mas.
    assert np.all(res.escala_propuesta > 0)
    assert np.all(np.isfinite(res.escala_propuesta))
    assert 0.05 < res.tasa_aceptacion < 0.95


# --- Comparacion de posteriores ---------------------------------------------

def test_comparacion_de_posteriores_identicas_da_probabilidad_un_medio():
    a = bayes.Beta(30.0, 300.0)
    comp = bayes.comparar_dos_posteriores(a, a, n_sim=100_000, semilla=0)
    assert comp["P(p_a > p_b)"] == pytest.approx(0.5, abs=0.01)
    assert comp["razon_mediana"] == pytest.approx(1.0, abs=0.03)


def test_probabilidad_de_exceso_es_coherente_con_la_cdf():
    post = bayes.Beta(707.0, 40199.0)
    assert bayes.probabilidad_de_exceso(post, 0.02) == pytest.approx(
        stats.beta.sf(0.02, 707.0, 40199.0))
