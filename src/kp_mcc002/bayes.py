"""Analisis bayesiano conjugado Beta-Binomial de la tasa de tormentas.

Planteamiento
-------------
Sea p la probabilidad de que un intervalo trihorario cualquiera de un anio
tenga Kp >= 5. Si los n intervalos del anio fueran independientes, el numero de
intervalos con tormenta seria

    X | p ~ Binomial(n, p).

Tomando como prior una Beta(alfa, beta), la posterior sale en forma cerrada:

    pi(p | x) proporcional a p^x (1-p)^(n-x) * p^(alfa-1) (1-p)^(beta-1)
             = p^(alfa+x-1) (1-p)^(beta+n-x-1),

es decir  p | x ~ Beta(alfa + x, beta + n - x).

Ese es todo el contenido de la conjugacion: la Beta es cerrada bajo la
verosimilitud binomial, y los parametros del prior se leen como "alfa exitos y
beta fracasos observados antes de mirar los datos". Por eso alfa + beta es el
tamano de muestra equivalente del prior, la magnitud que se manipula en el
analisis de sensibilidad.

Resumenes de la posterior
-------------------------
* MAP (moda):  (alfa+x-1) / (alfa+beta+n-2),  valido si alfa+x > 1 y beta+n-x > 1.
* Media:       (alfa+x) / (alfa+beta+n).
* Intervalo creible de colas iguales: cuantiles 2.5 % y 97.5 % de la posterior.
* HDI: el intervalo mas corto con 95 % de masa. Coincide con el anterior cuando
  la posterior es simetrica; difiere cuando es asimetrica, que es lo que ocurre
  con eventos raros.

Advertencia sobre la independencia
----------------------------------
Las tormentas duran horas o dias: los intervalos consecutivos estan
correlacionados y la binomial con n = numero de intervalos exagera la
informacion disponible. La funcion `verosimilitud_efectiva` reescala (x, n) al
tamano de muestra efectivo antes de actualizar. Es la diferencia entre un
intervalo creible que suena preciso y uno que es honesto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq


@dataclass(frozen=True)
class Beta:
    """Distribucion Beta(alfa, beta) con los resumenes que usa el informe."""
    alfa: float
    beta: float
    etiqueta: str = ""

    @property
    def media(self) -> float:
        return self.alfa / (self.alfa + self.beta)

    @property
    def varianza(self) -> float:
        a, b = self.alfa, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1))

    @property
    def desv_est(self) -> float:
        return float(np.sqrt(self.varianza))

    @property
    def tamano_equivalente(self) -> float:
        """alfa + beta: cuantas observaciones 'vale' esta distribucion."""
        return self.alfa + self.beta

    @property
    def moda(self) -> float:
        """Moda o MAP. Solo existe en el interior si alfa > 1 y beta > 1."""
        a, b = self.alfa, self.beta
        if a > 1 and b > 1:
            return (a - 1) / (a + b - 2)
        if a <= 1 and b > 1:
            return 0.0
        if a > 1 and b <= 1:
            return 1.0
        return float("nan")  # bimodal en 0 y 1

    def cuantil(self, q: float) -> float:
        return float(stats.beta.ppf(q, self.alfa, self.beta))

    def intervalo_colas_iguales(self, nivel: float = 0.95) -> tuple[float, float]:
        alfa_c = (1 - nivel) / 2
        return self.cuantil(alfa_c), self.cuantil(1 - alfa_c)

    def hdi(self, nivel: float = 0.95) -> tuple[float, float]:
        """Intervalo de maxima densidad posterior, el mas corto con esa masa.

        Se busca el nivel de densidad h tal que la region {p : f(p) >= h}
        acumule exactamente `nivel`. Para una Beta unimodal basta resolver una
        ecuacion escalar en el extremo inferior: hay que encontrar el `lo` cuya
        densidad iguala la del `hi` que deja la misma masa.
        """
        a, b = self.alfa, self.beta
        if not (a > 1 and b > 1):
            return self.intervalo_colas_iguales(nivel)

        def desajuste(lo: float) -> float:
            hi = stats.beta.ppf(stats.beta.cdf(lo, a, b) + nivel, a, b)
            return stats.beta.pdf(lo, a, b) - stats.beta.pdf(hi, a, b)

        lo_min = 1e-12
        lo_max = stats.beta.ppf(1 - nivel, a, b) - 1e-12
        try:
            lo = brentq(desajuste, lo_min, lo_max, xtol=1e-14)
        except ValueError:
            return self.intervalo_colas_iguales(nivel)
        hi = stats.beta.ppf(stats.beta.cdf(lo, a, b) + nivel, a, b)
        return float(lo), float(hi)

    def pdf(self, p) -> np.ndarray:
        return stats.beta.pdf(p, self.alfa, self.beta)

    def resumen(self, nivel: float = 0.95) -> dict:
        lo_ci, hi_ci = self.intervalo_colas_iguales(nivel)
        lo_hdi, hi_hdi = self.hdi(nivel)
        return {
            "prior_o_posterior": self.etiqueta,
            "alfa": self.alfa, "beta": self.beta,
            "media": self.media, "moda_MAP": self.moda, "desv_est": self.desv_est,
            "tamano_equivalente": self.tamano_equivalente,
            "ic_creible_inf": lo_ci, "ic_creible_sup": hi_ci,
            "hdi_inf": lo_hdi, "hdi_sup": hi_hdi,
            "nivel": nivel,
        }

    def __str__(self) -> str:
        lo, hi = self.intervalo_colas_iguales()
        return (f"Beta(a={self.alfa:.3f}, b={self.beta:.3f})  media={self.media:.5f}  "
                f"MAP={self.moda:.5f}  IC95%=[{lo:.5f}, {hi:.5f}]  {self.etiqueta}")


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def prior_jeffreys() -> Beta:
    """Beta(1/2, 1/2): prior de Jeffreys del modelo binomial.

    Es proporcional a la raiz de la informacion de Fisher, I(p) = n/[p(1-p)],
    de donde sqrt(I) ~ p^(-1/2)(1-p)^(-1/2). Su virtud es la invariancia ante
    reparametrizaciones: si el analisis se hiciera sobre el logit de p en vez
    de p, el prior transformado seria el prior de Jeffreys del logit. Vale
    apenas una observacion, asi que casi no compite con los datos.
    """
    return Beta(0.5, 0.5, "prior de Jeffreys Beta(1/2, 1/2)")


def prior_uniforme() -> Beta:
    """Beta(1, 1): uniforme en [0, 1] (prior de Bayes-Laplace)."""
    return Beta(1.0, 1.0, "prior uniforme Beta(1, 1)")


def prior_informativo(p_previo: float, tamano_equivalente: float, etiqueta: str = "") -> Beta:
    """Prior con media `p_previo` y peso `tamano_equivalente` observaciones.

    Se despeja de  media = alfa/(alfa+beta)  y  alfa+beta = m:
        alfa = m * p_previo,   beta = m * (1 - p_previo).

    El parametro m es la decision honesta del analisis: dice cuanta confianza
    tenemos en que el ciclo previo se parezca al actual. Elegir m igual al
    numero real de intervalos del ciclo previo seria afirmar que ambos ciclos
    son intercambiables, que es demasiado fuerte; por eso lo fijamos en un
    valor moderado y despues mostramos como cambia el resultado al variarlo.
    """
    if not 0 < p_previo < 1:
        raise ValueError("p_previo debe estar en (0, 1)")
    if tamano_equivalente <= 0:
        raise ValueError("el tamano equivalente debe ser positivo")
    etiqueta = etiqueta or f"prior informativo (media={p_previo:.4f}, m={tamano_equivalente:g})"
    return Beta(tamano_equivalente * p_previo, tamano_equivalente * (1 - p_previo), etiqueta)


# ---------------------------------------------------------------------------
# Actualizacion
# ---------------------------------------------------------------------------

def actualizar(prior: Beta, exitos: float, n: float, etiqueta: str = "") -> Beta:
    """Posterior conjugada: Beta(alfa + x, beta + n - x)."""
    if exitos < 0 or n < exitos:
        raise ValueError("se requiere 0 <= exitos <= n")
    etiqueta = etiqueta or f"posterior | x={exitos:.1f}, n={n:.1f}"
    return Beta(prior.alfa + exitos, prior.beta + (n - exitos), etiqueta)


def verosimilitud_efectiva(exitos: int, n: int, n_eff: float) -> tuple[float, float]:
    """Reescala (x, n) al tamano de muestra efectivo conservando la proporcion.

    Es una verosimilitud atenuada (power likelihood) con exponente n_eff/n:
    mantiene el estimador puntual x/n pero reduce la informacion aportada, que
    es exactamente lo que la autocorrelacion implica. La alternativa formal
    seria un modelo Beta-Binomial con sobredispersion o una cadena de Markov de
    dos estados; se comenta en las limitaciones del informe.
    """
    if n <= 0:
        raise ValueError("n debe ser positivo")
    factor = min(n_eff / n, 1.0)
    return exitos * factor, n * factor


# ---------------------------------------------------------------------------
# Sensibilidad al prior
# ---------------------------------------------------------------------------

def analisis_sensibilidad(priors: dict[str, Beta], exitos: float, n: float,
                          nivel: float = 0.95) -> pd.DataFrame:
    """Compara las posteriores que producen distintos priors sobre los mismos datos.

    La lectura correcta de esta tabla es doble. Si las posteriores casi
    coinciden, los datos dominan y la conclusion no depende de la creencia
    inicial. Si difieren, la conclusion es fragil y hay que decirlo, no elegir
    el prior que da el resultado deseado.
    """
    filas = []
    for nombre, prior in priors.items():
        post = actualizar(prior, exitos, n)
        fila = {"prior": nombre,
                "alfa_prior": prior.alfa, "beta_prior": prior.beta,
                "media_prior": prior.media, "m_prior": prior.tamano_equivalente}
        r = post.resumen(nivel)
        fila.update({"alfa_post": r["alfa"], "beta_post": r["beta"],
                     "media_post": r["media"], "MAP_post": r["moda_MAP"],
                     "ic_inf": r["ic_creible_inf"], "ic_sup": r["ic_creible_sup"],
                     "hdi_inf": r["hdi_inf"], "hdi_sup": r["hdi_sup"],
                     "amplitud_ic": r["ic_creible_sup"] - r["ic_creible_inf"]})
        filas.append(fila)
    return pd.DataFrame(filas)


def probabilidad_de_exceso(post: Beta, umbral: float) -> float:
    """P(p > umbral | datos). Una afirmacion que el enfoque frecuentista no permite.

    El intervalo de confianza no puede responder "cual es la probabilidad de que
    la tasa supere X"; la posterior si, porque trata al parametro como aleatorio.
    Esta es la diferencia conceptual concreta entre ambos marcos, mas alla de que
    los numeros salgan parecidos.
    """
    return float(stats.beta.sf(umbral, post.alfa, post.beta))


def comparar_dos_posteriores(post_a: Beta, post_b: Beta, n_sim: int = 200_000,
                             semilla: int = 0) -> dict:
    """P(p_a > p_b | datos) y distribucion de la diferencia, por Monte Carlo.

    Sirve para la pregunta central en version bayesiana: comparar la tasa de
    tormentas en maximo contra la de minimo solar sin recurrir a una prueba de
    hipotesis.
    """
    rng = np.random.default_rng(semilla)
    a = rng.beta(post_a.alfa, post_a.beta, size=n_sim)
    b = rng.beta(post_b.alfa, post_b.beta, size=n_sim)
    dif = a - b
    razon = np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    return {
        "P(p_a > p_b)": float(np.mean(a > b)),
        "diferencia_media": float(np.mean(dif)),
        "diferencia_ic95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
        "razon_mediana": float(np.nanmedian(razon)),
        "razon_ic95": [float(np.nanpercentile(razon, 2.5)), float(np.nanpercentile(razon, 97.5))],
        "n_simulaciones": n_sim,
    }
