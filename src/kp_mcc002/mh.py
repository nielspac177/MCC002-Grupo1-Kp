"""Metropolis-Hastings implementado desde cero, con sus diagnosticos.

Por que hace falta un muestreador
---------------------------------
El modelo Beta-Binomial de `bayes.py` tiene posterior cerrada porque la Beta es
conjugada de la binomial. La distribucion Gamma no goza de ese privilegio: si
ponemos un prior sobre la forma alfa y la escala theta de una Gamma, la
posterior

    pi(alfa, theta | y) propto  prod_i Gamma_pdf(y_i; alfa, theta) * prior(alfa, theta)

no pertenece a ninguna familia conocida y su constante de normalizacion es una
integral bidimensional sin forma analitica. Metropolis-Hastings esquiva ese
problema: solo necesita la posterior **hasta una constante**.

El algoritmo
------------
Dado el estado actual x:
1. Proponer x' ~ q(x' | x). Usamos una caminata aleatoria gaussiana, que es
   simetrica: q(x'|x) = q(x|x').
2. Calcular la razon de aceptacion
       r = [pi(x') q(x|x')] / [pi(x) q(x'|x)]  =  pi(x') / pi(x)   (por simetria).
3. Aceptar x' con probabilidad min(1, r); en caso contrario, repetir x.

La cadena resultante tiene a pi como distribucion estacionaria. La demostracion
descansa en el balance detallado: la construccion garantiza
pi(x) P(x -> x') = pi(x') P(x' -> x), lo que implica que pi es invariante.

Detalles de implementacion que importan
---------------------------------------
* Se trabaja en escala logaritmica (log alfa, log theta) para que la caminata
  no proponga valores negativos de parametros que deben ser positivos. Ese
  cambio de variable exige el **jacobiano**: si x = log(alfa), entonces
  p_X(x) = p_A(e^x) * e^x, es decir hay que sumar log(alfa) + log(theta) a la
  log-posterior.
* Todo se acumula en logaritmos: comparar log(u) <= log(r) en vez de u <= r
  evita el desbordamiento a cero de las verosimilitudes de miles de datos.
* Se corren varias cadenas desde puntos de partida distintos para poder
  calcular R de Gelman-Rubin: una sola cadena que parece convergida puede estar
  atrapada en una region de la posterior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Nucleo del algoritmo
# ---------------------------------------------------------------------------

@dataclass
class ResultadoMH:
    cadena: np.ndarray          # (n_iter, d) despues del calentamiento
    cadena_completa: np.ndarray  # incluye calentamiento
    tasa_aceptacion: float
    log_post: np.ndarray
    escala_propuesta: np.ndarray
    n_calentamiento: int

    @property
    def dimension(self) -> int:
        return self.cadena.shape[1]


def metropolis_hastings(log_objetivo: Callable[[np.ndarray], float],
                        inicio: np.ndarray,
                        escala_propuesta: np.ndarray,
                        n_iter: int = 40_000,
                        n_calentamiento: int = 10_000,
                        semilla: int = 0,
                        adaptar: bool = True,
                        objetivo_aceptacion: float = 0.30) -> ResultadoMH:
    """Caminata aleatoria de Metropolis con propuesta gaussiana diagonal.

    Parameters
    ----------
    log_objetivo
        Funcion que devuelve el log de la densidad objetivo salvo constante.
        Debe devolver -inf fuera del soporte.
    inicio
        Punto inicial, de dimension d.
    escala_propuesta
        Desviaciones estandar de la propuesta, una por coordenada.
    adaptar
        Si es True, ajusta la escala durante el calentamiento para acercar la
        tasa de aceptacion a `objetivo_aceptacion` (0.44 es lo optimo en una
        dimension y 0.234 en muchas; 0.30 es un termino medio razonable para
        dos o tres parametros). La adaptacion se **congela** al terminar el
        calentamiento: una cadena que sigue adaptandose no es markoviana y sus
        muestras ya no provienen de la posterior.
    """
    rng = np.random.default_rng(semilla)
    x = np.asarray(inicio, dtype=float).copy()
    escala = np.asarray(escala_propuesta, dtype=float).copy()
    d = len(x)
    total = n_iter + n_calentamiento

    cadena = np.empty((total, d))
    logs = np.empty(total)
    lp = log_objetivo(x)
    if not np.isfinite(lp):
        raise ValueError("El punto inicial tiene densidad cero; elija otro.")

    aceptados = 0
    aceptados_ventana = 0
    ventana = 200

    for i in range(total):
        propuesta = x + rng.normal(0.0, escala)
        lp_prop = log_objetivo(propuesta)
        # log de la razon de aceptacion; la propuesta es simetrica, asi que
        # q se cancela y solo queda la diferencia de log-posteriores.
        log_r = lp_prop - lp
        if np.log(rng.random()) < log_r:
            x, lp = propuesta, lp_prop
            aceptados += 1
            aceptados_ventana += 1

        cadena[i] = x
        logs[i] = lp

        if adaptar and i < n_calentamiento and (i + 1) % ventana == 0:
            tasa = aceptados_ventana / ventana
            # Regla multiplicativa suave: subir la escala si se acepta mucho
            # (la cadena se mueve poco) y bajarla si se acepta poco.
            escala *= np.exp((tasa - objetivo_aceptacion))
            aceptados_ventana = 0

    return ResultadoMH(cadena=cadena[n_calentamiento:], cadena_completa=cadena,
                       tasa_aceptacion=aceptados / total, log_post=logs[n_calentamiento:],
                       escala_propuesta=escala, n_calentamiento=n_calentamiento)


def varias_cadenas(log_objetivo, inicios: list[np.ndarray], escala_propuesta,
                   n_iter: int = 40_000, n_calentamiento: int = 10_000,
                   semilla: int = 0, **kwargs) -> list[ResultadoMH]:
    """Corre m cadenas independientes desde puntos de partida dispersos."""
    return [metropolis_hastings(log_objetivo, ini, escala_propuesta, n_iter,
                                n_calentamiento, semilla + j, **kwargs)
            for j, ini in enumerate(inicios)]


# ---------------------------------------------------------------------------
# Diagnosticos de convergencia
# ---------------------------------------------------------------------------

def r_hat(cadenas: list[np.ndarray]) -> np.ndarray:
    """R de Gelman-Rubin con division de cadenas (split R-hat).

    Compara la varianza entre cadenas B con la varianza dentro de cadenas W:

        var_estimada = (n-1)/n * W + B/n ,     R = sqrt(var_estimada / W).

    Si las cadenas exploran la misma region, B es pequena y R tiende a 1. Se
    suele exigir R < 1.01. Partir cada cadena a la mitad detecta ademas las
    cadenas que se desplazan lentamente (tendencia interna), que un R-hat
    ingenuo no ve.
    """
    partidas = []
    for c in cadenas:
        c = np.atleast_2d(np.asarray(c))
        if c.shape[0] == 1:
            c = c.T
        mitad = c.shape[0] // 2
        partidas.append(c[:mitad])
        partidas.append(c[mitad: 2 * mitad])

    arr = np.stack(partidas)          # (m, n, d)
    m, n, d = arr.shape
    medias = arr.mean(axis=1)         # (m, d)
    W = arr.var(axis=1, ddof=1).mean(axis=0)
    B = n * medias.var(axis=0, ddof=1)
    var_est = (n - 1) / n * W + B / n
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.sqrt(var_est / W)
    return np.asarray(R)


def _tau_cadena(x: np.ndarray, max_rezago: int = 1000) -> float:
    """Tiempo de autocorrelacion integrado de una cadena escalar."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    denom = np.dot(x, x)
    if denom == 0:
        return 1.0
    K = min(max_rezago, n // 4)
    suma = 0.0
    for k in range(1, K):
        rho = np.dot(x[: n - k], x[k:]) / denom
        if rho <= 0:
            break
        suma += rho
    return float(1.0 + 2.0 * suma)


def tamano_efectivo(cadenas: list[np.ndarray]) -> np.ndarray:
    """Numero de muestras independientes equivalentes por parametro.

        ESS = m * n / tau

    Las muestras de MCMC estan correlacionadas por construccion: cada estado
    depende del anterior. ESS dice cuantas muestras verdaderamente
    independientes valen. Un ESS de 200 ya basta para estimar bien la media;
    para cuantiles extremos conviene mucho mas.
    """
    arr = np.stack([np.atleast_2d(np.asarray(c)) if np.asarray(c).ndim > 1
                    else np.asarray(c)[:, None] for c in cadenas])
    m, n, d = arr.shape
    ess = np.empty(d)
    for j in range(d):
        taus = [_tau_cadena(arr[i, :, j]) for i in range(m)]
        ess[j] = m * n / max(float(np.mean(taus)), 1.0)
    return ess


def error_montecarlo(cadenas: list[np.ndarray]) -> np.ndarray:
    """Error estandar de Monte Carlo de la media posterior: sd / sqrt(ESS)."""
    arr = np.concatenate([np.asarray(c) for c in cadenas], axis=0)
    return np.asarray(arr.std(axis=0, ddof=1) / np.sqrt(tamano_efectivo(cadenas)))


def resumen_posterior(cadenas: list[ResultadoMH] | list[np.ndarray],
                      nombres: list[str], nivel: float = 0.95) -> "object":
    """Tabla resumen de la posterior muestreada con sus diagnosticos."""
    import pandas as pd
    crudas = [c.cadena if isinstance(c, ResultadoMH) else np.asarray(c) for c in cadenas]
    todas = np.concatenate(crudas, axis=0)
    R = r_hat(crudas)
    ESS = tamano_efectivo(crudas)
    emc = error_montecarlo(crudas)
    alfa = (1 - nivel) / 2
    filas = []
    for j, nombre in enumerate(nombres):
        col = todas[:, j]
        filas.append({
            "parametro": nombre,
            "media": float(col.mean()),
            "desv_est": float(col.std(ddof=1)),
            "mediana": float(np.median(col)),
            "ic_inf": float(np.percentile(col, 100 * alfa)),
            "ic_sup": float(np.percentile(col, 100 * (1 - alfa))),
            "R_hat": float(R[j]),
            "ESS": float(ESS[j]),
            "error_MC": float(emc[j]),
        })
    return pd.DataFrame(filas)


def map_desde_cadena(resultados: list[ResultadoMH],
                     en_escala_natural: bool = False) -> np.ndarray:
    """Estado visitado con mayor log-posterior: aproximacion al MAP.

    No es el MAP exacto (eso exigiria optimizar), pero con cadenas largas es una
    aproximacion util y no requiere codigo adicional.

    Cuidado con **en que espacio** esta la moda
    -------------------------------------------
    La moda no es invariante ante cambios de variable: la moda de log(alfa) no
    es el logaritmo de la moda de alfa. Como la cadena se mueve en
    (log alfa, log theta), el argmax devuelve la moda **en esa escala**, que es
    lo que se reporta por defecto (y lo que corresponde comparar contra un MLE
    calculado en la misma parametrizacion).

    Con `en_escala_natural=True` se corrige por el jacobiano restando
    log alfa + log theta antes de maximizar, que da la moda de la posterior de
    (alfa, theta). Se ofrecen las dos porque confundirlas es un error sutil y
    frecuente, y en la sustentacion conviene poder decir cual se esta usando.
    """
    mejor_valor, mejor_estado = -np.inf, None
    for r in resultados:
        objetivo = r.log_post.copy()
        if en_escala_natural:
            objetivo = objetivo - r.cadena.sum(axis=1)
        i = int(np.argmax(objetivo))
        if objetivo[i] > mejor_valor:
            mejor_valor, mejor_estado = objetivo[i], r.cadena[i]
    return np.asarray(mejor_estado)


# ---------------------------------------------------------------------------
# Modelo objetivo: Gamma para el exceso de Kp en tormenta
# ---------------------------------------------------------------------------

def log_posterior_gamma(log_par: np.ndarray, y: np.ndarray,
                        media_log_alfa: float = 0.0, sd_log_alfa: float = 2.0,
                        media_log_theta: float = 0.0, sd_log_theta: float = 2.0) -> float:
    """Log-posterior de (log alfa, log theta) para y_i ~ Gamma(alfa, escala theta).

    Priors: normales sobre **log alfa** y **log theta**, es decir log-normales
    sobre los parametros. Con desviacion 2 en escala logaritmica, el prior dice
    "el orden de magnitud esta entre 10^-2 y 10^2, sin preferencia dentro de
    ese rango".

    Sobre el jacobiano: cuando NO va
    --------------------------------
    Aqui la cadena se mueve en u = log alfa, v = log theta, y **el prior ya
    esta especificado en esa misma escala**: `norm.logpdf(u, 0, 2)` es la
    densidad de u, no la de alfa. La posterior objetivo en (u, v) es
    directamente verosimilitud x prior, sin ningun termino adicional.

    Agregar el jacobiano u + v aqui seria un error: multiplicaria el prior por
    e^u e^v y el prior implicito sobre u dejaria de ser N(0, 2) para volverse
    N(sigma^2, sigma) = N(4, 2), o sea una mediana de alfa cercana a 55 en vez
    de 1. La regla general es simple: **el jacobiano corrige el cambio de
    variable de la densidad que uno escribio**, asi que solo hace falta si el
    prior se declaro sobre el parametro original.

    El caso contrario esta en `log_posterior_tasa_gamma_conjugada`, donde el
    prior se escribe como `gamma.logpdf(lam, ...)` -- una densidad sobre lambda
    -- y por eso alli el jacobiano si aparece.
    """
    log_alfa, log_theta = float(log_par[0]), float(log_par[1])
    if not (np.isfinite(log_alfa) and np.isfinite(log_theta)):
        return -np.inf
    if abs(log_alfa) > 20 or abs(log_theta) > 20:
        return -np.inf

    alfa, theta = np.exp(log_alfa), np.exp(log_theta)
    log_ver = float(np.sum(stats.gamma.logpdf(y, a=alfa, loc=0.0, scale=theta)))
    if not np.isfinite(log_ver):
        return -np.inf

    log_prior = (stats.norm.logpdf(log_alfa, media_log_alfa, sd_log_alfa)
                 + stats.norm.logpdf(log_theta, media_log_theta, sd_log_theta))
    return log_ver + log_prior


def log_posterior_gamma_censurada(log_par: np.ndarray, y_redondeado: np.ndarray,
                                  paso: float,
                                  media_log_alfa: float = 0.0, sd_log_alfa: float = 2.0,
                                  media_log_theta: float = 0.0, sd_log_theta: float = 2.0
                                  ) -> float:
    """Igual que la anterior, pero con la verosimilitud que corresponde al dato real.

    El bloque de ajustes parametricos concluye que tratar Kp como continuo es
    incorrecto: los valores estan redondeados a multiplos de 1/3, y la
    verosimilitud honesta es

        P(Y = y) = F(y + h) - F(y - h),   h = paso/2.

    Seria incoherente demostrar eso y despues muestrear la posterior de la
    verosimilitud que acabamos de descartar. Esta funcion es la version
    coherente: mismo prior, misma parametrizacion, verosimilitud correcta.

    La diferencia no es cosmetica. La forma alfa estimada con la verosimilitud
    continua ronda 1.45; con la censurada, 0.72. Son regimenes cualitativamente
    distintos: alfa > 1 implica una densidad con moda interior, alfa < 1 una
    densidad monotona decreciente.
    """
    log_alfa, log_theta = float(log_par[0]), float(log_par[1])
    if not (np.isfinite(log_alfa) and np.isfinite(log_theta)):
        return -np.inf
    if abs(log_alfa) > 20 or abs(log_theta) > 20:
        return -np.inf

    alfa, theta = np.exp(log_alfa), np.exp(log_theta)
    h = paso / 2.0
    superior = stats.gamma.cdf(y_redondeado + h, a=alfa, loc=0.0, scale=theta)
    inferior = stats.gamma.cdf(np.maximum(y_redondeado - h, 0.0), a=alfa,
                               loc=0.0, scale=theta)
    p = superior - inferior
    if np.any(p <= 0) or not np.all(np.isfinite(p)):
        return -np.inf

    log_ver = float(np.sum(np.log(p)))
    log_prior = (stats.norm.logpdf(log_alfa, media_log_alfa, sd_log_alfa)
                 + stats.norm.logpdf(log_theta, media_log_theta, sd_log_theta))
    return log_ver + log_prior


def log_posterior_tasa_gamma_conjugada(log_tasa: np.ndarray, y: np.ndarray, alfa_fijo: float,
                                       a0: float = 0.01, b0: float = 0.01) -> float:
    """Caso de control con solucion analitica, usado para validar el muestreador.

    Si alfa es conocido y la tasa lambda = 1/theta tiene prior Gamma(a0, b0),
    la posterior es exactamente

        lambda | y ~ Gamma(a0 + n*alfa,  tasa = b0 + sum(y)).

    La prueba unitaria compara los cuantiles de la cadena contra esa formula.
    Si el muestreador tuviera un error (jacobiano olvidado, razon de aceptacion
    invertida), la discrepancia aparece de inmediato.
    """
    lt = float(log_tasa[0])
    if not np.isfinite(lt) or abs(lt) > 30:
        return -np.inf
    lam = np.exp(lt)
    log_ver = float(np.sum(stats.gamma.logpdf(y, a=alfa_fijo, loc=0.0, scale=1.0 / lam)))
    log_prior = float(stats.gamma.logpdf(lam, a=a0, scale=1.0 / b0))
    if not np.isfinite(log_ver) or not np.isfinite(log_prior):
        return -np.inf
    return log_ver + log_prior + lt  # + lt = jacobiano de lambda = exp(lt)
