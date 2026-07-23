"""Inferencia frecuentista: intervalos, pruebas de hipotesis y ajustes MLE.

Casi todo aqui esta escrito desde cero aunque exista en `statsmodels`. La razon
es didactica: en la sustentacion hay que poder derivar el intervalo de Wilson o
explicar por que el bootstrap por bloques da un intervalo mas ancho que el
bootstrap ingenuo, y eso se aprende escribiendo la formula, no llamandola.
Cuando existe una implementacion de referencia, las pruebas unitarias de
`tests/` comparan la nuestra contra ella.

El hilo conductor del modulo es un problema concreto: **el indice Kp esta
autocorrelacionado**. Una tormenta geomagnetica dura entre uno y tres dias, de
modo que intervalos trihorarios consecutivos no son observaciones
independientes. Todo metodo que suponga independencia (Wilson, bootstrap iid,
t de Welch) subestima la incertidumbre. Por eso cada procedimiento clasico
viene acompanado de su version corregida.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Autocorrelacion y tamano de muestra efectivo
# ---------------------------------------------------------------------------

def autocorrelacion(x: Sequence[float], max_rezago: int = 50) -> np.ndarray:
    """Funcion de autocorrelacion muestral rho(k) para k = 0..max_rezago."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    denom = np.dot(x, x)
    if denom == 0:
        return np.zeros(max_rezago + 1)
    return np.array([np.dot(x[: n - k], x[k:]) / denom for k in range(max_rezago + 1)])


def tiempo_autocorrelacion(x: Sequence[float], max_rezago: int | None = None,
                           devolver_diagnostico: bool = False):
    """Tiempo de autocorrelacion integrado tau = 1 + 2 * sum_k rho(k).

    Regla de truncamiento
    ---------------------
    Se usa la **secuencia inicial positiva de Geyer (1992)** en su forma
    correcta: la suma no se corta en el primer rho(k) <= 0 individual, sino en
    la primera suma apareada

        Gamma_k = rho(2k) + rho(2k+1)

    que resulta no positiva. Para una cadena reversible, Gamma_k es
    teoricamente positiva y decreciente; cortar en cada rho individual (la
    variante ingenua) trunca antes de tiempo y **subestima** tau, porque el
    ruido muestral hace que algun rho cruce cero prematuramente.

    Truncamiento por falta de datos
    -------------------------------
    La ventana llega hasta n//4. Si la secuencia sigue siendo positiva al
    llegar al borde, tau esta **subestimado** y no hay forma de saber por
    cuanto: la serie tiene mas memoria de la que la muestra permite medir. En
    ese caso se marca `truncado=True`, y quien use el resultado debe saber que
    trabaja con una cota inferior de la dependencia (y por lo tanto con una
    cota superior del tamano de muestra efectivo).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    tope = min(max_rezago, n // 4) if max_rezago else n // 4
    tope = max(tope, 2)
    rho = autocorrelacion(x, max_rezago=tope)

    suma = 0.0
    truncado = True
    k = 1
    while k + 1 < len(rho):
        gamma = rho[k] + rho[k + 1]
        if gamma <= 0:
            truncado = False
            break
        suma += gamma
        k += 2

    tau = float(1.0 + 2.0 * suma)
    if devolver_diagnostico:
        return tau, {"truncado": truncado, "rezago_maximo": tope,
                     "rho_en_el_tope": float(rho[-1]), "n": n}
    return tau


def n_efectivo(x: Sequence[float], max_rezago: int | None = None,
               devolver_diagnostico: bool = False):
    """Tamano de muestra efectivo n_eff = n / tau.

    Interpretacion: si n_eff = n/4, las 40 904 observaciones trihorarias
    contienen tanta informacion como unas 10 000 observaciones independientes.
    Los intervalos de confianza deben ensancharse por el factor sqrt(n/n_eff).

    Si el calculo de tau se trunco por falta de datos, n_eff es una **cota
    superior**: la muestra contiene aun menos informacion independiente.
    """
    n = len(np.asarray(x))
    tau, diag = tiempo_autocorrelacion(x, max_rezago, devolver_diagnostico=True)
    n_eff = float(n / max(tau, 1.0))
    if devolver_diagnostico:
        return n_eff, {**diag, "tau": tau}
    return n_eff


def tramos_contiguos(indices: Sequence[int]) -> list[np.ndarray]:
    """Parte una lista de indices en tramos consecutivos sin saltos.

    Hace falta porque las fases del ciclo solar **no son intervalos de tiempo
    contiguos**: la fase de maximo son cuatro tramos separados por hasta siete
    anios. Concatenarlos y tratarlos como una serie unica introduce dos
    artefactos: la autocorrelacion mide el salto de nivel entre tramos en vez
    de la memoria fisica de las tormentas, y el bootstrap por bloques construye
    bloques que cruzan discontinuidades de anios.
    """
    idx = np.asarray(indices, dtype=int)
    if len(idx) == 0:
        return []
    cortes = np.where(np.diff(idx) != 1)[0] + 1
    return [t for t in np.split(idx, cortes) if len(t) > 0]


def tramos_locales(indices: Sequence[int]) -> list[np.ndarray]:
    """Tramos contiguos expresados como posiciones dentro del arreglo filtrado.

    `tramos_contiguos` devuelve indices de la serie original (0..40903); para
    indexar el subconjunto ya filtrado hacen falta posiciones locales
    (0..len(subconjunto)-1). Esta funcion hace esa traduccion, que es la fuente
    silenciosa de errores fuera de rango al mezclar ambos sistemas.
    """
    idx = np.asarray(indices, dtype=int)
    if len(idx) == 0:
        return []
    cortes = np.where(np.diff(idx) != 1)[0] + 1
    return [t for t in np.split(np.arange(len(idx)), cortes) if len(t) > 0]


def tau_por_tramos(x: Sequence[float], indices: Sequence[int],
                   minimo_por_tramo: int = 100) -> float:
    """Tiempo de autocorrelacion promediado sobre tramos temporalmente contiguos.

    Cada tramo aporta su propio tau, ponderado por su longitud. Los tramos
    demasiado cortos para estimar una autocorrelacion se descartan (con menos
    de ~100 puntos la estimacion es puro ruido).

    `x` es el subconjunto ya filtrado e `indices` son sus posiciones en la
    serie original, que es lo que permite detectar los saltos temporales.
    """
    x = np.asarray(x, dtype=float)
    taus, pesos = [], []
    for tramo in tramos_locales(indices):
        if len(tramo) < minimo_por_tramo:
            continue
        taus.append(tiempo_autocorrelacion(x[tramo]))
        pesos.append(len(tramo))
    if not taus:
        return tiempo_autocorrelacion(x)
    return float(np.average(taus, weights=pesos))


# ---------------------------------------------------------------------------
# 2. Intervalos de confianza para una proporcion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Intervalo:
    """Intervalo con su estimacion puntual y el metodo que lo produjo."""
    estimacion: float
    inferior: float
    superior: float
    metodo: str
    nivel: float = 0.95

    @property
    def amplitud(self) -> float:
        return self.superior - self.inferior

    def como_dict(self) -> dict:
        d = asdict(self)
        d["amplitud"] = self.amplitud
        return d

    def __str__(self) -> str:
        return (f"{self.estimacion:.5f}  IC{self.nivel:.0%} "
                f"[{self.inferior:.5f}, {self.superior:.5f}]  ({self.metodo})")


def ic_wilson(exitos: int, n: int, nivel: float = 0.95, n_eff: float | None = None) -> Intervalo:
    """Intervalo de Wilson para una proporcion binomial.

    Se obtiene invirtiendo la prueba de puntuacion: se buscan los valores de p
    que satisfacen |p_hat - p| / sqrt(p(1-p)/n) = z. Resolviendo la cuadratica,

        centro = (p_hat + z^2/2n) / (1 + z^2/n)
        radio  = z/(1 + z^2/n) * sqrt( p_hat(1-p_hat)/n + z^2/(4n^2) )

    A diferencia del intervalo de Wald, nunca se sale de [0, 1] y sigue siendo
    razonable cuando el numero de exitos es pequeno, que es exactamente nuestro
    caso: las tormentas son eventos raros (menos del 2 % de los intervalos).

    Si se pasa `n_eff`, la varianza se calcula con el tamano efectivo mientras
    que la estimacion puntual conserva todos los datos. Asi el intervalo refleja
    que las horas consecutivas estan correlacionadas.
    """
    if n <= 0:
        raise ValueError("n debe ser positivo")
    p_hat = exitos / n
    n_var = float(n if n_eff is None else n_eff)
    z = stats.norm.ppf(0.5 + nivel / 2)
    denom = 1 + z**2 / n_var
    centro = (p_hat + z**2 / (2 * n_var)) / denom
    radio = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n_var + z**2 / (4 * n_var**2))
    etiqueta = "Wilson" if n_eff is None else "Wilson (n efectivo)"
    return Intervalo(p_hat, float(max(0.0, centro - radio)),
                     float(min(1.0, centro + radio)), etiqueta, nivel)


def ic_wald(exitos: int, n: int, nivel: float = 0.95) -> Intervalo:
    """Intervalo de Wald (normal). Se incluye solo para mostrar su deficiencia."""
    p_hat = exitos / n
    z = stats.norm.ppf(0.5 + nivel / 2)
    radio = z * np.sqrt(p_hat * (1 - p_hat) / n)
    return Intervalo(p_hat, float(p_hat - radio), float(p_hat + radio), "Wald", nivel)


# ---------------------------------------------------------------------------
# 3. Intervalos de confianza analiticos para una media
# ---------------------------------------------------------------------------

def ic_t_media(x: Sequence[float], nivel: float = 0.95, n_eff: float | None = None) -> Intervalo:
    """Intervalo t de Student para la media, con correccion opcional por n_eff."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    media = float(x.mean())
    s = float(x.std(ddof=1))
    n_var = float(n if n_eff is None else n_eff)
    gl = max(n_var - 1, 1)
    t = stats.t.ppf(0.5 + nivel / 2, df=gl)
    radio = t * s / np.sqrt(n_var)
    etiqueta = "t de Student" if n_eff is None else "t de Student (n efectivo)"
    return Intervalo(media, media - radio, media + radio, etiqueta, nivel)


# ---------------------------------------------------------------------------
# 4. Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_iid(x: Sequence[float], estadistico: Callable[[np.ndarray], float] = np.mean,
                  B: int = 5000, nivel: float = 0.95, semilla: int = 0) -> Intervalo:
    """Bootstrap por percentiles remuestreando observaciones individuales.

    Supone independencia. Sobre una serie autocorrelacionada produce intervalos
    demasiado angostos, y el contraste con `bootstrap_bloques` deja ver por
    cuanto.
    """
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    muestras = np.empty(B)
    for b in range(B):
        muestras[b] = estadistico(rng.choice(x, size=n, replace=True))
    alfa = (1 - nivel) / 2
    lo, hi = np.percentile(muestras, [100 * alfa, 100 * (1 - alfa)])
    return Intervalo(float(estadistico(x)), float(lo), float(hi), "bootstrap iid", nivel)


def largo_bloque_recomendado(x: Sequence[float], tau: float | None = None) -> int:
    """Largo de bloque para el bootstrap por bloques.

        L = max( ceil(2 * tau),  ceil(n^(1/3)) )

    Las dos piezas cubren fallas distintas. El termino `2*tau` garantiza que
    cada bloque contenga al menos dos tiempos de memoria, de modo que la
    dependencia quede dentro del bloque y no entre bloques. El termino
    `n^(1/3)` es la tasa optima conocida para el bootstrap por bloques
    (Hall, Horowitz y Jing, 1995) y actua como piso: con tau pequeno pero n
    grande, `2*tau` daria bloques demasiado cortos y el metodo se degradaria
    hacia el bootstrap iid.

    Un sintoma util de que L quedo corto: el intervalo por bloques sale mas
    angosto que la correccion analitica por n efectivo sobre los mismos datos.
    Ambas estiman lo mismo, asi que deberian coincidir a grandes rasgos.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    tau = tiempo_autocorrelacion(x) if tau is None else tau
    return int(max(np.ceil(2 * tau), np.ceil(n ** (1 / 3)), 1))


def _remuestrear_bloques(x: np.ndarray, L: int, rng, tramos: list[np.ndarray] | None = None
                         ) -> np.ndarray:
    """Remuestrea bloques moviles, sin cruzar discontinuidades temporales.

    Si se indican `tramos` (listas de posiciones contiguas en el tiempo), los
    bloques se toman **dentro** de cada tramo y se reconstruye una muestra del
    mismo tamano total. Sin eso, un bloque podria empalmar el final de 2015 con
    el principio de 2022 y la "dependencia" simulada seria un artefacto.
    """
    if tramos is None:
        n = len(x)
        k = int(np.ceil(n / L))
        inicios = rng.integers(0, max(n - L + 1, 1), size=k)
        return x[(inicios[:, None] + np.arange(L)[None, :]).ravel()[:n] % n]

    partes = []
    for tramo in tramos:
        m = len(tramo)
        if m == 0:
            continue
        L_t = min(L, m)
        k = int(np.ceil(m / L_t))
        inicios = rng.integers(0, max(m - L_t + 1, 1), size=k)
        idx_local = (inicios[:, None] + np.arange(L_t)[None, :]).ravel()[:m]
        partes.append(x[tramo[idx_local % m]])
    return np.concatenate(partes) if partes else x


def bootstrap_bloques(x: Sequence[float], estadistico: Callable[[np.ndarray], float] = np.mean,
                      B: int = 5000, nivel: float = 0.95, semilla: int = 0,
                      largo_bloque: int | None = None,
                      indices: Sequence[int] | None = None) -> Intervalo:
    """Bootstrap por bloques moviles (moving block bootstrap).

    En vez de remuestrear observaciones sueltas, remuestrea tramos contiguos de
    largo L. Cada tramo conserva la estructura temporal interna, de modo que la
    variabilidad simulada incluye la dependencia entre horas vecinas.

    Parameters
    ----------
    indices
        Posiciones originales de `x` en la serie temporal completa. Se usan
        para detectar discontinuidades: las fases del ciclo solar no son
        intervalos contiguos, y los bloques no deben cruzar los empalmes.
    """
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, dtype=float)
    mascara = ~np.isnan(x)
    x = x[mascara]
    n = len(x)

    tramos = None
    if indices is not None:
        idx = np.asarray(indices)[mascara]
        tramos = tramos_locales(idx)
        tau = tau_por_tramos(x, idx)
    else:
        tau = tiempo_autocorrelacion(x)

    L = largo_bloque or largo_bloque_recomendado(x, tau)
    L = int(np.clip(L, 1, max(1, n // 2)))

    muestras = np.empty(B)
    for b in range(B):
        muestras[b] = estadistico(_remuestrear_bloques(x, L, rng, tramos))
    alfa = (1 - nivel) / 2
    lo, hi = np.percentile(muestras, [100 * alfa, 100 * (1 - alfa)])
    etiqueta = f"bootstrap por bloques (L={L}"
    etiqueta += f", {len(tramos)} tramos)" if tramos else ")"
    return Intervalo(float(estadistico(x)), float(lo), float(hi), etiqueta, nivel)


def sensibilidad_largo_bloque(x: Sequence[float], largos: Sequence[int],
                              estadistico: Callable[[np.ndarray], float] = np.mean,
                              B: int = 1500, semilla: int = 0,
                              indices: Sequence[int] | None = None) -> pd.DataFrame:
    """Amplitud del intervalo por bloques en funcion de L.

    El largo de bloque es un parametro de afinacion, no un dato: reportar la
    curva completa es mas honesto que fijar un valor y presentarlo como si
    fuera la respuesta. Si la amplitud se estabiliza a partir de cierto L, ese
    es el nivel de dependencia que la serie realmente tiene.
    """
    filas = []
    referencia = bootstrap_iid(x, estadistico, B=B, semilla=semilla)
    for L in largos:
        iv = bootstrap_bloques(x, estadistico, B=B, semilla=semilla,
                               largo_bloque=L, indices=indices)
        filas.append({"L": L, "inferior": iv.inferior, "superior": iv.superior,
                      "amplitud": iv.amplitud,
                      "razon_vs_iid": iv.amplitud / referencia.amplitud})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 5. Tamanos de efecto
# ---------------------------------------------------------------------------

def d_cohen(x: Sequence[float], y: Sequence[float]) -> float:
    """d de Cohen con desviacion estandar agrupada.

        d = (media_x - media_y) / s_p ,
        s_p^2 = [(n_x-1)s_x^2 + (n_y-1)s_y^2] / (n_x + n_y - 2)

    Referencia habitual: 0.2 pequeno, 0.5 mediano, 0.8 grande. Son convenciones,
    no leyes; en clima espacial lo relevante es si el cambio de Kp cruza un
    umbral operativo.
    """
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    s_p = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return float((x.mean() - y.mean()) / s_p)


def g_hedges(x: Sequence[float], y: Sequence[float]) -> float:
    """d de Cohen corregida por sesgo de muestra pequena (factor de Hedges)."""
    # Los NaN se descartan igual que en d_cohen; si no, el factor de correccion
    # usaria un n inflado y la correccion quedaria mal calibrada.
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    gl = nx + ny - 2
    factor = 1 - 3 / (4 * gl - 1)
    return float(d_cohen(x, y) * factor)


def r_rango_biserial(U: float, nx: int, ny: int) -> float:
    """Correlacion de rango biserial derivada del estadistico U.

        r = 2U/(n_x n_y) - 1

    Es el tamano de efecto que acompana a Mann-Whitney. A diferencia de d, no
    supone normalidad ni igualdad de varianzas, lo que importa aqui porque Kp
    es discreto y muy asimetrico.

    Cuidado con la interpretacion cuando hay empates
    ------------------------------------------------
    La cantidad U/(n_x n_y) **no** es P(X > Y), sino

        P(X > Y) + (1/2) P(X = Y),

    la llamada medida de dominancia estocastica comun. Kp toma solo 26 valores
    distintos, asi que la masa de empates es sustancial (cerca del 9 % entre
    fases) y la diferencia no es despreciable. Para reportar la probabilidad de
    superioridad de verdad, usar `probabilidades_de_orden`.
    """
    return float(2 * U / (nx * ny) - 1)


def probabilidades_de_orden(x: Sequence[float], y: Sequence[float],
                            max_muestra: int = 4000, semilla: int = 0) -> dict:
    """Terna P(X > Y), P(X = Y), P(X < Y), estimada sin ambiguedad.

    Se calcula exactamente cuando ambos grupos son manejables y por muestreo
    aleatorio en otro caso (el producto cartesiano de 13 632 x 13 624 tiene
    186 millones de pares). Reportar los tres numeros evita la confusion entre
    "probabilidad de superioridad" y la medida de dominancia con empates a la
    mitad que devuelve Mann-Whitney.
    """
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    if len(x) > max_muestra:
        x = rng.choice(x, max_muestra, replace=False)
    if len(y) > max_muestra:
        y = rng.choice(y, max_muestra, replace=False)
    dif = x[:, None] - y[None, :]
    total = dif.size
    p_mayor = float(np.count_nonzero(dif > 0) / total)
    p_igual = float(np.count_nonzero(dif == 0) / total)
    return {"P(X>Y)": p_mayor, "P(X=Y)": p_igual,
            "P(X<Y)": float(1 - p_mayor - p_igual),
            "dominancia_comun": p_mayor + 0.5 * p_igual,
            "n_x_usado": int(len(x)), "n_y_usado": int(len(y))}


# ---------------------------------------------------------------------------
# 6. Pruebas de hipotesis de dos muestras
# ---------------------------------------------------------------------------

@dataclass
class ResultadoPrueba:
    nombre: str
    estadistico: float
    p_valor: float
    n_x: int
    n_y: int
    tamano_efecto: float
    nombre_efecto: str
    extra: dict

    def __str__(self) -> str:
        return (f"{self.nombre}: estadistico={self.estadistico:.4f}, p={self.p_valor:.3e}, "
                f"{self.nombre_efecto}={self.tamano_efecto:.4f} (n_x={self.n_x}, n_y={self.n_y})")


def prueba_welch(x: Sequence[float], y: Sequence[float],
                 usar_n_efectivo: bool = False,
                 indices_x: Sequence[int] | None = None,
                 indices_y: Sequence[int] | None = None) -> ResultadoPrueba:
    """t de Welch (varianzas desiguales), con opcion de corregir por n_eff.

    La correccion sustituye n por n_eff tanto en el error estandar como en los
    grados de libertad. No es un arreglo exacto, pero convierte un p-valor
    astronomicamente pequeno y poco creible en uno que refleja cuanta
    informacion independiente hay realmente.
    """
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if usar_n_efectivo:
        # Si se conocen las posiciones originales, tau se estima por tramo
        # contiguo: las fases del ciclo son uniones de tramos separados por
        # anios, y concatenarlos mide el salto entre tramos, no la memoria.
        tau_x = tau_por_tramos(x, indices_x) if indices_x is not None else tiempo_autocorrelacion(x)
        tau_y = tau_por_tramos(y, indices_y) if indices_y is not None else tiempo_autocorrelacion(y)
        nx_e, ny_e = nx / max(tau_x, 1.0), ny / max(tau_y, 1.0)
    else:
        nx_e, ny_e = float(nx), float(ny)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(vx / nx_e + vy / ny_e)
    t = (x.mean() - y.mean()) / se
    gl = (vx / nx_e + vy / ny_e) ** 2 / (
        (vx / nx_e) ** 2 / max(nx_e - 1, 1) + (vy / ny_e) ** 2 / max(ny_e - 1, 1))
    p = 2 * stats.t.sf(abs(t), df=gl)
    nombre = "t de Welch" + (" corregida por n efectivo" if usar_n_efectivo else "")
    return ResultadoPrueba(nombre, float(t), float(p), nx, ny, d_cohen(x, y), "d de Cohen",
                           {"gl": float(gl), "n_x_efectivo": nx_e, "n_y_efectivo": ny_e,
                            "tau_x": nx / nx_e, "tau_y": ny / ny_e,
                            "media_x": float(x.mean()), "media_y": float(y.mean()),
                            "diferencia": float(x.mean() - y.mean())})


def prueba_mannwhitney(x: Sequence[float], y: Sequence[float]) -> ResultadoPrueba:
    """U de Mann-Whitney con correccion por empates y tamano de efecto biserial.

    Es la prueba principal para Kp: la variable es discreta (multiplos de 1/3),
    acotada y muy asimetrica, asi que la normalidad de la t es dudosa aunque el
    teorema central del limite la rescate por tamano de muestra.
    """
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]
    U, p = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    r = r_rango_biserial(U, len(x), len(y))
    return ResultadoPrueba("U de Mann-Whitney", float(U), float(p), len(x), len(y),
                           r, "r de rango biserial",
                           {"mediana_x": float(np.median(x)), "mediana_y": float(np.median(y)),
                            "prob_superioridad": float((r + 1) / 2)})


def ic_bloques_diferencia(x: Sequence[float], y: Sequence[float], B: int = 5000,
                          nivel: float = 0.95, semilla: int = 0,
                          estadistico: Callable[[np.ndarray], float] = np.mean,
                          indices_x: Sequence[int] | None = None,
                          indices_y: Sequence[int] | None = None) -> Intervalo:
    """IC por bloques para la diferencia de un estadistico entre dos grupos.

    Remuestrea bloques dentro de cada grupo por separado y acumula la
    diferencia. Es la version honesta de la prueba de dos muestras cuando hay
    autocorrelacion: si el intervalo excluye el cero, la diferencia sobrevive a
    la dependencia temporal.

    Si se pasan `indices_x` e `indices_y`, los bloques respetan los tramos
    temporalmente contiguos de cada grupo (imprescindible aqui, porque las
    fases del ciclo solar son uniones de tramos separados por anios).
    """
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    y = np.asarray(y, dtype=float); y = y[~np.isnan(y)]

    def _preparar(v, indices):
        if indices is None:
            return None, tiempo_autocorrelacion(v)
        idx = np.asarray(indices)
        return tramos_locales(idx), tau_por_tramos(v, idx)

    tramos_x, tau_x = _preparar(x, indices_x)
    tramos_y, tau_y = _preparar(y, indices_y)
    Lx = int(np.clip(largo_bloque_recomendado(x, tau_x), 1, len(x) // 2))
    Ly = int(np.clip(largo_bloque_recomendado(y, tau_y), 1, len(y) // 2))

    dif = np.empty(B)
    for b in range(B):
        dif[b] = (estadistico(_remuestrear_bloques(x, Lx, rng, tramos_x))
                  - estadistico(_remuestrear_bloques(y, Ly, rng, tramos_y)))
    alfa = (1 - nivel) / 2
    lo, hi = np.percentile(dif, [100 * alfa, 100 * (1 - alfa)])
    return Intervalo(float(estadistico(x) - estadistico(y)), float(lo), float(hi),
                     f"bootstrap por bloques de la diferencia (Lx={Lx}, Ly={Ly})", nivel)


# ---------------------------------------------------------------------------
# 7. Ajuste parametrico por maxima verosimilitud
# ---------------------------------------------------------------------------

@dataclass
class AjusteMLE:
    nombre: str
    distribucion: object
    parametros: tuple
    log_verosimilitud: float
    aic: float
    bic: float
    ks_estadistico: float
    ks_p_asintotico: float
    ks_p_bootstrap: float | None

    def como_dict(self) -> dict:
        return {"distribucion": self.nombre, "parametros": [float(p) for p in self.parametros],
                "log_verosimilitud": self.log_verosimilitud, "AIC": self.aic, "BIC": self.bic,
                "KS_D": self.ks_estadistico, "KS_p_asintotico": self.ks_p_asintotico,
                "KS_p_bootstrap": self.ks_p_bootstrap}


def ajustar_distribucion(datos: Sequence[float], distribucion, nombre: str,
                         floc: float | None = 0.0, B_ks: int = 300,
                         semilla: int = 0) -> AjusteMLE:
    """Ajusta una distribucion por MLE y evalua la bondad de ajuste.

    Detalle importante: el p-valor clasico de Kolmogorov-Smirnov supone que los
    parametros son conocidos de antemano. Si se estiman con los mismos datos,
    la distribucion de D cambia y el p-valor sale demasiado grande (la prueba
    se vuelve conservadora: acepta ajustes malos). Por eso calculamos ademas un
    p-valor por bootstrap parametrico, que es el procedimiento correcto:
    simular muestras del modelo ajustado, reajustar en cada una y comparar.
    """
    datos = np.asarray(datos, dtype=float)
    datos = datos[~np.isnan(datos)]
    kwargs = {"floc": floc} if floc is not None else {}
    params = distribucion.fit(datos, **kwargs)
    logL = float(np.sum(distribucion.logpdf(datos, *params)))
    # Parametros libres: los de forma y la escala. Si `loc` se fijo con floc,
    # no se estimo y no cuenta para el AIC.
    k = len(params) - (1 if floc is not None else 0)
    n = len(datos)
    aic = 2 * k - 2 * logL
    bic = k * np.log(n) - 2 * logL
    D, p_asin = stats.kstest(datos, distribucion.name, args=params)

    p_boot = None
    if B_ks:
        rng = np.random.default_rng(semilla)
        conteo = 0
        for _ in range(B_ks):
            sim = distribucion.rvs(*params, size=n, random_state=rng)
            par_sim = distribucion.fit(sim, **kwargs)
            D_sim = stats.kstest(sim, distribucion.name, args=par_sim).statistic
            conteo += D_sim >= D
        p_boot = float((conteo + 1) / (B_ks + 1))

    return AjusteMLE(nombre, distribucion, params, logL, float(aic), float(bic),
                     float(D), float(p_asin), p_boot)


def comparar_ajustes(datos: Sequence[float], candidatas: dict, floc: float | None = 0.0,
                     B_ks: int = 300, semilla: int = 0) -> tuple[pd.DataFrame, dict]:
    """Ajusta varias distribuciones y las ordena por AIC.

    Devuelve la tabla comparativa y el diccionario de ajustes completos. El
    peso de Akaike w_i = exp(-dAIC_i/2) / sum_j exp(-dAIC_j/2) se interpreta
    como la evidencia relativa a favor de cada modelo dentro del conjunto
    considerado (no como probabilidad de ser el modelo verdadero).
    """
    ajustes = {nombre: ajustar_distribucion(datos, dist, nombre, floc, B_ks, semilla + i)
               for i, (nombre, dist) in enumerate(candidatas.items())}
    tabla = pd.DataFrame([a.como_dict() for a in ajustes.values()])
    tabla["dAIC"] = tabla["AIC"] - tabla["AIC"].min()
    pesos = np.exp(-tabla["dAIC"] / 2)
    tabla["peso_Akaike"] = pesos / pesos.sum()
    tabla = tabla.sort_values("AIC").reset_index(drop=True)
    return tabla, ajustes


# ---------------------------------------------------------------------------
# 7b. Ajuste correcto para datos redondeados: verosimilitud censurada
# ---------------------------------------------------------------------------

@dataclass
class AjusteDiscretizado:
    nombre: str
    distribucion: object
    parametros: tuple
    log_verosimilitud: float
    aic: float
    bic: float
    chi2: float
    chi2_gl: int
    chi2_p: float
    tabla_celdas: pd.DataFrame

    def como_dict(self) -> dict:
        return {"distribucion": self.nombre,
                "parametros": [float(p) for p in self.parametros],
                "log_verosimilitud": self.log_verosimilitud, "AIC": self.aic, "BIC": self.bic,
                "chi2": self.chi2, "chi2_gl": self.chi2_gl, "chi2_p": self.chi2_p}


def ajustar_discretizado(y_redondeado: Sequence[float], distribucion, nombre: str,
                         paso: float, minimo_esperado: float = 5.0) -> AjusteDiscretizado:
    """MLE para datos redondeados, tratandolos como censurados por intervalo.

    El problema
    -----------
    El indice Kp se publica redondeado a multiplos de 1/3. Ajustar una densidad
    continua a esos valores con `dist.fit()` supone que las observaciones son
    numeros reales exactos, lo que es falso: un Kp de 5.000 significa "algun
    valor del intervalo [5 - 1/6, 5 + 1/6)". Esa discrepancia hace que la
    prueba de Kolmogorov-Smirnov rechace cualquier modelo continuo, no porque
    el modelo sea malo sino porque la funcion de distribucion empirica de datos
    redondeados es una escalera de pocos escalones.

    La solucion correcta
    --------------------
    Escribir la verosimilitud que corresponde al dato que realmente se observo:

        P(Y = y) = F(y + h) - F(y - h),   con h = paso/2,

    y maximizarla. Esto se llama verosimilitud censurada por intervalo, y de
    paso resuelve el problema del cero exacto sin trucos: para y = 0 la
    probabilidad es F(h) - F(-h) = F(h), perfectamente definida.

    La bondad de ajuste entonces se evalua con chi-cuadrado sobre las celdas
    discretas, que es la prueba que corresponde a datos discretos, agrupando
    las celdas con frecuencia esperada menor a `minimo_esperado`.
    """
    from scipy.optimize import minimize

    y = np.asarray(y_redondeado, dtype=float)
    y = y[~np.isnan(y)]
    n = len(y)
    h = paso / 2.0

    def neg_log_ver(log_par):
        forma, escala = np.exp(log_par)
        if not (np.isfinite(forma) and np.isfinite(escala)):
            return np.inf
        p = (distribucion.cdf(y + h, forma, loc=0.0, scale=escala)
             - distribucion.cdf(np.maximum(y - h, 0.0), forma, loc=0.0, scale=escala))
        if np.any(p <= 0) or not np.all(np.isfinite(p)):
            return np.inf
        return -float(np.sum(np.log(p)))

    # Punto de partida: el ajuste continuo ingenuo sobre los datos desplazados
    # medio paso, que es una aproximacion razonable.
    inicio_cont = distribucion.fit(y + h, floc=0.0)
    x0 = np.log([max(inicio_cont[0], 1e-3), max(inicio_cont[-1], 1e-3)])
    opt = minimize(neg_log_ver, x0, method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    forma, escala = np.exp(opt.x)
    params = (float(forma), 0.0, float(escala))
    logL = -float(opt.fun)
    k = 2
    aic = 2 * k - 2 * logL
    bic = k * np.log(n) - 2 * logL

    # Bondad de ajuste chi-cuadrado sobre las celdas discretas.
    valores, observados = np.unique(y, return_counts=True)
    prob = (distribucion.cdf(valores + h, forma, loc=0.0, scale=escala)
            - distribucion.cdf(np.maximum(valores - h, 0.0), forma, loc=0.0, scale=escala))
    # La ultima celda absorbe toda la cola superior, para que las
    # probabilidades sumen exactamente uno.
    prob[-1] = 1.0 - distribucion.cdf(valores[-1] - h, forma, loc=0.0, scale=escala)
    esperados = prob * n

    # Agrupar celdas de la cola hasta alcanzar la frecuencia esperada minima.
    obs_agr, esp_agr, etiquetas = [], [], []
    acum_o = acum_e = 0.0
    inicio_grupo = valores[0]
    for v, o, e in zip(valores, observados, esperados):
        acum_o += o
        acum_e += e
        if acum_e >= minimo_esperado:
            obs_agr.append(acum_o)
            esp_agr.append(acum_e)
            etiquetas.append(f"[{inicio_grupo:.3f}, {v:.3f}]")
            acum_o = acum_e = 0.0
            inicio_grupo = v + paso
    if acum_o > 0 or acum_e > 0:  # resto de la cola
        if obs_agr:
            obs_agr[-1] += acum_o
            esp_agr[-1] += acum_e
            etiquetas[-1] = etiquetas[-1].split(",")[0] + f", {valores[-1]:.3f}]"
        else:
            obs_agr, esp_agr, etiquetas = [acum_o], [acum_e], ["todo"]

    obs_agr = np.array(obs_agr, dtype=float)
    esp_agr = np.array(esp_agr, dtype=float)
    chi2 = float(np.sum((obs_agr - esp_agr) ** 2 / esp_agr))
    # Grados de libertad: celdas - 1 - parametros estimados.
    gl = max(len(obs_agr) - 1 - k, 1)
    p_chi2 = float(stats.chi2.sf(chi2, gl))

    tabla = pd.DataFrame({"celda": etiquetas, "observado": obs_agr.astype(int),
                          "esperado": esp_agr.round(2),
                          "residuo_pearson": ((obs_agr - esp_agr) / np.sqrt(esp_agr)).round(3)})

    return AjusteDiscretizado(nombre, distribucion, params, logL, float(aic), float(bic),
                              chi2, int(gl), p_chi2, tabla)


def comparar_ajustes_discretizados(y_redondeado: Sequence[float], candidatas: dict,
                                   paso: float) -> tuple[pd.DataFrame, dict]:
    """Compara varias distribuciones bajo la verosimilitud censurada por intervalo."""
    ajustes = {nombre: ajustar_discretizado(y_redondeado, dist, nombre, paso)
               for nombre, dist in candidatas.items()}
    tabla = pd.DataFrame([a.como_dict() for a in ajustes.values()])
    tabla["dAIC"] = tabla["AIC"] - tabla["AIC"].min()
    pesos = np.exp(-tabla["dAIC"] / 2)
    tabla["peso_Akaike"] = pesos / pesos.sum()
    return tabla.sort_values("AIC").reset_index(drop=True), ajustes


# ---------------------------------------------------------------------------
# 8. Descriptivos
# ---------------------------------------------------------------------------

def resumen(x: Sequence[float]) -> dict:
    """Descriptivos completos: posicion, dispersion y forma.

    Se reportan asimetria y curtosis porque el enunciado los pide, pero tambien
    porque son el argumento cuantitativo de por que no usamos la normal: una
    asimetria positiva marcada indica cola derecha larga, que es justamente el
    regimen de tormenta que nos interesa.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": int(len(x)),
        "media": float(np.mean(x)),
        "mediana": float(np.median(x)),
        "desv_est": float(np.std(x, ddof=1)),
        "IQR": float(q3 - q1),
        "q1": float(q1), "q3": float(q3),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "asimetria": float(stats.skew(x)),
        "curtosis_exceso": float(stats.kurtosis(x)),  # Fisher: normal -> 0
    }


def resumen_por_grupo(df: pd.DataFrame, col_valor: str, col_grupo: str) -> pd.DataFrame:
    filas = []
    for grupo, sub in df.groupby(col_grupo, observed=True):
        fila = {col_grupo: grupo}
        fila.update(resumen(sub[col_valor]))
        filas.append(fila)
    return pd.DataFrame(filas)
