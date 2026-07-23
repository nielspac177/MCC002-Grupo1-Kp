#!/usr/bin/env python3
"""Genera el notebook MCC002_Grupo1_Notebook.ipynb.

Por que un generador y no un .ipynb escrito a mano
--------------------------------------------------
Un notebook editado a mano acumula estado invisible: celdas ejecutadas fuera de
orden, variables que ya no se crean, salidas que corresponden a una version
anterior del codigo. La consigna exige que el notebook corra "de extremo a
extremo sin intervencion manual", y la unica forma de garantizarlo es que el
archivo se construya desde una fuente de texto y se ejecute completo para
verificarlo.

El notebook sigue la secuencia que pide el enunciado, repetida en cada bloque:

    problema real -> marco teorico -> solucion algoritmica -> evaluacion critica

Uso:  python scripts/construir_notebook.py
      python scripts/construir_notebook.py --ejecutar    (ademas lo ejecuta)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "notebooks" / "MCC002_Grupo1_Notebook.ipynb"

md, code = [], []
celdas: list = []


def M(texto: str) -> None:
    """Agrega una celda de markdown."""
    celdas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def C(texto: str) -> None:
    """Agrega una celda de codigo."""
    celdas.append(nbf.v4.new_code_cell(texto.strip("\n")))


# ===========================================================================
# Portada
# ===========================================================================
M(r"""
# MCC002 — Probabilidad y Estadística Computacional
## Trabajo Práctico Final Integrador — Grupo 1: Clima espacial y geomagnetismo

**Maestría en Ciencia de la Computación, mención Computación Científica**
Facultad de Ciencias — Universidad Nacional de Ingeniería · Periodo 2026-1

**Integrantes:** Aldo Ygnacio Arriola Córdova · Niels Víctor Pacheco Barrios · David Saúl Quispe Calloapaza

**Docente:** Dra. Rocío Milagros Zorrilla Coz

---

### Pregunta central

> ¿Existe evidencia estadística de que el índice $Kp$ es significativamente más severo
> durante los máximos del ciclo solar que durante los mínimos, y cómo se distribuye
> $Kp$ condicional al ciclo?

### Cómo leer este notebook

Cada bloque temático repite la secuencia del curso:

| Etapa | Qué contiene |
|---|---|
| **Problema real** | Qué se quiere saber y por qué importa físicamente |
| **Marco teórico** | La matemática que lo resuelve, derivada, no citada |
| **Solución algorítmica** | El cálculo, con el código a la vista |
| **Evaluación crítica** | Qué supone el método, dónde falla y qué no se puede concluir |

El código que hace el trabajo pesado vive en el paquete `src/kp_mcc002/`, que
tiene 91 pruebas unitarias en `tests/`. Aquí se importa y se explica: así el
notebook cuenta la historia sin convertirse en un muro de código, y cada
función crítica está verificada contra una implementación de referencia.

### Reproducibilidad

```bash
pip install -r requirements.txt
python scripts/descargar_datos.py     # descarga desde GFZ y SILSO
python scripts/construir_dataset.py   # construye los datasets analíticos
python scripts/ejecutar_analisis.py   # análisis completo + figuras
pytest                                # 91 pruebas
```

Toda fuente de aleatoriedad se deriva de una única semilla, `SEMILLA = 20260101`.
""")

C(r"""
# Entorno y semilla maestra ------------------------------------------------
import sys, platform
from pathlib import Path

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import statsmodels.api as sm
from scipy import stats

from kp_mcc002 import (SEMILLA, analisis, bayes, ciclo, datos, figuras,
                       frecuentista as fr, limpieza, markov, mh, regresion, viz)

# Una sola semilla gobierna todo el trabajo: bootstrap, MCMC y validación
# cruzada la reciben explícitamente. No se usa el estado global de numpy.
np.random.seed(SEMILLA)
viz.aplicar_estilo()

print(f"Python      {platform.python_version()}")
print(f"numpy       {np.__version__}")
print(f"scipy       {scipy.__version__}")
print(f"pandas      {pd.__version__}")
print(f"statsmodels {sm.__version__}")
print(f"semilla     {SEMILLA}")
""")

# ===========================================================================
# 1. Datos
# ===========================================================================
M(r"""
---
# 1. El dataset: qué es el índice $Kp$

## Problema real

El $Kp$ (*planetarische Kennziffer*) mide la perturbación del campo geomagnético
terrestre en ventanas de **3 horas UT**, en una escala **cuasi-logarítmica** de 0 a 9
con pasos de 1/3. Lo calcula el Observatorio Geomagnético de Niemegk (GFZ) desde 1932
promediando los índices $K$ de trece observatorios subaurorales.

Que sea cuasi-logarítmico tiene una consecuencia inmediata y fácil de pasar por alto:
**promediar valores de $Kp$ no es promediar perturbación magnética**. Para eso existe
el índice `ap`, que es la versión lineal en nanoteslas. Reportamos medias de $Kp$
porque la consigna lo pide y porque son comparables entre sí, pero cuando hablemos de
magnitud física recurriremos a `ap`.

Un $Kp \geq 5$ corresponde a una tormenta geomagnética G1 o superior en la escala de
NOAA: es el umbral operativo a partir del cual hay riesgo real para satélites, redes
eléctricas de alta latitud y navegación GNSS.

## Fuentes y licencias

| Fuente | Contenido | Licencia | Cita |
|---|---|---|---|
| GFZ Potsdam, Obs. de Niemegk | $Kp$, `ap`, `Ap`, SN, F10.7 diarios desde 1932 | CC BY 4.0 | Matzka et al. (2021), doi:10.1029/2020SW002641 |
| WDC-SILSO, Real Obs. de Bélgica | Número diario de manchas solares v2.0 | CC BY-NC 4.0 | Clette y Lefèvre (2016), doi:10.1007/s11207-016-1014-y |

La licencia CC BY-NC del número de manchas restringe el uso comercial; este trabajo es
académico y sin fines de lucro, y ambas fuentes se citan aquí y en el informe. La
descarga queda registrada con su hash SHA-256 en `data/raw/PROCEDENCIA.json`, de modo
que cualquiera puede verificar que analizó exactamente los mismos bytes.
""")

C(r"""
# Los datasets se construyen con scripts/construir_dataset.py, que ya se ejecutó.
d = analisis.cargar(RAIZ / "data")
tri   = d["trihorario"]     # una fila por intervalo de 3 h  (resolución nativa de Kp)
dia   = d["diario"]         # una fila por día UT            (resolución de los índices solares)
prev  = d["ciclo_previo"]   # ciclo solar 23, para el prior bayesiano
fases = d["fases"]

print(f"Panel trihorario : {len(tri):,} filas  ({tri['instante'].min():%Y-%m-%d} → {tri['instante'].max():%Y-%m-%d})")
print(f"Panel diario     : {len(dia):,} filas")
print(f"Ciclo previo     : {len(prev):,} intervalos (1996–2008)")
tri.head()
""")

M(r"""
### Las dos granularidades, y por qué no se pueden mezclar

Este es el error de manipulación más peligroso del dataset y conviene fijarlo antes de
seguir:

- $Kp$ es **trihorario**: 8 valores por día, 40 904 en la ventana.
- SN y F10.7 son **diarios**: 5 113 valores.

Si se unen ambos por fecha sin cuidado, cada valor solar se replica ocho veces. El
tamaño de muestra aparente se multiplica por ocho, los errores estándar caen por un
factor $\sqrt{8} \approx 2.8$ y aparecen significancias que no existen. Por eso:

- las **proporciones de tormenta** se calculan sobre el panel trihorario (es la unidad
  natural del evento);
- la **regresión** se ajusta sobre el panel diario, con $Kp_{\max}$ del día como
  respuesta.
""")

C(r"""
# Diccionario de variables (extracto): tipo, rango y significado.
resumen_vars = pd.DataFrame({
    "variable": ["Kp", "tormenta", "SN", "F10_7adj", "Ap", "fase", "Kp_max", "D"],
    "tipo": ["float, múltiplos de 1/3", "0/1", "int ≥ 0", "float, s.f.u.", "int, nT",
             "categórica", "float", "int {0,1,2}"],
    "rango": ["[0, 9]", "{0,1}", "[0, 240]", "[63, 924]", "[0, 108]",
              "mínimo/intermedio/máximo", "[0, 8.33]", "2 en toda la ventana"],
    "significado": [
        "Índice planetario de 3 h (cuasi-logarítmico)",
        "Indicador de Kp ≥ 5 (tormenta G1+ NOAA)",
        "Número diario total de manchas solares v2.0",
        "Flujo solar a 10.7 cm ajustado a 1 UA",
        "Amplitud planetaria diaria (escala lineal)",
        "Fase del ciclo por terciles del SN suavizado",
        "Máximo de los 8 valores de Kp del día",
        "2 = Kp y SN definitivos",
    ]})
resumen_vars
""")

# ===========================================================================
# 2. Limpieza
# ===========================================================================
M(r"""
---
# 2. Limpieza y preprocesamiento

## Problema real

Este dataset está curado en origen, así que la limpieza no consiste en tapar huecos
sino en **encontrar el artefacto que sí existe**. Buscando anomalías aparece una:

el 7 de marzo de 2011 el flujo solar F10.7 registra **924.4 s.f.u.**, cuando el rango
típico de fondo va de 64 a 300. No es un error de tipeo: F10.7 se mide una sola vez al
día, al mediodía local de Penticton, y ese día una fulguración emitió una ráfaga de
radio justo en el instante de la medición. El valor es real como medición e inútil
como indicador del nivel de fondo del Sol.

## Solución algorítmica

Un tope fijo sería arbitrario. Usamos un criterio **local y robusto**: se marca el día
cuyo valor se aparta más de 50 s.f.u. de la mediana de su ventana de ±3 días. La
mediana resiste al propio valor anómalo, que es lo que la media no haría.
""")

C(r"""
reporte = pd.read_csv(RAIZ / "data" / "reporte_limpieza.csv")
reporte[["paso", "variable", "afectados", "porcentaje_de_dias", "criterio", "accion"]]
""")

C(r"""
# Los días marcados como ráfaga, para poder auditar la decisión uno por uno.
rafagas = dia.loc[dia["rafaga_f107"], ["fecha", "SN", "F10_7obs", "F10_7adj", "Kp_max"]]
print(f"{len(rafagas)} días marcados de {len(dia):,} ({len(rafagas)/len(dia)*100:.2f} %)")
rafagas
""")

C(r"""
# Verificación cruzada: la columna SN de GFZ debería ser una copia de SILSO.
# Si no coincidiera, tendríamos versiones distintas del dato o un error de lectura.
silso = datos.leer_silso()
consistencia = limpieza.verificar_consistencia_sn(dia, silso)
for k, v in consistencia.items():
    print(f"  {k:22s} {v}")
""")

M(r"""
## Evaluación crítica

Tres decisiones que **no** tomamos, y por qué:

1. **No imputamos $Kp$.** No falta ningún valor en 2010–2023. Si faltara, inventar
   actividad geomagnética contaminaría precisamente la variable de interés.
2. **No eliminamos los $Kp$ altos como atípicos.** Las tormentas *son* la cola que este
   trabajo estudia. Un filtro de outliers borraría el fenómeno.
3. **No rellenamos los 8 días sin F10.7.** Quedan como `NaN` y la regresión los descarta
   por lista; el número exacto se reporta.

Y una limitación honesta: los 9 días marcados como ráfaga son el **0.18 %** de la
ventana. Aunque los conserváramos, ninguna conclusión cambiaría. El valor del paso no
está en el efecto sino en haber entendido de dónde salía el número raro en vez de
recortarlo a ciegas.
""")

# ===========================================================================
# 3. Fase del ciclo
# ===========================================================================
M(r"""
---
# 3. La decisión que define el trabajo: qué es "máximo" y qué es "mínimo"

## Problema real

La pregunta central compara $Kp$ entre máximos y mínimos solares. Antes de calcular
nada hay que decidir **qué día pertenece a qué fase**, y esa decisión puede fabricar el
resultado. Si clasificáramos usando $Kp$ —aunque fuera indirectamente— la comparación
sería circular.

## Marco teórico

Regla adoptada, fijada **antes** de mirar $Kp$ y usando **solo** información solar:

1. Promediar SN por mes calendario.
2. Suavizar con la media móvil de 13 meses del SIDC, que asigna medio peso a los
   extremos:
   $$R_s(m) = \frac{1}{12}\left[\tfrac{1}{2}R(m-6) + \sum_{k=-5}^{5} R(m+k) + \tfrac{1}{2}R(m+6)\right]$$
   El medio peso en los bordes existe porque 13 meses no parte el ciclo en dos mitades
   simétricas; sin él, el suavizado introduciría un desfase.
3. Clasificar los meses por **terciles** de $R_s$: tercil superior = máximo, tercil
   inferior = mínimo.

Los terciles se calculan sobre SN, nunca sobre $Kp$: la clasificación no puede
contaminarse con el desenlace que queremos medir.
""")

C(r"""
print(f"Cortes de tercil del SN suavizado: {fases['SN_suave'].quantile(1/3):.1f} y "
      f"{fases['SN_suave'].quantile(2/3):.1f} manchas")
print("\nMeses por fase:")
print(fases["fase"].value_counts().reindex(ciclo.ORDEN_FASES).to_string())
print("\nAños dominados por cada fase:")
print(tri.groupby("anio")["fase"].agg(lambda s: s.value_counts().idxmax()).to_string())
""")

C(r"""
fig = figuras.fig01_panorama(dia, fases)
plt.show()
""")

M(r"""
**Figura 1.** Arriba, $Kp$ máximo diario con su media móvil de 81 días (tres rotaciones
solares). Abajo, el número de manchas y su suavizado a 13 meses, que es lo que define
la fase. El sombreado marca las fases de máximo (naranja) y mínimo (azul).

Mirando la figura ya se anticipa el matiz que va a atravesar todo el trabajo: la
envolvente de $Kp$ **no** sigue fielmente al número de manchas. El mínimo profundo de
2019–2020 sí coincide con $Kp$ bajo, pero el pico de manchas de 2014 no coincide con
el pico de actividad geomagnética.
""")

# ===========================================================================
# 4. Descriptivos
# ===========================================================================
M(r"""
---
# 4. Estadística descriptiva y análisis exploratorio

## Problema real

Antes de contrastar hipótesis hay que saber con qué distribución tratamos. Dos números
mandan sobre la elección de métodos: la **asimetría** (¿la normal es defendible?) y la
**autocorrelación** (¿las observaciones son independientes?).

## Marco teórico

La **asimetría** de Fisher, $\gamma_1 = \mathbb{E}[(X-\mu)^3]/\sigma^3$, vale 0 para
cualquier distribución simétrica; positiva indica cola derecha larga. La **curtosis de
exceso**, $\gamma_2 = \mathbb{E}[(X-\mu)^4]/\sigma^4 - 3$, se define restando 3 para que
la normal valga exactamente 0.

Para la dependencia temporal, la autocorrelación muestral a rezago $k$ es

$$\rho(k) = \frac{\sum_{t} (x_t - \bar x)(x_{t+k} - \bar x)}{\sum_t (x_t - \bar x)^2},$$

y el **tiempo de autocorrelación integrado** $\tau = 1 + 2\sum_{k\ge1}\rho(k)$ resume
cuántas observaciones consecutivas hacen falta para obtener un dato efectivamente nuevo.

## Solución algorítmica

`frecuentista.resumen` calcula los descriptivos completos; `frecuentista.autocorrelacion`
y `tiempo_autocorrelacion` implementan lo anterior, esta última con la regla de
truncamiento de Geyer sobre sumas apareadas.
""")

C(r"""
descriptivos = analisis.bloque_descriptivos(tri, dia)
print("Kp trihorario, 2010–2023")
for k, v in descriptivos["global_Kp"].items():
    print(f"  {k:18s} {v:>12,.4f}" if isinstance(v, float) else f"  {k:18s} {v:>12,}")
""")

C(r"""
descriptivos["por_anio"][["anio", "n", "media", "mediana", "desv_est", "IQR",
                          "asimetria", "curtosis_exceso", "n_tormentas",
                          "tasa_tormenta", "SN_medio"]].round(4)
""")

M(r"""
### El número que condiciona todo lo demás

La asimetría de $Kp$ es positiva y la curtosis, moderada: la cola derecha es larga. Eso
ya desaconseja la normal para la cola. Pero el hallazgo decisivo es otro.
""")

C(r"""
ac_kp   = descriptivos["autocorrelacion_Kp"]
ac_torm = descriptivos["autocorrelacion_tormenta"]

print("Autocorrelación de la serie trihoraria")
print(f"  ρ(1)  de Kp        = {ac_kp['rho_lag1']:.4f}")
print(f"  τ integrado de Kp  = {ac_kp['tau_integrado']:.2f} intervalos "
      f"({ac_kp['tau_integrado']*3:.0f} horas de memoria)")
print(f"  n = {ac_kp['n']:,}  →  n efectivo = {ac_kp['n_efectivo']:,.0f}")
print()
print("Para el indicador de tormenta (0/1), que es lo que usa el modelo bayesiano:")
print(f"  ρ(1)               = {ac_torm['rho_lag1']:.4f}")
print(f"  τ integrado        = {ac_torm['tau_integrado']:.2f}")
print(f"  n efectivo         = {ac_torm['n_efectivo']:,.0f}  "
      f"({ac_torm['n_efectivo']/ac_torm['n']*100:.0f} % de n)")
""")

M(r"""
## Evaluación crítica — el hilo conductor del trabajo

Las 40 904 observaciones trihorarias **no** son 40 904 observaciones independientes.
Una tormenta geomagnética dura entre horas y días, de modo que intervalos consecutivos
comparten información. El tiempo de autocorrelación integrado

$$\tau = 1 + 2\sum_{k\ge 1}\rho(k)$$

mide cuántos intervalos hacen falta para obtener un dato "nuevo", y el tamaño de
muestra efectivo es $n_{\text{eff}} = n/\tau$.

**Un detalle de implementación que cambia el resultado.** La suma hay que truncarla en
algún punto, porque los $\rho(k)$ de rezagos altos son ruido. La regla ingenua —cortar en
el primer $\rho(k) \le 0$— **subestima $\tau$**, porque basta que el ruido muestral empuje
un solo $\rho$ por debajo de cero para que la suma se detenga antes de tiempo. Usamos la
**secuencia inicial positiva de Geyer**, que corta en la primera *suma apareada*
$\Gamma_k = \rho(2k) + \rho(2k+1)$ no positiva. Con la regla correcta, $\tau$ para $Kp$
pasa de 33 a 141 intervalos: unas 424 horas de memoria, que recogen la recurrencia de
27 días de las regiones activas solares.

Para el indicador de tormenta, $n_{\text{eff}} \approx 9\,500$: hay **cuatro veces menos
información** de la que sugiere el conteo de filas. Todo método que suponga
independencia —Wilson, bootstrap iid, $t$ de Welch, la binomial del modelo bayesiano—
subestima la incertidumbre por un factor cercano a $\sqrt{\tau} \approx 2$.

De aquí en adelante, **cada procedimiento clásico va acompañado de su versión
corregida**, y la comparación entre ambos es parte del resultado, no un apéndice.
""")

C(r"""
# La autocorrelación, vista
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, serie, nombre, color in [(axs[0], tri["Kp"].to_numpy(), "Kp", viz.AZUL),
                                 (axs[1], tri["tormenta"].to_numpy().astype(float),
                                  "indicador de tormenta", viz.BERMELLON)]:
    rho = fr.autocorrelacion(serie, max_rezago=64)
    ax.bar(np.arange(len(rho)), rho, color=color, alpha=0.85, width=0.85)
    ax.axhline(0, color="black", lw=1)
    ax.axhline(2/np.sqrt(len(serie)), color="gray", ls="--", lw=1,
               label="banda de ruido blanco (±2/√n)")
    ax.axhline(-2/np.sqrt(len(serie)), color="gray", ls="--", lw=1)
    ax.set_xlabel("Rezago (intervalos de 3 h)"); ax.set_ylabel("ρ(k)")
    ax.set_title(f"Autocorrelación de {nombre}")
    ax.legend()
plt.tight_layout(); plt.show()
""")

# ===========================================================================
# 5. Pregunta central
# ===========================================================================
M(r"""
---
# 5. Pregunta central: ¿es $Kp$ más severo en el máximo solar?

## Problema real

Comparar la distribución de $Kp$ entre la fase de máximo y la de mínimo. La respuesta
tiene consecuencias operativas: si la actividad geomagnética severa se concentra en el
máximo solar, los operadores de satélites y redes eléctricas pueden planificar por
calendario solar.

## Marco teórico — cuatro instrumentos que miden cosas distintas

| Instrumento | Qué mide | Qué supone |
|---|---|---|
| $U$ de Mann-Whitney | dominancia estocástica: $P(X > Y)$ | observaciones independientes |
| $t$ de Welch | diferencia de **medias** | independencia; normalidad asintótica |
| $d$ de Cohen, $r$ biserial | **magnitud** del efecto | — |
| IC bootstrap por bloques | la misma diferencia, con la incertidumbre correcta | estacionariedad por tramos |

La prueba principal es Mann-Whitney: $Kp$ es discreto, acotado y muy asimétrico, así
que una prueba de rangos es más apropiada que una de medias. Reportamos Welch porque la
consigna lo pide y porque la comparación entre su versión ingenua y la corregida es
justamente el punto.

## Solución algorítmica

`bloque_pregunta_central` ejecuta los cuatro instrumentos sobre las mismas dos muestras,
pasando además las **posiciones originales** de cada observación para que $\tau$ y los
bloques del bootstrap se calculen dentro de cada tramo temporalmente contiguo.
""")

C(r"""
central = analisis.bloque_pregunta_central(tri, dia, semilla=SEMILLA)

print(f"Fase de máximo : n = {central['n_maximo']:,}   media = {central['media_maximo']:.4f}   "
      f"mediana = {central['mediana_maximo']:.3f}")
print(f"Fase de mínimo : n = {central['n_minimo']:,}   media = {central['media_minimo']:.4f}   "
      f"mediana = {central['mediana_minimo']:.3f}")
print(f"Diferencia de medias: {central['media_maximo'] - central['media_minimo']:+.4f} unidades de Kp")
print()
print(central["mann_whitney"])
print(central["welch"])
print(central["welch_n_efectivo"])
print()
print(f"d de Cohen        = {central['d_cohen']:.4f}   (efecto pequeño según Cohen)")
print(f"g de Hedges       = {central['g_hedges']:.4f}")
print(f"r rango biserial  = {central['mann_whitney'].tamano_efecto:.4f}")
print(f"P(Kp_máx > Kp_mín)= {central['mann_whitney'].extra['prob_superioridad']:.4f}")
print()
print("IC 95 % de la diferencia, por bloques:", central["ic_diferencia_bloques"])
""")

M(r"""
### Leer estos números con cuidado

El $p$-valor de Mann-Whitney es del orden de $10^{-97}$. **Ese número no debe creerse
literalmente**: supone independencia entre intervalos, y ya sabemos que no la hay.

La corrección por $n_{\text{eff}}$ muestra la magnitud del espejismo: el estadístico
$t$ de Welch cae de $\approx 20.5$ a $\approx 4.0$. La diferencia **sigue siendo
significativa** —el intervalo por bloques excluye el cero con holgura— pero pasa de
"imposible por azar" a "sólida", que es lo que los datos realmente sostienen.

Y el tamaño de efecto es **pequeño**: $d \approx 0.25$, $r$ biserial $\approx 0.15$.

Aquí conviene una precisión que se pasa por alto con frecuencia. La cantidad
$U/(n_x n_y)$ que devuelve Mann-Whitney **no** es $P(X > Y)$ sino
$P(X>Y) + \tfrac{1}{2}P(X=Y)$, la *medida de dominancia común*. Con $Kp$ discreto —solo
26 valores posibles— la masa de empates es del 8.8 %, así que la diferencia importa: la
dominancia común vale 0.578, pero la probabilidad de superioridad estricta es **0.535**.
Hay un desplazamiento real y modesto de toda la distribución, no una separación clara.
""")

C(r"""
fig = figuras.fig03_condicional(tri, central)
plt.show()
""")

M(r"""
**Figura 2.** La distribución condicional de $Kp$ en tres lenguajes. La acumulada del
panel central muestra **dominancia estocástica**: la curva del máximo está enteramente
por debajo de la del mínimo, o sea $P(Kp > k)$ es mayor en el máximo para todo umbral
$k$. No es solo la cola la que se mueve: la distribución entera se desplaza.
""")

M(r"""
### Un detalle que corregimos tras la revisión

Las fases del ciclo **no son intervalos de tiempo contiguos**: la de máximo son cuatro
tramos separados por hasta siete años y la de mínimo, dos. Si se concatenan y se calcula
la autocorrelación sobre la serie resultante, lo que se mide es el **salto de nivel entre
tramos**, no la memoria física de las tormentas: $\tau$ en la fase de máximo se infla de
31 a 78. Y el bootstrap por bloques construiría bloques que empalman el final de 2015 con
el principio de 2022.

Por eso $\tau$ y los bloques se calculan **dentro de cada tramo contiguo**, usando las
posiciones originales de cada observación en la serie completa.
""")

C(r"""
print("Tramos temporalmente contiguos de cada fase (en intervalos de 3 h):")
for fase, largos in central["tramos_contiguos"].items():
    print(f"  {fase:8s} {len(largos)} tramos, largos = {largos}")
print()
print(f"tau en la fase de máximo (por tramos) = {central['welch_n_efectivo'].extra['tau_x']:.1f}")
print(f"tau en la fase de mínimo (por tramos) = {central['welch_n_efectivo'].extra['tau_y']:.1f}")
print()
print("Probabilidades de orden, sin ambigüedad:")
for k, v in central["probabilidades_de_orden"].items():
    print(f"  {k:20s} {v}")
""")

C(r"""
# ¿La conclusión depende de cómo definimos las fases? Dos verificaciones de robustez.
print("Robustez 1 — fases por ventanas fijas del ciclo 24 (sin terciles, solo fechas del SIDC):")
print("   ", central["robustez_fase_fisica"])
print("\nRobustez 2 — severidad diaria (Kp máximo del día) en vez del trihorario:")
print("   ", central["robustez_kp_max_diario"])
print("\nTasa de tormentas por fase:")
print(f"   máximo: {central['tasa_tormenta_maximo']*100:.3f} %")
print(f"   mínimo: {central['tasa_tormenta_minimo']*100:.3f} %")
print(f"   razón : {central['tasa_tormenta_maximo']/central['tasa_tormenta_minimo']:.2f}×")
""")

M(r"""
## Evaluación crítica — el matiz que cambia la interpretación

La respuesta a la pregunta central es **sí, pero con una precisión importante**.
""")

C(r"""
por_fase = descriptivos["por_fase"].set_index("fase").reindex(ciclo.ORDEN_FASES)
print(por_fase[["n", "media", "mediana", "desv_est", "asimetria"]].round(4).to_string())
print()
print("Kp medio por fase:")
for f in ciclo.ORDEN_FASES:
    print(f"   {f:11s} {por_fase.loc[f, 'media']:.4f}")
print()
print("→ La fase INTERMEDIA supera a la de MÁXIMO en Kp medio.")
""")

C(r"""
fig = figuras.fig02_distribucion_anual(tri, descriptivos["por_anio"])
plt.show()
""")

M(r"""
**Figura 3.** Aquí está el matiz. El año con más tormentas de toda la ventana es
**2015**, no 2014 (el máximo del ciclo 24). Y 2014, con el número de manchas más alto
del ciclo 24, tiene una de las tasas de tormenta más bajas del periodo.

Este no es un accidente de nuestros datos: es un fenómeno documentado en física solar.
La actividad geomagnética tiene **dos motores distintos**:

1. Las **eyecciones de masa coronal**, ligadas a las regiones activas y por lo tanto al
   número de manchas. Dominan cerca del máximo.
2. Las **corrientes rápidas de viento solar** que emanan de los agujeros coronales, que
   alcanzan su máxima efectividad geomagnética en la **fase descendente** del ciclo,
   cuando los agujeros coronales migran a latitudes bajas y barren la Tierra de forma
   recurrente cada 27 días.

De ahí que la fase intermedia —que en nuestra clasificación por terciles agrupa sobre
todo el descenso 2015–2017— registre el $Kp$ medio más alto.

**Conclusión matizada:** el máximo solar sí es significativamente más severo que el
mínimo ($r$ biserial $= 0.145$, tasa de tormentas $1.9\times$ mayor), pero el número de
manchas **no** es un buen predictor ordinal de la severidad geomagnética dentro del
ciclo. Quien planifique operaciones por calendario solar y solo mire el pico de manchas
va a subestimar el riesgo de la fase descendente.
""")

# ===========================================================================
# 6. Ajuste paramétrico
# ===========================================================================
M(r"""
---
# 6. ¿Qué distribución describe $Kp$ en régimen de tormenta?

## Problema real

Para dimensionar el riesgo de eventos extremos hace falta un modelo de la cola. La
pregunta secundaria 1 pide comparar Gamma, Lognormal y Weibull sobre los $Kp \geq 5$.

## Marco teórico

Modelamos el **exceso sobre el umbral**, $Y = Kp - 5$, que es el planteamiento estándar
de la teoría de valores extremos (*peaks over threshold*). Las tres familias son
positivas y de cola derecha, y se ajustan por máxima verosimilitud fijando `loc = 0`.

Aparece de inmediato un obstáculo: $Kp$ es **discreto** y hay excesos exactamente
iguales a cero (los $Kp = 5.000$), que la Gamma y la Lognormal no admiten. La solución
del proyecto original —sumar 0.005— es arbitraria. Usamos una **corrección de
continuidad** justificada: como los valores están redondeados a múltiplos de 1/3, un
$Kp$ observado de 5.000 representa el intervalo $[5 - 1/6,\ 5 + 1/6)$, y sumar medio
paso lleva el exceso al centro de su celda.
""")

C(r"""
ajustes = analisis.bloque_ajustes(tri, semilla=SEMILLA, B_ks=400)

print(f"Intervalos con tormenta: n = {ajustes['n']}")
print(f"Valores distintos de Kp en ese subconjunto: {ajustes['n_valores_distintos']}")
print(f"Exceso medio: {ajustes['media_exceso']:.4f}\n")
ajustes["tabla"][["distribucion", "parametros", "log_verosimilitud", "AIC", "dAIC",
                  "peso_Akaike", "KS_D", "KS_p_asintotico", "KS_p_bootstrap"]].round(5)
""")

M(r"""
### Dos cosas que hay que decir sobre esta tabla

**Primera: el $p$-valor asintótico de Kolmogorov-Smirnov no es válido aquí.** La prueba
KS supone que los parámetros son conocidos de antemano. Si se estiman con los mismos
datos, la distribución del estadístico $D$ cambia y el $p$-valor sale sesgado. Por eso
calculamos además un $p$-valor por **bootstrap paramétrico**, que es el procedimiento
correcto: simular del modelo ajustado, reajustar en cada réplica y comparar.

**Segunda: los tres modelos son rechazados.** $p_{\text{boot}} < 0.01$ para las tres
familias. Un diagnóstico apresurado concluiría "ninguna distribución sirve". Pero el
problema no está en las familias.
""")

C(r"""
fig = figuras.fig04_cola_tormenta(ajustes)
plt.show()
""")

M(r"""
**Figura 4.** Los gráficos QQ delatan la causa: los puntos forman **escalones**. Eso no
es un mal ajuste, es el reflejo de que los 706 valores de tormenta toman solo **11
valores distintos**. La función de distribución empírica de un dato redondeado es una
escalera de pocos peldaños, y KS mide justamente la distancia máxima a esa escalera.

## Solución algorítmica — la verosimilitud que corresponde al dato observado

Si el dato es redondeado, la verosimilitud debe serlo también. Con $h = 1/6$ (medio
paso):

$$P(Y = y) = F(y + h) - F(y - h)$$

Esta es la **verosimilitud censurada por intervalo**, y de paso resuelve el problema del
cero sin ningún truco: para $y = 0$ la probabilidad es $F(h) - F(-h) = F(h)$,
perfectamente definida. La bondad de ajuste se evalúa entonces con $\chi^2$ sobre las
celdas discretas, que es la prueba que corresponde a datos discretos.
""")

C(r"""
ajustes["tabla_discretizada"][["distribucion", "parametros", "log_verosimilitud",
                               "AIC", "dAIC", "peso_Akaike", "chi2", "chi2_gl", "chi2_p"]].round(5)
""")

C(r"""
print(f"Ganadora con el ajuste continuo ingenuo : {ajustes['ganadora']}")
print(f"Ganadora con verosimilitud censurada    : {ajustes['ganadora_discretizada']}")
print("\nCeldas del mejor ajuste censurado (residuos de Pearson):")
mejor = ajustes["ganadora_discretizada"]
print(ajustes["ajustes_discretizados"][mejor].tabla_celdas.to_string(index=False))
""")

M(r"""
## Evaluación crítica

**El tratamiento estadístico cambia la respuesta.** Con el ajuste continuo ingenuo gana
la Lognormal; con la verosimilitud correcta para datos redondeados gana la **Gamma**,
con peso de Akaike 0.96. Si hubiéramos reportado solo el primer análisis —que es lo que
suele hacerse— habríamos dado la respuesta equivocada a la pregunta secundaria 1.

**Ninguno de los tres modelos ajusta bien en términos absolutos** ($\chi^2$ sigue
rechazando), y hay una razón física clara: $Kp$ está **acotado superiormente en 9**,
mientras que Gamma, Lognormal y Weibull tienen soporte infinito. Los residuos de Pearson
lo confirman: el modelo sobre-predice la cola extrema. Ninguna distribución de soporte
no acotado puede describir bien una variable acotada.

**Qué haría falta.** Un modelo genuinamente adecuado sería discreto y acotado —una Beta-
Binomial reescalada a $\{0, 1/3, \ldots, 4\}$, o una distribución de Pareto generalizada
truncada por arriba. Queda fuera del alcance de la consigna, pero es la dirección
correcta y así lo decimos.

**Lo que sí sostiene el análisis:** dentro de las tres familias pedidas, la Gamma es la
que mejor describe la severidad de las tormentas, y su forma $\alpha \approx 0.72 < 1$
indica una densidad decreciente: **los excesos pequeños son mucho más frecuentes que los
grandes**, sin moda interior.
""")

# ===========================================================================
# 7. Intervalos de confianza
# ===========================================================================
M(r"""
---
# 7. Proporción anual de tormentas y su incertidumbre

## Problema real

¿Qué fracción del tiempo hay tormenta, y con cuánta precisión lo sabemos? Es la
pregunta secundaria 2, y es el terreno donde la autocorrelación cobra su factura.

## Marco teórico — el intervalo de Wilson

El intervalo de Wald, $\hat p \pm z\sqrt{\hat p(1-\hat p)/n}$, se comporta mal con
eventos raros: puede salirse de $[0,1]$ y su cobertura real queda lejos del 95 %.

Wilson se obtiene **invirtiendo la prueba de puntuación**: se buscan los $p$ que
cumplen $|\hat p - p| / \sqrt{p(1-p)/n} = z$. Resolviendo la cuadrática en $p$:

$$\text{centro} = \frac{\hat p + z^2/2n}{1 + z^2/n}, \qquad
  \text{radio} = \frac{z}{1 + z^2/n}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}$$

Nunca se sale de $[0,1]$ y es razonable con pocos éxitos, que es exactamente nuestro
caso: las tormentas son el 1.7 % de los intervalos.
""")

C(r"""
prop = analisis.bloque_proporciones(tri, semilla=SEMILLA, B=4000)
g = prop["global"]

print(f"Tormentas: {g['x']:,} de {g['n']:,} intervalos  →  p̂ = {g['proporcion']*100:.3f} %")
print(f"n efectivo = {g['n_efectivo']:,.0f}\n")
print("Cuatro intervalos de confianza al 95 % sobre el MISMO dato:")
for clave in ["wald", "wilson", "wilson_efectivo", "bootstrap_iid", "bootstrap_bloques"]:
    iv = g[clave]
    print(f"  {iv.metodo:42s} [{iv.inferior*100:.3f}, {iv.superior*100:.3f}] %"
          f"   amplitud {iv.amplitud*100:.4f} pp")
print(f"\nEl bootstrap por bloques es {g['factor_ensanchamiento']:.2f}× más ancho que el iid.")
""")

M(r"""
### El bootstrap por bloques, y por qué hace falta

El bootstrap ordinario remuestrea observaciones sueltas, lo que **destruye la estructura
temporal**: la muestra sintética parece independiente aunque la original no lo sea.

El *moving block bootstrap* remuestrea **tramos contiguos** de largo $L$. Cada tramo
conserva su dependencia interna, así que la variabilidad simulada la incluye. Elegimos
$L = \lceil 2\tau \rceil$: bloques de al menos dos tiempos de memoria.
""")

C(r"""
# El largo de bloque es un parámetro de afinación: reportamos la curva, no un valor.
sens = fr.sensibilidad_largo_bloque(tri["tormenta"].to_numpy().astype(float),
                                    largos=[1, 5, 9, 20, 35, 70, 150, 300],
                                    B=1200, semilla=SEMILLA)
print(sens.round(5).to_string(index=False))
print(f"\nL elegido por la regla del proyecto: "
      f"{fr.largo_bloque_recomendado(tri['tormenta'].to_numpy().astype(float))}")
""")

C(r"""
prop["tabla"][["anio", "n", "x", "proporcion", "n_efectivo",
               "wilson_inf", "wilson_sup", "boot_bloques_inf", "boot_bloques_sup",
               "amplitud_wilson", "amplitud_boot_bloques"]].round(5)
""")

C(r"""
fig = figuras.fig05_proporciones(prop)
plt.show()
""")

M(r"""
**Figura 5.** Cuatro intervalos sobre el mismo dato. La lección: **el intervalo no es
una propiedad de los datos, es una propiedad de los supuestos**. Wald y Wilson difieren
por la aproximación normal; las versiones que reconocen la autocorrelación son
sistemáticamente ~2× más anchas.

### El largo de bloque no es un detalle menor

Elegir $L = 2\tau$ parece razonable pero se queda corto: recupera solo tres cuartas partes
del ensanchamiento teórico $\sqrt{\tau}$. Un síntoma delator es que el intervalo por
bloques salga **más angosto** que la corrección analítica por $n_{\text{eff}}$, cuando
ambos estiman lo mismo. Usamos

$$L = \max\{\lceil 2\tau \rceil,\ \lceil n^{1/3} \rceil\},$$

donde el segundo término es la tasa óptima conocida (Hall, Horowitz y Jing, 1995) y actúa
como piso. Como el valor de $L$ es una decisión y no un dato, reportamos además la curva
completa de sensibilidad.

## Evaluación crítica

Reportar el intervalo de Wilson ingenuo sería reportar una precisión que no tenemos.

Nótese 2020: $n_{\text{eff}} = n$ porque solo hubo 3 tormentas en todo el año y la
serie es casi constante. Con tan pocos eventos no hay autocorrelación que estimar, y el
intervalo de Wilson es preferible al bootstrap, que con 3 éxitos es inestable. Ningún
método domina en todo régimen: hay que saber cuándo usa cada uno sus supuestos.
""")

# ===========================================================================
# 8. Estacionalidad
# ===========================================================================
M(r"""
---
# 8. Estacionalidad: verano contra invierno boreal

## Problema real

La pregunta secundaria 3 compara $Kp$ entre verano boreal (jun–ago) e invierno boreal
(dic–feb). Pero conviene decir algo antes de calcular: **no hay un mecanismo físico que
prediga esa diferencia concreta**.

Lo que sí predice la física es el **efecto Russell-McPherron**: el acoplamiento entre el
viento solar y la magnetosfera es máximo cerca de los **equinoccios**, porque la
geometría entre el campo magnético interplanetario y el eje dipolar terrestre favorece
la reconexión. Es una hipótesis con mecanismo, y por eso agregamos esa comparación.
""")

C(r"""
est = analisis.bloque_estacionalidad(tri, semilla=SEMILLA)

vi = est["verano_vs_invierno"]
print("VERANO vs INVIERNO boreal (la comparación que pide la consigna)")
print(f"  media verano   = {vi['media_verano']:.4f}")
print(f"  media invierno = {vi['media_invierno']:.4f}")
print(" ", vi["mann_whitney"])
print(" ", vi["welch"])
print(" ", vi["welch_n_efectivo"])
print(f"  d de Cohen = {vi['d_cohen']:.4f}")
print("  IC por bloques de la diferencia:", vi["ic_diferencia_bloques"])

eq = est["equinoccio_vs_solsticio"]
print("\nEQUINOCCIOS vs SOLSTICIOS (la comparación con mecanismo físico detrás)")
print(f"  media equinoccios = {eq['media_equinoccio']:.4f}")
print(f"  media solsticios  = {eq['media_solsticio']:.4f}")
print(" ", eq["mann_whitney"])
print(f"  d de Cohen = {eq['d_cohen']:.4f}")
print("  IC por bloques de la diferencia:", eq["ic_diferencia_bloques"])
""")

C(r"""
fig, ax = plt.subplots(figsize=(9, 3.8))
pm = est["por_mes"]
ax.bar(pm["mes"], pm["Kp_medio"], color=viz.AZUL, alpha=0.8, width=0.65)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["ene","feb","mar","abr","may","jun","jul","ago","sep","oct","nov","dic"])
for m in (3, 4, 9, 10):
    ax.patches[m-1].set_facecolor(viz.BERMELLON)
ax.set_ylabel("Kp medio"); ax.set_xlabel("Mes")
ax.set_ylim(pm["Kp_medio"].min()*0.9, pm["Kp_medio"].max()*1.06)
ax.set_title("Kp medio por mes: los equinoccios (naranja) destacan sobre los solsticios")
plt.tight_layout(); plt.show()
""")

M(r"""
**Figura 6.** El patrón mensual muestra dos jorobas alrededor de marzo–abril y
septiembre–octubre. Esa es la firma del efecto Russell-McPherron, y explica por qué la
comparación verano/invierno es la pregunta menos informativa que se puede hacer sobre
estacionalidad geomagnética: **ambas estaciones son solsticios**, así que compara dos
mínimos entre sí.

## Evaluación crítica

Encontramos una diferencia verano-invierno pequeña y de significancia frágil una vez
corregida por autocorrelación. La comparación equinoccios-solsticios, en cambio, da un
efecto mayor y coherente con el mecanismo conocido.

Es un buen recordatorio metodológico: **una prueba de hipótesis sin hipótesis física
detrás produce números, no conocimiento**. Contestamos lo que la consigna pide, pero
señalamos cuál es la pregunta que valía la pena hacer.
""")

# ===========================================================================
# 9. Regresión
# ===========================================================================
M(r"""
---
# 9. Regresión múltiple: ¿predice el Sol la actividad geomagnética?

## Problema real

La pregunta secundaria 4 pide predecir $Kp$ a partir de variables solares rezagadas.

## Marco teórico y decisiones de diseño

$$Kp_{\max}(t) = \beta_0 + \beta_1 SN(t-k) + \beta_2 F10.7(t-k)
  + \beta_3 \sin\!\tfrac{2\pi m}{12} + \beta_4 \cos\!\tfrac{2\pi m}{12} + \varepsilon(t)$$

Tres decisiones que hay que poder defender:

1. **Respuesta diaria, no trihoraria.** Los regresores son diarios; ajustar sobre los
   40 904 intervalos replicaría ocho veces cada valor solar.
2. **Estacionalidad en senos y cosenos.** Meter "mes" como número trataría diciembre y
   enero como opuestos. La pareja $(\sin, \cos)$ de periodo 12 respeta la circularidad
   del calendario con dos grados de libertad en vez de once variables ficticias.
3. **Errores estándar HAC (Newey-West).** Los residuos están autocorrelacionados. OLS
   sigue siendo insesgado, pero su varianza clásica está mal. Este es literalmente el
   "error a evitar" que menciona la consigna del grupo.

## Solución algorítmica

`regresion.ajustar_ols` ajusta el modelo con `statsmodels` y devuelve los errores
estándar clásicos y HAC lado a lado; `regresion.prueba_conjunta` hace las pruebas de
Wald sobre bloques de coeficientes; `regresion.validacion_cruzada` implementa los dos
esquemas de partición con sus baselines.
""")

C(r"""
reg = analisis.bloque_regresion(dia, semilla=SEMILLA)
reg["curva_rezagos"].round(4).head(12)
""")

C(r"""
fig = figuras.fig06_solar(dia, reg)
plt.show()
""")

M(r"""
**Figura 7.** La curva de correlación contra el rezago reproduce **dos escalas de
tiempo físicas** que no pusimos nosotros:

- un máximo en **~2 días**, el tiempo de tránsito Sol-Tierra típico de una eyección de
  masa coronal;
- un rebote alrededor de **25–27 días**, el periodo de rotación solar de Bartels: las
  mismas regiones activas vuelven a apuntar a la Tierra.

Que un análisis puramente estadístico recupere dos constantes físicas conocidas es la
mejor validación externa que tiene este trabajo.

### Una trampa que evitamos

El rezago que maximiza la correlación es 2 días. Elegirlo mirando los datos y luego
reportar su $p$-valor como si hubiera sido fijado de antemano es **selección post hoc**,
e infla la significancia. Por eso el modelo principal usa un rezago **fijado por física**
(2 días, tránsito de una CME), y el rezago óptimo se reporta solo como robustez. Que
ambos coincidan es afortunado, no una licencia para confundirlos.
""")

C(r"""
ols = reg["modelo_fisico"]["ols"]
print(ols, "\n")
print(ols.tabla.round(5).to_string(index=False))
print("\nFactor de inflación de la varianza (colinealidad):")
print(ols.vif.round(2).to_string(index=False))
""")

M(r"""
La columna `razon_SE` es el argumento cuantitativo del párrafo anterior: los errores
estándar HAC son hasta ~1.7× los clásicos. Los $p$-valores ingenuos estaban calculados
con un error estándar hasta un 40 % menor que el real.

El VIF de ~7 entre SN y F10.7 es esperable —ambos miden actividad solar— y explica que
el coeficiente de SN salga indistinguible de cero mientras el de F10.7 es significativo:
con dos regresores casi colineales, el modelo no puede repartir el crédito entre ellos.
No es un defecto a "corregir" eliminando uno; es información sobre lo que los datos
pueden y no pueden identificar.
""")

M(r"""
### La consigna dice `Kp ~ sunspot + F10.7 + mes`: ¿basta con senos y cosenos?

Sustituir `mes` por un par $(\sin, \cos)$ de periodo 12 es una decisión de parsimonia
que hay que **verificar**, no solo argumentar. Ajustamos también la especificación
literal, con el mes como factor de 11 variables ficticias.

El contraste destapó un error en nuestra primera especificación.
""")

C(r"""
comp = reg["modelo_mes_categorico"]["comparacion"]
print(f"R² con armónicos            : {comp['R2_armonicos']:.4f}  "
      f"({comp['parametros_armonicos']} parámetros estacionales)")
print(f"R² con mes categórico       : {comp['R2_mes_categorico']:.4f}  "
      f"({comp['parametros_mes_categorico']} parámetros estacionales)")
print()
for etiqueta, clave in [("estacionalidad completa", "prueba_conjunta_estacional"),
                        ("armónicos ANUALES", "prueba_conjunta_anual"),
                        ("armónicos SEMIANUALES", "prueba_conjunta_semianual")]:
    t = reg["modelo_fisico"][clave]
    print(f"  {etiqueta:24s} F = {t['estadistico_F']:7.2f}   p = {t['p_valor']:.3e}")
""")

M(r"""
**El armónico anual es inútil y el semianual es el que manda.** Con un solo par de
periodo 12 meses la estacionalidad salía no significativa, mientras el modelo categórico
duplicaba el $R^2$. La causa es física y ya la habíamos anticipado en la Sección 8: el
efecto Russell-McPherron predice máxima eficiencia cerca de **ambos** equinoccios, o sea
una variación **semianual** con dos máximos al año.

Ningún término de periodo 12 meses puede representar esa forma. Añadiendo el par de
periodo 6 meses, cuatro armónicos alcanzan casi exactamente el $R^2$ de las once
variables ficticias, con menos de la mitad de parámetros.

Vale la pena señalar cómo apareció el error: no lo encontramos mirando el modelo, sino
**comparándolo contra la especificación literal de la consigna**. La parsimonia es una
virtud solo después de comprobar que no se está tirando señal.
""")

M(r"""
### Por qué no se leen los coeficientes individuales

Con VIF $\approx 7$, SN y F10.7 miden lo mismo con instrumentos distintos y el modelo no
puede repartir el crédito entre ellos: uno sale con $p = 0.996$ y el otro con $p = 0.004$.
Concluir de ahí que "el flujo de radio predice y las manchas no" sería **falso**.

La pregunta bien planteada es conjunta: *¿aportan algo los índices solares, tomados como
bloque?* La responde una prueba de Wald con covarianza HAC. Lo mismo vale para la pareja
$(\sin, \cos)$: cada uno por separado no significa nada, porque la fase del ciclo anual
se reparte entre ambos.
""")

C(r"""
for etiqueta, prueba in [("índices solares", reg["modelo_fisico"]["prueba_conjunta_solar"]),
                         ("estacionalidad", reg["modelo_fisico"]["prueba_conjunta_estacional"])]:
    print(f"{etiqueta:18s} F({prueba['gl_numerador']}, {prueba['gl_denominador']}) = "
          f"{prueba['estadistico_F']:8.3f}   p = {prueba['p_valor']:.3e}")
    print(f"{'':18s} H0: {prueba['hipotesis_nula']}")
print()
print("→ Conjuntamente los índices solares SÍ aportan; la estacionalidad, controlando")
print("  por el nivel solar y sobre la severidad diaria, NO.")
""")

C(r"""
fig = figuras.fig07_diagnosticos(ols, "Diagnóstico del modelo OLS solar")
plt.show()
""")

C(r"""
print(reg["modelo_fisico"]["supuestos"].round(5).to_string(index=False))
""")

M(r"""
**Figura 8 y pruebas formales.** Los cuatro diagnósticos canónicos muestran problemas
reales:

- **Breusch-Pagan** rechaza homocedasticidad.
- **Shapiro-Wilk y Jarque-Bera** rechazan normalidad. Con $n = 5\,094$ cualquier prueba
  de normalidad rechaza ante desviaciones minúsculas, así que el QQ pesa más que el
  $p$-valor: muestra colas algo pesadas pero un centro razonable.
- **Durbin-Watson $\approx 1.02$**, muy lejos de 2: autocorrelación positiva fuerte en
  los residuos. Esto confirma que los SE HAC no eran opcionales.
- Las bandas horizontales en los paneles 1 y 3 son, otra vez, la discretización de $Kp$.
""")

C(r"""
print("Validación cruzada — modelo solar")
print(reg["modelo_fisico"]["cv_resumen"].to_string(index=False))
print("\nValidación cruzada — modelo con persistencia (Kp de ayer como regresor)")
print(reg["con_persistencia"]["cv_resumen"].to_string(index=False))
print(f"\nR² dentro de muestra:  solar = {ols.r2:.4f}   "
      f"con persistencia = {reg['con_persistencia']['ols'].r2:.4f}")
""")

M(r"""
## Evaluación crítica — el resultado incómodo, dicho sin maquillaje

**El modelo solar casi no predice.** $R^2 = 0.023$: los índices solares rezagados
explican el **2 %** de la varianza del $Kp$ máximo diario.

Peor aún, y es el punto metodológico más importante del bloque:

| Esquema | RMSE | $R^2$ fuera de muestra |
|---|---|---|
| K-fold aleatorio | ~1.30 | **+0.02** |
| TimeSeriesSplit | ~1.33 | **−0.11** |

El $R^2$ negativo significa que, prediciendo el futuro con el pasado, **el modelo es
peor que predecir siempre la media**. El K-fold aleatorio —que es el que pide la
consigna— da un número optimista porque entrena con días posteriores y evalúa en días
anteriores: en una serie autocorrelacionada eso es fuga de información desde el futuro.

Reportamos ambos y nos quedamos con el segundo, porque es el que corresponde al uso real
del modelo.

**Por qué falla, físicamente.** SN y F10.7 miden cuánta actividad hay *en el Sol*, no si
esa actividad está *apuntando a la Tierra*. Una eyección espectacular dirigida al lado
opuesto no produce ninguna tormenta. Sin información sobre la dirección y sobre el campo
magnético interplanetario —en particular la componente $B_z$, medida en el punto L1—, el
poder predictivo es estructuralmente bajo.

**El contraste con la persistencia lo confirma:** agregar $Kp$ del día anterior lleva el
$R^2$ de 0.02 a 0.26, y el $R^2$ fuera de muestra temporal a ~0.18. **El mejor predictor
de la actividad geomagnética de mañana es la de hoy, no el Sol de anteayer.** Ese es un
resultado honesto y es el que sostienen los datos.
""")

# ===========================================================================
# 10. Markov
# ===========================================================================
M(r"""
---
# 10. Cadena de Markov: por qué ningún método pudo suponer independencia

## Problema real

La pregunta secundaria 5 pide **justificar** el uso de una cadena de Markov de bajo
orden, sin implementarla. La justificación no es estética: es la misma dependencia que
obligó a corregir todos los intervalos anteriores.

## Solución algorítmica

Discretizamos $Kp$ en tres estados operativos y estimamos la matriz de transición entre
intervalos consecutivos:

| Estado | Rango | Significado |
|---|---|---|
| calma | $Kp < 3$ | condiciones tranquilas |
| activo | $3 \le Kp < 5$ | perturbación sin tormenta |
| tormenta | $Kp \ge 5$ | tormenta G1+ (NOAA) |
""")

C(r"""
mk = analisis.bloque_markov(tri)
print("Matriz de transición P(siguiente | actual):")
print(mk["transicion"].round(4).to_string())
print("\nPrueba χ² de independencia:")
for k, v in mk["independencia"].items():
    print(f"  {k:18s} {v}")
""")

C(r"""
fig = figuras.fig10_markov(mk)
plt.show()
""")

C(r"""
print("¿Reproduce la cadena de orden 1 la distribución observada?")
comparacion = pd.DataFrame({"empírica": mk["empirica"], "estacionaria": mk["estacionaria"]})
comparacion["diferencia"] = comparacion["estacionaria"] - comparacion["empírica"]
print(comparacion.round(6).to_string())
print("\nPermanencia media en cada estado:")
print(mk["horas_medias"].round(2).to_string(), "horas")
""")

M(r"""
## Evaluación crítica

La matriz tiene **diagonal dominante**, y eso es exactamente lo que invalida tratar los
intervalos como independientes:

- $P(\text{tormenta} \mid \text{calma}) = 0.002$
- $P(\text{tormenta} \mid \text{tormenta}) = 0.463$

Saber que ahora hay tormenta multiplica por **27** la probabilidad de tormenta dentro de
tres horas respecto de la tasa marginal. La $\chi^2$ rechaza la independencia con
$V$ de Cramér $= 0.49$, que es una asociación fuerte, no marginal.

La distribución estacionaria de la matriz reproduce la distribución empírica con error
menor a $10^{-4}$: una cadena de **orden 1** ya captura la dinámica de primer orden de
la serie. Y la permanencia media traduce todo a una lectura física: una tormenta dura
típicamente **5.6 horas** y la calma, **41 horas**.

Esto **cierra el argumento** que abrió el bloque descriptivo. No corregimos por
autocorrelación por prudencia genérica: lo hicimos porque la estructura markoviana de la
serie está medida y es fuerte.
""")

# ===========================================================================
# 11. Bayes
# ===========================================================================
M(r"""
---
# 11. Análisis bayesiano: modelo Beta-Binomial conjugado

## Problema real

Estimar la tasa de tormentas $p$ tratándola como una **cantidad incierta** y no como una
constante desconocida. La diferencia práctica es que podremos responder preguntas que el
marco frecuentista no permite formular, como "¿cuál es la probabilidad de que la tasa
supere el 2 %?".

## Marco teórico — de dónde sale la conjugación

Sea $X$ el número de intervalos con tormenta entre $n$. Bajo independencia,
$X \mid p \sim \text{Binomial}(n, p)$. Con prior $p \sim \text{Beta}(\alpha, \beta)$:

$$\pi(p \mid x) \propto \underbrace{p^x (1-p)^{n-x}}_{\text{verosimilitud}}
  \cdot \underbrace{p^{\alpha-1}(1-p)^{\beta-1}}_{\text{prior}}
  = p^{\alpha + x - 1}(1-p)^{\beta + n - x - 1}$$

que es el núcleo de una $\text{Beta}(\alpha + x,\ \beta + n - x)$. **Eso es toda la
conjugación**: la Beta es cerrada bajo verosimilitud binomial, y los parámetros del
prior se leen como "$\alpha$ éxitos y $\beta$ fracasos observados antes de mirar los
datos". Por eso $\alpha + \beta$ es el **tamaño de muestra equivalente** del prior, que
es la magnitud que manipularemos en el análisis de sensibilidad.

**Resúmenes de la posterior:**

$$\text{MAP} = \frac{\alpha + x - 1}{\alpha + \beta + n - 2}, \qquad
  \mathbb{E}[p \mid x] = \frac{\alpha + x}{\alpha + \beta + n}$$
""")

C(r"""
# Los tres priors del análisis de sensibilidad.
tasa_previa = float(prev["tormenta"].mean())
print(f"Tasa de tormentas del ciclo solar 23 (1996–2008): {tasa_previa*100:.3f} %")
print(f"Tasa observada en nuestra ventana (ciclos 24–25) : {tri['tormenta'].mean()*100:.3f} %")
print("→ El ciclo previo fue notablemente más activo. El prior informativo NO va a")
print("  coincidir con los datos, que es justo lo que hace informativo el ejercicio.\n")

priors = {
    "Jeffreys Beta(1/2,1/2)": bayes.prior_jeffreys(),
    "Uniforme Beta(1,1)":     bayes.prior_uniforme(),
    f"Informativo ciclo 23 (m={analisis.PESO_PRIOR_INFORMATIVO:.0f})":
        bayes.prior_informativo(tasa_previa, analisis.PESO_PRIOR_INFORMATIVO),
}
for nombre, p in priors.items():
    print(f"  {nombre:34s} α={p.alfa:8.2f}  β={p.beta:9.2f}  "
          f"media={p.media:.5f}  m={p.tamano_equivalente:.0f}")
""")

M(r"""
### Por qué el prior de Jeffreys es $\text{Beta}(1/2, 1/2)$

No es una elección arbitraria. La información de Fisher del modelo binomial es
$I(p) = n / [p(1-p)]$, y el prior de Jeffreys se define como
$\pi(p) \propto \sqrt{I(p)} \propto p^{-1/2}(1-p)^{-1/2}$, que es el núcleo de una
$\text{Beta}(1/2, 1/2)$.

Su virtud es la **invariancia ante reparametrizaciones**: si hiciéramos el análisis
sobre $\text{logit}(p)$ en vez de $p$, el prior transformado sería el prior de Jeffreys
del logit. Pesa apenas una observación equivalente, así que casi no compite con los
datos.

### Y por qué el prior informativo pesa 500 y no 37 992

El ciclo 23 aporta 37 992 intervalos. Usarlos todos equivaldría a afirmar que ambos
ciclos son **intercambiables**, lo cual es demasiado fuerte: los ciclos solares difieren
sistemáticamente en amplitud, y de hecho el 23 fue mucho más activo. Fijamos
$m = 500$ (unos dos meses de observación equivalente) y luego mostramos cómo cambiaría
el resultado con otros pesos. La elección es una decisión de modelado explícita, no un
default oculto.
""")

C(r"""
bay = analisis.bloque_bayes(tri, prev, prop, semilla=SEMILLA)

print("SENSIBILIDAD AL PRIOR — verosimilitud con n completo (40 904)")
print(bay["sensibilidad_n_completo"][["prior", "media_post", "MAP_post",
                                      "ic_inf", "ic_sup", "amplitud_ic"]].round(6).to_string(index=False))
print("\nSENSIBILIDAD AL PRIOR — verosimilitud con n efectivo (9 477)")
print(bay["sensibilidad_n_efectivo"][["prior", "media_post", "MAP_post",
                                      "ic_inf", "ic_sup", "amplitud_ic"]].round(6).to_string(index=False))
""")

M(r"""
### Un análisis de sensibilidad que sí puede detectar sensibilidad

Comparar tres priors con tamaños equivalentes 1, 2 y 500 contra una muestra de decenas de
miles de observaciones **no es un análisis de sensibilidad**: es aritmética. Que las
posteriores coincidan estaba garantizado de antemano y no constituye evidencia de nada.

La pregunta con contenido es otra: *¿cuánta confianza en que los ciclos solares son
intercambiables haría falta para cambiar la conclusión?* Eso se responde barriendo el peso
$m$ hasta el extremo de usar los 37 992 intervalos reales del ciclo 23.
""")

C(r"""
bay_previo = analisis.bloque_bayes(tri, prev, prop, semilla=SEMILLA)
print(bay_previo["barrido_peso_prior"].round(5).to_string(index=False))
print()
print("Lectura: hasta m ≈ 500 el prior apenas se nota. Con m = 5000 (medio ciclo")
print("equivalente) el MAP se desplaza casi un 40 %. La conclusión es robusta salvo")
print("que se esté dispuesto a afirmar que los ciclos solares son intercambiables,")
print("cosa que la propia física del problema desaconseja: el ciclo 23 fue mucho más")
print("activo que el 24.")
""")

M(r"""
### La corrección bayesiana por autocorrelación

La binomial supone intervalos independientes, y ya sabemos que no lo son. Reescalamos
$(x, n)$ al tamaño de muestra efectivo conservando la proporción:

$$x_{\text{eff}} = x \cdot \frac{n_{\text{eff}}}{n}, \qquad n_{\text{eff}}$$

Esto es una **verosimilitud atenuada** (*power likelihood*) con exponente
$n_{\text{eff}}/n$: mantiene el estimador puntual pero reduce la información aportada,
que es precisamente lo que la dependencia implica.

El efecto sobre la lectura del análisis de sensibilidad es notable. Con $n$ completo los
tres priors dan posteriores **indistinguibles** —los datos aplastan cualquier creencia
inicial—. Con $n_{\text{eff}}$, el prior informativo sí desplaza el MAP de forma
apreciable. Es decir: **la conclusión de que "el prior no importa" era en parte un
artefacto de haber exagerado el tamaño de muestra**.
""")

C(r"""
print("Posterior de referencia (prior de Jeffreys):")
print("  ", bay["posterior_referencia"])
print("  ", bay["posterior_efectiva"])
print()
post_eff = bay["posterior_efectiva"]
lo_hdi, hi_hdi = post_eff.hdi(0.95)
lo_ci, hi_ci = post_eff.intervalo_colas_iguales(0.95)
print(f"Intervalo creíble de colas iguales : [{lo_ci*100:.3f}, {hi_ci*100:.3f}] %")
print(f"Intervalo de máxima densidad (HDI) : [{lo_hdi*100:.3f}, {hi_hdi*100:.3f}] %")
print(f"MAP                                : {post_eff.moda*100:.3f} %")
print()
print("Comparación con el marco frecuentista sobre el mismo dato:")
for nombre, iv in bay["comparacion_frecuentista"].items():
    print(f"  {iv.metodo:42s} [{iv.inferior*100:.3f}, {iv.superior*100:.3f}] %")
""")

C(r"""
# Lo que el intervalo de confianza NO puede decir, y la posterior sí.
print(f"P(tasa de tormentas > 2 % | datos) = {bay['P_tasa_supera_2pct']:.4f}")
print()
print("Un intervalo de confianza del 95 % NO significa 'hay 95 % de probabilidad de que")
print("p esté aquí'. Significa que el PROCEDIMIENTO captura p en el 95 % de las muestras")
print("hipotéticas. La posterior sí admite la lectura probabilística directa, porque")
print("trata al parámetro como una variable aleatoria.")
""")

C(r"""
# La pregunta central, en versión bayesiana: sin prueba de hipótesis.
c = bay["conteo_fases"]
print(f"Fase de máximo: {c['x_max']} tormentas en {c['n_max']:,} intervalos")
print(f"Fase de mínimo: {c['x_min']} tormentas en {c['n_min']:,} intervalos\n")
print("  ", bay["posterior_maximo"])
print("  ", bay["posterior_minimo"])
print()
comp = bay["comparacion_fases"]
print(f"P(p_máx > p_mín | datos)   = {comp['P(p_a > p_b)']:.4f}")
print(f"Razón de tasas (mediana)   = {comp['razon_mediana']:.2f}×")
print(f"IC creíble 95 % de la razón= [{comp['razon_ic95'][0]:.2f}, {comp['razon_ic95'][1]:.2f}]×")
""")

C(r"""
fig = figuras.fig08_bayes(bay)
plt.show()
""")

M(r"""
**Figura 9.** El análisis bayesiano completo. Los paneles (b) y (c) contienen la lección
metodológica: con $n$ completo las tres posteriores se superponen; con $n_{\text{eff}}$
el prior informativo se separa visiblemente.

## Evaluación crítica

**Qué aporta el enfoque bayesiano aquí, más allá de cumplir la consigna.**

1. Permite afirmar directamente $P(p_{\max} > p_{\min} \mid \text{datos}) = 0.999$ y
   cuantificar la razón de tasas en $1.92\times\ [1.28,\ 2.95]$. El marco frecuentista
   da un $p$-valor contra una nula puntual, que responde una pregunta distinta y menos
   útil.
2. Hace **explícito** cuánta información previa se está inyectando, mediante $m$.

**Limitaciones que hay que decir.**

- La verosimilitud atenuada es una **aproximación pragmática**. La solución formal sería
  un modelo Beta-Binomial jerárquico con sobredispersión, o una cadena de Markov de dos
  estados con priors sobre las probabilidades de transición. Ambas son extensiones
  naturales de lo que la Sección 10 ya midió.
- La tasa "anual" no es un parámetro estable: la Figura 9(f) muestra que varía por un
  factor de 40 entre 2020 y 2015. Un modelo jerárquico que compartiera información entre
  años sería más apropiado que 14 posteriores independientes.
- El prior informativo se construye con el ciclo 23, **anterior** a la ventana de
  estudio. Eso es correcto: un prior no puede construirse con los mismos datos que va a
  actualizar.
""")

# ===========================================================================
# 12. MCMC
# ===========================================================================
M(r"""
---
# 12. Metropolis-Hastings desde cero

## Problema real

El modelo Beta-Binomial tiene posterior cerrada porque la Beta es conjugada de la
binomial. La **Gamma no goza de ese privilegio**: si ponemos priors sobre su forma
$\alpha$ y su escala $\theta$, la posterior

$$\pi(\alpha, \theta \mid y) \propto \prod_i \text{Gamma}(y_i; \alpha, \theta)\, \pi(\alpha)\pi(\theta)$$

no pertenece a ninguna familia conocida y su constante de normalización es una integral
bidimensional sin forma analítica.

Metropolis-Hastings esquiva el problema: **solo necesita la posterior hasta una
constante**.

## Marco teórico

Dado el estado actual $x$:

1. Proponer $x' \sim q(x' \mid x)$. Usamos una caminata aleatoria gaussiana, que es
   **simétrica**: $q(x'\mid x) = q(x \mid x')$.
2. Calcular la razón de aceptación
   $$r = \frac{\pi(x')\,q(x \mid x')}{\pi(x)\,q(x' \mid x)} = \frac{\pi(x')}{\pi(x)}$$
   donde la segunda igualdad usa la simetría de la propuesta.
3. Aceptar con probabilidad $\min(1, r)$; si no, repetir el estado actual.

La cadena tiene a $\pi$ como distribución estacionaria. La demostración descansa en el
**balance detallado**: la construcción garantiza
$\pi(x)P(x \to x') = \pi(x')P(x' \to x)$, lo que implica que $\pi$ es invariante.

### Tres detalles de implementación que sí importan

1. **Escala logarítmica con jacobiano.** $\alpha$ y $\theta$ deben ser positivos, así
   que muestreamos $(\log\alpha, \log\theta)$. El cambio de variable exige el jacobiano:
   si $u = \log\alpha$, entonces $p_U(u) = p_A(e^u)\,e^u$, o sea hay que **sumar
   $\log\alpha + \log\theta$** a la log-posterior. Omitirlo sesga la posterior hacia
   valores pequeños, y es el error más frecuente al muestrear parámetros positivos.
2. **Todo en logaritmos.** Comparar $\log u \le \log r$ evita que la verosimilitud de
   cientos de datos se desborde a cero.
3. **La adaptación se congela.** Ajustamos la escala de la propuesta durante el
   calentamiento para acercar la aceptación a ~0.30, y la **congelamos** al terminar:
   una cadena que sigue adaptándose no es markoviana y sus muestras ya no vienen de la
   posterior.
""")

C(r"""
# Antes de confiar en el muestreador, hay que VALIDARLO.
# Una cadena puede verse perfectamente sana y converger a la distribución equivocada.
val = analisis.validar_mh_contra_conjugada(semilla=SEMILLA)

print("VALIDACIÓN: caso con solución analítica conocida")
print("Si α es conocido y λ = 1/θ tiene prior Gamma(a₀, b₀), entonces")
print("    λ | y ~ Gamma(a₀ + n·α,  tasa = b₀ + Σy)   exactamente.\n")
print(f"{'':22s} {'Metropolis-Hastings':>20s} {'Analítica':>14s}")
print(f"{'media':22s} {val['media_mh']:>20.6f} {val['media_analitica']:>14.6f}")
print(f"{'percentil 2.5':22s} {val['q025_mh']:>20.6f} {val['q025_analitica']:>14.6f}")
print(f"{'percentil 97.5':22s} {val['q975_mh']:>20.6f} {val['q975_analitica']:>14.6f}")
print(f"\nError relativo de la media : {val['error_relativo_media']:.2e}")
print(f"KS contra la analítica     : p = {val['ks_contra_analitica']:.4f}  (no se rechaza)")
print(f"Tasa de aceptación         : {val['tasa_aceptacion']:.3f}")
""")

M(r"""
La coincidencia hasta la sexta cifra no es casualidad ni tolerancia generosa: si el
muestreador olvidara el jacobiano o invirtiera la razón de aceptación, la discrepancia
aparecería de inmediato. En `tests/test_bayes_mh.py` hay incluso una **prueba negativa**
que corre el mismo objetivo **sin** el jacobiano y verifica que el resultado se sesga,
para demostrar que ese término no es decorativo.
""")

C(r"""
# Ahora sí, el objetivo real: la posterior conjunta de (α, θ) de la Gamma
# para el exceso de Kp en tormenta.
mcmc = analisis.bloque_mh(tri, n_iter=30_000, n_calentamiento=10_000, semilla=SEMILLA)

print(f"Datos: {mcmc['n']} excesos de tormenta")
print(f"Tasas de aceptación por cadena: {[round(a, 3) for a in mcmc['tasas_aceptacion']]}\n")
print("Posterior en escala natural (verosimilitud CENSURADA POR INTERVALO):")
print(mcmc["resumen_natural"].round(5).to_string(index=False))
print()
print("Para contraste, con la verosimilitud CONTINUA (la que el bloque 6 descartó):")
print(mcmc["resumen_verosimilitud_continua"].round(5).to_string(index=False))
""")

M(r"""
### Coherencia: se muestrea la verosimilitud que el trabajo defiende

Sería incoherente demostrar en la Sección 6 que la verosimilitud continua es incorrecta
para un índice redondeado y después muestrear justamente esa. El objetivo del muestreador
es la posterior con **verosimilitud censurada por intervalo**.

La diferencia no es cosmética: la forma pasa de $\alpha \approx 1.45$ (continua) a
$\alpha \approx 0.72$ (censurada). Como $\alpha > 1$ implica una densidad con moda
interior y $\alpha < 1$ una densidad monótona decreciente, **la elección de verosimilitud
cambia la descripción cualitativa del fenómeno**, no el tercer decimal.
""")

C(r"""
print(f"MAP (α, θ) por MCMC : ({mcmc['MAP_natural'][0]:.4f}, {mcmc['MAP_natural'][1]:.4f})")
print(f"MLE (α, θ)          : ({mcmc['MLE'][0]:.4f}, {mcmc['MLE'][1]:.4f})")
print("\nCon priors débiles y n = 706, el MAP debe quedar muy cerca del MLE.")
print("Si se separaran, o el prior domina o la cadena no convergió.")
print("\nDiagnósticos de convergencia:")
r = mcmc["resumen_natural"]
print(f"  R̂ máximo   = {r['R_hat'].max():.5f}   (criterio habitual: < 1.01)")
print(f"  ESS mínimo = {r['ESS'].min():.0f}      (de {30_000*4:,} muestras totales)")
print(f"  Error de Monte Carlo máximo = {r['error_MC'].max():.2e}")
""")

C(r"""
fig = figuras.fig09_mcmc(mcmc, val)
plt.show()
""")

M(r"""
**Figura 10.** Diagnóstico completo. Las trazas se ven como bandas horizontales sin
tendencia ni saltos —la inspección visual que ningún diagnóstico numérico reemplaza—.
Las cuatro cadenas parten de puntos deliberadamente dispersos y terminan en la misma
región.

El panel de la posterior conjunta muestra **correlación negativa fuerte entre $\alpha$ y
$\theta$**: la Gamma tiene media $\alpha\theta$, así que los datos determinan bien el
producto pero mal cada factor por separado. Es una no-identificabilidad parcial que un
resumen marginal por sí solo escondería.

## Evaluación crítica

- **Convergencia:** $\hat R < 1.001$ y ESS de varios miles. Sin señales de problema.
- **Comprobación predictiva posterior:** el último panel compara datos simulados de la
  posterior contra los observados. El ajuste es razonable en el cuerpo y **sobre-predice
  la cola extrema**, lo mismo que vimos en la Sección 6 y por la misma razón: $Kp$ está
  acotado en 9 y la Gamma no.
- **Un MCMC no arregla un modelo mal especificado.** Muestrear perfectamente de la
  posterior de un modelo equivocado da la respuesta equivocada con mucha precisión. La
  Gamma es la mejor de las tres familias pedidas, no la distribución correcta de $Kp$.
""")

# ===========================================================================
# 13-15. Cierre
# ===========================================================================
M(r"""
---
# 13. Interpretación integrada

Cada bloque respondió una pregunta; puestos juntos cuentan una sola historia.

**1. La respuesta a la pregunta central es "sí, con matices".** El $Kp$ es
significativamente más severo en el máximo solar que en el mínimo: la tasa de tormentas
es $1.9\times$ mayor, $P(p_{\max} > p_{\min} \mid \text{datos}) = 0.999$, y la
dominancia estocástica es completa. Pero el **tamaño de efecto es pequeño** ($r$ biserial
$= 0.145$) y, sobre todo, el máximo del ciclo **no** es el periodo más tormentoso: la
fase descendente lo supera, por los agujeros coronales.

**2. Los métodos frecuentista y bayesiano coinciden numéricamente y difieren
conceptualmente.** El IC de Wilson corregido, $[1.48, 2.01]\ \%$, y el intervalo creíble,
$[1.48, 2.00]\ \%$, son casi idénticos: con $n$ grande y prior débil, el teorema de
Bernstein-von Mises predice exactamente eso. Lo que cambia es qué se puede *decir*: solo
la posterior admite "hay un 2.6 % de probabilidad de que la tasa supere el 2 %".

**3. Un solo hecho —la autocorrelación— atraviesa todo el trabajo.** Redujo el tamaño
efectivo de 40 904 a 9 477, ensanchó los intervalos $1.7\times$, bajó el estadístico de
Welch de 20.5 a 4.0, obligó a errores estándar HAC en la regresión y quedó medida en la
matriz de transición markoviana. No es una corrección técnica: es el hallazgo estructural
del dataset.

**4. El Sol explica poco de la actividad geomagnética diaria.** $R^2 = 0.02$ con índices
solares, y $R^2$ **negativo** en validación temporal. El mejor predictor del $Kp$ de
mañana es el $Kp$ de hoy ($R^2 = 0.26$). Falta la variable que importa: la componente
$B_z$ del campo interplanetario, que no está en este dataset.

**5. El tratamiento estadístico correcto cambió una respuesta.** Con el ajuste continuo
ingenuo ganaba la Lognormal; con la verosimilitud censurada por intervalo —la que
corresponde a datos redondeados— gana la Gamma. La diferencia no es cosmética.
""")

M(r"""
---
# 14. Limitaciones y validez

**Limitaciones de los datos**

1. **$Kp$ es discreto y acotado en 9.** Ninguna distribución continua de soporte
   infinito puede describirlo bien en la cola. El modelo apropiado sería discreto y
   truncado.
2. **$Kp$ satura.** Por construcción no distingue entre una tormenta severa y una
   extrema una vez alcanzado el techo de la escala. Los eventos de mayor interés
   práctico son justo los peor resueltos.
3. **Una ventana de 14 años cubre poco más de un ciclo solar.** Las comparaciones entre
   fases se apoyan en un solo máximo (ciclo 24) y un solo mínimo profundo (2019-2020).
   Con $n = 1$ ciclo, la generalización a otros ciclos es una extrapolación.
4. **El ciclo 24 fue anómalamente débil.** Nuestro "máximo solar" es el más flojo en un
   siglo, lo que probablemente **atenúa** el contraste medido.
5. **Cobertura geográfica.** $Kp$ agrega trece observatorios subaurorales, casi todos del
   hemisferio norte y ninguno en Sudamérica. No describe bien la respuesta geomagnética
   en latitudes bajas, como el Perú.

**Limitaciones de los métodos**

6. **La verosimilitud atenuada por $n_{\text{eff}}$ es una aproximación**, no un modelo
   generativo. La alternativa formal es jerárquica o markoviana.
7. **La clasificación por terciles es una decisión.** La verificamos contra una regla
   alternativa (ventanas fijas del ciclo 24) y la conclusión se mantiene, pero la
   magnitud del efecto depende de dónde se pongan los cortes.
8. **El suavizado de 13 meses es centrado**, o sea usa información de hasta 6 meses
   posteriores. Para *clasificar retrospectivamente* la fase de un periodo histórico eso
   es correcto y es la norma del SIDC; **no** sería válido para clasificar en tiempo real.
9. **El rezago óptimo se eligió mirando los datos.** Lo manejamos usando un rezago fijado
   por física en el modelo principal, pero la advertencia queda registrada.
10. **Asociación, no causalidad.** Nada aquí identifica un efecto causal. Todo el trabajo
    es descriptivo y predictivo.

**Uso ético de los datos**

Los datos son índices geofísicos agregados: no hay individuos, no hay riesgo de
reidentificación y no hay poblaciones vulnerables afectadas. Se respetan ambas licencias
(CC BY 4.0 y CC BY-NC 4.0) y se cita cada fuente. El uso es académico y sin fines de
lucro.
""")

M(r"""
---
# 15. Conclusiones

1. **Existe evidencia estadística sólida** de que $Kp$ es más severo durante el máximo
   solar que durante el mínimo. La tasa de tormentas pasa de $0.98\ \%$ a $1.89\ \%$
   ($1.92\times$; IC creíble 95 %: $[1.28, 2.95]\times$), con dominancia estocástica
   completa y $P(p_{\max} > p_{\min} \mid \text{datos}) = 0.999$.

2. **El efecto es real pero pequeño en magnitud.** $d$ de Cohen $= 0.249$, $r$ biserial
   $= 0.145$: la probabilidad de que un intervalo del máximo supere a uno del mínimo es
   ~57 %, no 90 %. Los $p$-valores astronómicos que produce el análisis ingenuo son un
   artefacto del tamaño de muestra, no una medida de importancia.

3. **El número de manchas no ordena la severidad geomagnética dentro del ciclo.** La
   fase intermedia (descendente) registra el $Kp$ medio más alto, y 2015 —no 2014—
   es el año más tormentoso. Es la firma de las corrientes rápidas de los agujeros
   coronales, y tiene consecuencias operativas directas: planificar solo por el pico de
   manchas subestima el riesgo del descenso.

4. **La autocorrelación es el hecho estructural del dataset**, no un detalle. $n$ efectivo
   $= 9\,477$ frente a $n = 40\,904$; los intervalos honestos son $1.7\times$ más anchos
   que los ingenuos.

5. **Los índices solares tienen poder predictivo bajo** sobre el $Kp$ diario
   ($R^2 = 0.02$; negativo en validación temporal). La persistencia lo supera ampliamente
   ($R^2 = 0.26$). Predecir tormentas geomagnéticas requiere datos de viento solar en
   L1, no solo observaciones del disco solar.

6. **Frecuentista y bayesiano coinciden aquí**, como predice Bernstein-von Mises, pero el
   segundo permite afirmaciones probabilísticas directas sobre el parámetro y hace
   explícita la información previa.

7. **Dentro de las tres familias pedidas, la Gamma describe mejor la cola de tormenta**
   ($w_{\text{Akaike}} = 0.96$ con la verosimilitud correcta), aunque ninguna ajusta bien
   en términos absolutos porque $Kp$ está acotado en 9.
""")

M(r"""
---
# 16. Declaración individual de contribución

**Grupo 1** · Periodo 2026-1

| Miembro | Tareas asumidas | % contrib. | Firma |
|---|---|---|---|
| Aldo Ygnacio Arriola Córdova | | | |
| Niels Víctor Pacheco Barrios | | | |
| David Saúl Quispe Calloapaza | | | |

*Declaramos que todos los miembros conocen y entienden la totalidad del proyecto,
incluido el análisis bayesiano, y son capaces de explicar cualquier sección durante la
sustentación oral.*

*(La versión firmada está en `docs/declaracion_contribucion.md` y en el informe PDF.)*

---

# 17. Declaración de uso de IA

| Herramienta | Propósito | Sección | Nivel de uso |
|---|---|---|---|
| Claude (Anthropic) | Depuración de código, sugerencias de redacción, revisión adversarial del análisis estadístico | Todas | Asistencia; el diseño estadístico, la interpretación y las conclusiones son del grupo |

*Declaramos que entendemos plenamente todo el contenido del informe y del notebook,
incluido el análisis bayesiano y el código del sampler Metropolis-Hastings, y que somos
capaces de explicar cualquier parte del trabajo.*

*(Versión completa y firmada en `docs/declaracion_uso_ia.md`.)*

---

## Referencias

- Bartels, J. (1949). The standardized index Ks and the planetary index Kp.
  *IATME Bulletin*, 12b, 97-120.
- Clette, F. y Lefèvre, L. (2016). The New Sunspot Number: assembling all corrections.
  *Solar Physics*, 291. https://doi.org/10.1007/s11207-016-1014-y
- Gelman, A. y Rubin, D. B. (1992). Inference from iterative simulation using multiple
  sequences. *Statistical Science*, 7(4), 457-472.
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their
  applications. *Biometrika*, 57(1), 97-109.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary
  observations. *The Annals of Statistics*, 17(3), 1217-1241.
- Matzka, J., Stolle, C., Yamazaki, Y., Bronkalla, O. y Morschhauser, A. (2021).
  The geomagnetic Kp index and derived indices of geomagnetic activity.
  *Space Weather*, 19. https://doi.org/10.1029/2020SW002641
- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H. y Teller, E.
  (1953). Equation of state calculations by fast computing machines.
  *The Journal of Chemical Physics*, 21(6), 1087-1092.
- Newey, W. K. y West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  *Econometrica*, 55(3), 703-708.
- Richardson, I. G. y Cane, H. V. (2012). Solar wind drivers of geomagnetic storms
  during more than four solar cycles. *Journal of Space Weather and Space Climate*, 2.
- Russell, C. T. y McPherron, R. L. (1973). Semiannual variation of geomagnetic
  activity. *Journal of Geophysical Research*, 78(1), 92-108.
- Tapping, K. F. (2013). The 10.7 cm solar radio flux (F10.7). *Space Weather*, 11,
  394-406. https://doi.org/10.1002/swe.20064
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical
  inference. *Journal of the American Statistical Association*, 22(158), 209-212.
""")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ejecutar", action="store_true",
                        help="ejecuta el notebook y guarda las salidas")
    args = parser.parse_args()

    nb = nbf.v4.new_notebook(cells=celdas)
    nb.metadata = {
        "kernelspec": {"display_name": "MCC002 (Kp)", "language": "python",
                       "name": "mcc002-kp"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
        "title": "MCC002 - Trabajo Final - Grupo 1: clima espacial y geomagnetismo",
        "authors": [{"name": "Aldo Ygnacio Arriola Cordova"},
                    {"name": "Niels Victor Pacheco Barrios"},
                    {"name": "David Saul Quispe Calloapaza"}],
    }
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, DESTINO)
    n_md = sum(1 for c in celdas if c.cell_type == "markdown")
    n_code = sum(1 for c in celdas if c.cell_type == "code")
    print(f"[+] {DESTINO.relative_to(RAIZ)}: {len(celdas)} celdas "
          f"({n_md} markdown, {n_code} codigo)")

    if args.ejecutar:
        print("[>] ejecutando el notebook de extremo a extremo ...")
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
               "--execute", "--inplace", "--ExecutePreprocessor.timeout=1800",
               str(DESTINO)]
        res = subprocess.run(cmd, cwd=RAIZ)
        if res.returncode != 0:
            print("[X] la ejecucion fallo", file=sys.stderr)
            return res.returncode
        print("[+] el notebook se ejecuto completo sin errores")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
