# Severidad del índice geomagnético Kp en relación con la fase del ciclo solar

**MCC002 — Probabilidad y Estadística Computacional · Trabajo Práctico Final Integrador**
Maestría en Ciencia de la Computación, mención Computación Científica
Facultad de Ciencias — Universidad Nacional de Ingeniería · Periodo 2026-1

**Grupo 1 — Clima espacial y geomagnetismo**
Aldo Ygnacio Arriola Córdova · Niels Víctor Pacheco Barrios · David Saúl Quispe Calloapaza

---

## Pregunta de investigación

Este trabajo examina si existe evidencia estadística de que el índice geomagnético
Kp es significativamente más severo durante los máximos del ciclo solar que durante
los mínimos, y de qué manera se distribuye Kp condicionalmente a la fase del ciclo.

## Resultados principales

El análisis de 40 904 observaciones trihorarias correspondientes al periodo
2010-2023 sostiene tres conclusiones.

En primer lugar, la diferencia existe y su magnitud es moderada. La tasa de
tormentas geomagnéticas (Kp ≥ 5) asciende de 0.98 % en la fase de mínimo a 1.89 %
en la de máximo, lo que supone un factor de 1.92, con dominancia estocástica
completa y una probabilidad posterior *P*(p<sub>máx</sub> > p<sub>mín</sub> | datos)
de 0.999. Ahora bien, el tamaño del efecto es pequeño: la *d* de Cohen vale 0.249 y
la probabilidad de que una observación tomada al azar en la fase de máximo supere a
otra de la fase de mínimo es de 0.535.

En segundo lugar, el número de manchas solares no ordena la severidad geomagnética
dentro del ciclo. La fase descendente registra el valor medio de Kp más alto (1.770
frente a 1.702 en la fase de máximo) y el año más tormentoso del periodo es 2015 y
no 2014, que constituye el máximo del ciclo 24. El patrón corresponde a las
corrientes rápidas de viento solar procedentes de agujeros coronales, cuya
efectividad geomagnética alcanza su punto más alto durante el descenso del ciclo.

En tercer lugar, los índices solares carecen de capacidad predictiva sobre el valor
diario de Kp. El coeficiente de determinación asciende a 0.04 dentro de muestra y
resulta negativo bajo validación temporal. Un modelo que incorpora la persistencia
de la propia serie alcanza 0.28.

---

## Reproducción

```bash
git clone https://github.com/nielspac177/MCC002-Grupo1-Kp
cd MCC002-Grupo1-Kp
make todo
```

El objetivo `todo` encadena la creación del entorno, la descarga de los datos, la
construcción de los conjuntos analíticos, el análisis, la generación de figuras, la
ejecución de las pruebas, la ejecución del notebook y la compilación de los dos
documentos en PDF. Sobre un clon limpio produce exactamente las mismas cifras.

| Objetivo | Descripción |
|---|---|
| `make entorno` | crea `.venv` con las versiones fijadas en `requirements.txt` |
| `make datos` | descarga desde GFZ Potsdam y WDC-SILSO, registrando el hash SHA-256 |
| `make dataset` | construye los conjuntos analíticos y el diccionario de variables |
| `make analisis` | ejecuta el análisis, genera 10 figuras y 125 macros de LaTeX |
| `make pruebas` | ejecuta las 91 pruebas unitarias |
| `make notebook` | genera el notebook y lo ejecuta de principio a fin |
| `make informe` / `make slides` | compila los documentos en PDF |
| `make entregable` | construye el archivo comprimido según la convención del curso |

El proyecto requiere Python 3.10 o superior, y una distribución de LaTeX con
`pdflatex` para la compilación de los documentos.

---

## Organización del repositorio

```
├── src/kp_mcc002/          análisis, separado del notebook y cubierto por pruebas
│   ├── datos.py            lectura de archivos crudos y construcción de paneles
│   ├── limpieza.py         detección de ráfagas de radio en la serie F10.7
│   ├── ciclo.py            fase del ciclo solar (suavizado de 13 meses, terciles)
│   ├── frecuentista.py     intervalos, bootstrap por bloques, tamaño efectivo, MLE censurado
│   ├── regresion.py        OLS, errores HAC, pruebas conjuntas, validación cruzada
│   ├── bayes.py            Beta-Binomial conjugado, MAP, HDI, sensibilidad al prior
│   ├── mh.py               Metropolis-Hastings implementado desde cero y diagnósticos
│   ├── markov.py           matriz de transición empírica
│   ├── analisis.py         orquestación por bloques temáticos
│   └── figuras.py, viz.py  las diez figuras y el estilo gráfico común
├── tests/                  91 pruebas contra implementaciones de referencia
├── scripts/                descarga, conjuntos de datos, análisis, generación del notebook
├── notebooks/              MCC002_Grupo1_Notebook.ipynb, ejecutable de principio a fin
├── informe/                fuente LaTeX de 15 secciones y MCC002_Grupo1_Informe.pdf
├── slides/                 fuente Beamer y MCC002_Grupo1_Slides.pdf
├── figures/                las diez figuras en formato PNG y PDF vectorial
├── resultados/             resultados.json, macros.tex y tablas/
├── data/                   conjuntos derivados, diccionario y procedencia
└── docs/                   registro de decisiones y declaraciones para firma
```

---

## Correspondencia con los requisitos del enunciado

| Requisito | Ubicación |
|---|---|
| Ajuste paramétrico por máxima verosimilitud | `frecuentista.ajustar_distribucion`, notebook §6 |
| Intervalo de confianza analítico (Wilson) | `frecuentista.ic_wilson`, notebook §7 |
| Intervalo de confianza por bootstrap | `frecuentista.bootstrap_iid` y `bootstrap_bloques`, notebook §7 |
| Prueba de hipótesis con tamaño de efecto | `bloque_pregunta_central`, notebook §5 |
| Regresión múltiple con statsmodels | `regresion.ajustar_ols`, notebook §9 |
| Cuatro diagnósticos canónicos | `figuras.fig07_diagnosticos` |
| Prueba formal de supuestos | `regresion.pruebas_supuestos` |
| Validación cruzada k-fold | `regresion.validacion_cruzada` (k-fold y partición temporal) |
| Modelo bayesiano conjugado, MAP e intervalo creíble | `bayes.py`, notebook §11 |
| Análisis de sensibilidad al prior | `bayes.analisis_sensibilidad` y barrido de pesos |
| Muestreador Metropolis-Hastings desde cero | `mh.py`, notebook §12 |
| Justificación de la cadena de Markov | `markov.py`, notebook §10 |
| Seis o más figuras de calidad publicable | `figures/`, diez figuras |
| Reproducibilidad y semilla | `SEMILLA = 20260101`, `requirements.txt`, `Makefile` |

---

## Decisiones metodológicas relevantes

Las decisiones que se enumeran a continuación condicionan la lectura del código y
se documentan en detalle en `docs/decisiones_de_diseno.md`.

**Definición de las fases.** La clasificación emplea terciles del número de manchas
solares suavizado a trece meses, según la norma del SIDC, y quedó fijada antes de
examinar los valores de Kp. Al utilizar exclusivamente información solar, la
asignación de fases no puede contaminarse con el desenlace que se pretende medir. La
regla se verificó frente a una alternativa construida sobre las fechas oficiales del
ciclo 24.

**Corrección por dependencia temporal.** El tiempo de autocorrelación integrado
alcanza 141 intervalos en el caso de Kp, equivalentes a unas 424 horas, y 4.3
intervalos en el del indicador de tormenta. Cada procedimiento clásico se reporta
junto con su versión corregida, y la comparación entre ambas forma parte de los
resultados.

**Naturaleza discreta y acotada del índice.** Los valores de Kp son múltiplos de un
tercio y no superan el valor 9. Los ajustes paramétricos emplean por ello la
verosimilitud censurada por intervalo, P(Y = y) = F(y + h) − F(y − h), que es la que
corresponde a un dato redondeado. El cambio altera el resultado: bajo el ajuste
continuo la distribución seleccionada es la Lognormal, mientras que bajo la
verosimilitud correcta lo es la Gamma.

**Generación automática de las cifras.** El análisis emite 125 cantidades en
`resultados/macros.tex`, que el informe y las diapositivas consumen mediante macros.
Ninguna cifra de los documentos finales se transcribe manualmente, de modo que las
inconsistencias entre informe, notebook y exposición resultan imposibles por
construcción.

**Restricción del modo de desarrollo.** La opción `--rapido` de
`ejecutar_analisis.py` reduce el número de repeticiones del bootstrap y del
muestreador MCMC. El script rechaza por construcción la escritura en `resultados/`
bajo esa opción, con el fin de que ningún documento cite cifras calculadas con menos
repeticiones de las declaradas.

---

## Datos y licencias

| Fuente | Contenido | Licencia | Cita |
|---|---|---|---|
| GFZ Potsdam, Obs. de Niemegk | Kp, ap, Ap, SN y F10.7 diarios desde 1932 | CC BY 4.0 | Matzka et al. (2021), [doi:10.1029/2020SW002641](https://doi.org/10.1029/2020SW002641) |
| WDC-SILSO, Real Obs. de Bélgica | Número diario de manchas solares v2.0 | CC BY-NC 4.0 | Clette y Lefèvre (2016), [doi:10.1007/s11207-016-1014-y](https://doi.org/10.1007/s11207-016-1014-y) |

Los archivos crudos, que ocupan 8.4 MB, no se versionan. El script
`scripts/descargar_datos.py` los obtiene y deja constancia de la fecha de descarga y
del hash SHA-256 de cada uno en `data/raw/PROCEDENCIA.json`. La licencia CC BY-NC
del número de manchas solares prohíbe el uso comercial; el presente trabajo es
académico y carece de fines de lucro. El código se distribuye bajo licencia MIT,
según se consigna en `LICENSE`.

---

## Limitaciones

El índice Kp está acotado superiormente en el valor 9, de modo que ninguna
distribución de soporte infinito describe adecuadamente su cola, y ninguna de las
tres familias contempladas en la consigna supera la prueba de bondad de ajuste en
términos absolutos.

La ventana de catorce años cubre poco más de un ciclo solar completo, por lo que
extender las conclusiones a otros ciclos constituye una extrapolación. El ciclo 24
fue además el más débil del último siglo, circunstancia que probablemente atenúa el
contraste medido.

La corrección por tamaño de muestra efectivo constituye una aproximación pragmática
mediante verosimilitud atenuada, y no un modelo generativo; la solución formal
requeriría una especificación jerárquica o markoviana.

El índice agrega las mediciones de trece observatorios subaurorales, ninguno de
ellos situado en Sudamérica, de manera que no describe adecuadamente la respuesta
geomagnética en latitudes bajas.

Por último, todos los resultados corresponden a relaciones de asociación. El diseño
del estudio no permite identificar efectos causales.
