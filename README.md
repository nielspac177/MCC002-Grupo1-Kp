# ¿Es el índice Kp más severo durante los máximos solares?

**MCC002 — Probabilidad y Estadística Computacional · Trabajo Práctico Final Integrador**
Maestría en Ciencia de la Computación, mención Computación Científica
Facultad de Ciencias — Universidad Nacional de Ingeniería · Periodo 2026-1

**Grupo 1 — Clima espacial y geomagnetismo**
Aldo Ygnacio Arriola Córdova · Niels Víctor Pacheco Barrios · David Saúl Quispe Calloapaza

---

## La pregunta

> ¿Existe evidencia estadística de que el índice geomagnético **Kp** es significativamente
> más severo durante los máximos del ciclo solar que durante los mínimos, y cómo se
> distribuye Kp condicional al ciclo?

## La respuesta, en tres frases

1. **Sí, y el efecto es pequeño.** La tasa de tormentas (Kp ≥ 5) pasa de 0.98 % en la fase
   de mínimo a 1.89 % en la de máximo (**1.92×**), con dominancia estocástica completa y
   *P*(p<sub>máx</sub> > p<sub>mín</sub> | datos) = 0.999. Pero *d* de Cohen = 0.249 y la
   probabilidad de que un intervalo del máximo supere a uno del mínimo es 0.535, no 0.90.

2. **El número de manchas no ordena la severidad dentro del ciclo.** La fase *descendente*
   registra el Kp medio más alto (1.770 frente a 1.702 en el máximo) y 2015 —no 2014, el
   máximo del ciclo 24— es el año más tormentoso. Es la firma de las corrientes rápidas de
   viento solar procedentes de agujeros coronales.

3. **Los índices solares no predicen el Kp diario.** R² = 0.02, y *negativo* en validación
   temporal. El mejor predictor del Kp de mañana es el Kp de hoy (R² = 0.27).

---

## Reproducción completa

```bash
git clone https://github.com/nielspac177/MCC002-Grupo1-Kp
cd MCC002-Grupo1-Kp
make todo
```

`make todo` encadena: entorno → descarga → datasets → análisis → figuras → pruebas →
notebook ejecutado → informe PDF → diapositivas PDF. En un clon limpio produce exactamente
los mismos números.

| Objetivo | Qué hace |
|---|---|
| `make entorno` | crea `.venv` con las versiones fijadas en `requirements.txt` |
| `make datos` | descarga de GFZ Potsdam y WDC-SILSO, registrando el hash SHA-256 |
| `make dataset` | construye los datasets analíticos y el diccionario de variables |
| `make analisis` | análisis completo, 10 figuras y 117 macros LaTeX |
| `make pruebas` | 91 pruebas unitarias |
| `make notebook` | genera y **ejecuta** el notebook de extremo a extremo |
| `make informe` / `make slides` | compila los PDF |
| `make entregable` | arma el `.zip` con la convención de nombres del curso |

**Requisitos:** Python 3.10+ y una distribución de LaTeX con `pdflatex` (solo para los PDF).

---

## Estructura

```
├── src/kp_mcc002/          el análisis, separado del notebook y con pruebas
│   ├── datos.py            lectura de los archivos crudos y armado de paneles
│   ├── limpieza.py         detección de ráfagas de radio en F10.7
│   ├── ciclo.py            fase del ciclo solar (suavizado de 13 meses, terciles)
│   ├── frecuentista.py     IC, bootstrap por bloques, n efectivo, MLE censurado
│   ├── regresion.py        OLS, errores HAC, pruebas conjuntas, validación cruzada
│   ├── bayes.py            Beta-Binomial conjugado, MAP, HDI, sensibilidad al prior
│   ├── mh.py               Metropolis-Hastings desde cero y sus diagnósticos
│   ├── markov.py           matriz de transición empírica
│   ├── analisis.py         orquestación por bloques temáticos
│   └── figuras.py, viz.py  las 10 figuras y el estilo común
├── tests/                  91 pruebas contra implementaciones de referencia
├── scripts/                descarga · datasets · análisis · generación del notebook
├── notebooks/              MCC002_Grupo1_Notebook.ipynb (ejecutable de punta a punta)
├── informe/                LaTeX de 15 secciones → MCC002_Grupo1_Informe.pdf
├── slides/                 Beamer 15 min + respaldo → MCC002_Grupo1_Slides.pdf
├── figures/                las 10 figuras en PNG y PDF vectorial
├── resultados/             resultados.json · macros.tex · tablas/
├── data/                   datasets derivados, diccionario y procedencia
└── docs/                   decisiones de diseño y declaraciones firmables
```

---

## Dónde está cada requisito del enunciado

| Requisito | Ubicación |
|---|---|
| Ajuste paramétrico MLE | `frecuentista.ajustar_distribucion`, notebook §6 |
| IC analítico (Wilson) | `frecuentista.ic_wilson`, notebook §7 |
| IC por bootstrap | `frecuentista.bootstrap_iid` y `bootstrap_bloques`, notebook §7 |
| Prueba de hipótesis + tamaño de efecto | `bloque_pregunta_central`, notebook §5 |
| Regresión múltiple (statsmodels) | `regresion.ajustar_ols`, notebook §9 |
| 4 diagnósticos canónicos | `figuras.fig07_diagnosticos` |
| Breusch-Pagan / Shapiro-Wilk | `regresion.pruebas_supuestos` |
| Validación cruzada *k*-fold | `regresion.validacion_cruzada` (k-fold **y** TimeSeriesSplit) |
| Bayes conjugado + MAP + IC creíble | `bayes.py`, notebook §11 |
| Sensibilidad al prior (≥ 2 priors) | `bayes.analisis_sensibilidad` + barrido de pesos |
| Metropolis-Hastings desde cero | `mh.py`, notebook §12 |
| Cadena de Markov (justificación) | `markov.py`, notebook §10 |
| ≥ 6 figuras de calidad publicable | `figures/` (10 figuras) |
| Reproducibilidad y semilla | `SEMILLA = 20260101`, `requirements.txt`, `Makefile` |

---

## Decisiones que conviene conocer antes de leer el código

**Las fases se definen antes de mirar Kp.** Terciles del número de manchas suavizado a 13
meses (norma SIDC). Solo información solar: la clasificación no puede contaminarse con el
desenlace que se quiere medir. Verificado contra una regla alternativa que usa las fechas
oficiales del ciclo 24.

**Nada supone independencia sin corregirlo.** El tiempo de autocorrelación integrado es de
141 intervalos para Kp (unas 424 horas) y de 4.3 para el indicador de tormenta. Cada
procedimiento clásico va acompañado de su versión corregida, y la comparación entre ambas
es parte del resultado.

**Kp es discreto y acotado.** Los valores son múltiplos de 1/3 y no pasan de 9. Los ajustes
paramétricos usan la verosimilitud censurada por intervalo, *P*(Y=y) = F(y+h) − F(y−h),
que es la que corresponde a un dato redondeado. Eso **cambia la respuesta**: con el ajuste
continuo ingenuo gana la Lognormal; con la verosimilitud correcta gana la Gamma.

**Ninguna cifra de los PDF está escrita a mano.** El análisis emite `resultados/macros.tex`
con 117 cantidades y el informe y las diapositivas las consumen. El informe, el notebook y
la exposición no pueden contradecirse.

**El modo de desarrollo no puede publicar.** `ejecutar_analisis.py --rapido` usa menos
repeticiones de bootstrap y MCMC, y el script se **niega por código** a escribir en
`resultados/` cuando está activo, para que ningún PDF cite cifras calculadas con menos
repeticiones de las declaradas.

---

## Datos y licencias

| Fuente | Contenido | Licencia | Cita |
|---|---|---|---|
| GFZ Potsdam, Obs. de Niemegk | Kp, ap, Ap, SN y F10.7 diarios desde 1932 | CC BY 4.0 | Matzka et al. (2021), [doi:10.1029/2020SW002641](https://doi.org/10.1029/2020SW002641) |
| WDC-SILSO, Real Obs. de Bélgica | Número diario de manchas solares v2.0 | CC BY-NC 4.0 | Clette y Lefèvre (2016), [doi:10.1007/s11207-016-1014-y](https://doi.org/10.1007/s11207-016-1014-y) |

Los archivos crudos no se versionan (8.4 MB); `scripts/descargar_datos.py` los obtiene y
deja constancia de la fecha y el hash SHA-256 en `data/raw/PROCEDENCIA.json`. La licencia
CC BY-NC del número de manchas **prohíbe el uso comercial**; este trabajo es académico y
sin fines de lucro. El código está bajo licencia MIT (ver `LICENSE`).

---

## Limitaciones que reconocemos

- Kp está **acotado en 9**: ninguna distribución de soporte infinito describe bien su cola,
  y ninguna de las tres familias pedidas pasa la bondad de ajuste en términos absolutos.
- Catorce años cubren poco más de **un** ciclo solar. Con *n* = 1 ciclo, generalizar a otros
  ciclos es extrapolar.
- El ciclo 24 fue el más débil en un siglo, lo que probablemente **atenúa** el contraste.
- La corrección por *n* efectivo es una aproximación pragmática (verosimilitud atenuada),
  no un modelo generativo; lo formal sería jerárquico o markoviano.
- Kp agrega trece observatorios subaurorales, ninguno en Sudamérica: no describe bien la
  respuesta geomagnética en latitudes bajas.
- **Asociación, no causalidad.**
