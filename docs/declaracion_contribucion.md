# Declaración individual de contribución

**Grupo:** 1 — Clima espacial y geomagnetismo
**Curso:** MCC002 — Probabilidad y Estadística Computacional
**Periodo:** 2026-1

| Miembro | Tareas asumidas | % contrib. | Firma |
|---|---|---|---|
| Aldo Ygnacio Arriola Córdova | | | |
| Niels Víctor Pacheco Barrios | | | |
| David Saúl Quispe Calloapaza | | | |

Declaramos que todos los miembros conocen y entienden la totalidad del proyecto,
incluido el análisis bayesiano, y son capaces de explicar cualquier sección durante
la sustentación oral.

Firmas: ______________________  ______________________  ______________________

Fecha: ____ / ____ / 2026

---

## Guía para completar esta declaración

El enunciado establece que **todos los miembros son corresponsables del proyecto en
su totalidad** y que cualquier integrante puede ser interrogado sobre cualquier tabla,
figura, prueba, conclusión o línea de código. Repartir las tareas no reparte la
responsabilidad.

Para preparar la sustentación, cada integrante debería poder responder sin apoyo:

**Sobre el diseño**
- ¿Por qué las fases del ciclo se definen con terciles del número de manchas suavizado
  y no con Kp? ¿Qué problema evita esa decisión?
- ¿Por qué la regresión se ajusta sobre el panel diario y las proporciones sobre el
  trihorario?

**Sobre la inferencia frecuentista**
- Derivar el intervalo de Wilson invirtiendo la prueba de puntuación.
- Explicar qué mide el tiempo de autocorrelación integrado y por qué la regla de Geyer
  usa sumas apareadas en vez de cortar en el primer rho negativo.
- Explicar por qué el bootstrap por bloques da un intervalo más ancho que el ordinario,
  y cómo se elige el largo de bloque.
- Explicar por qué el p-valor de 1e-97 no debe creerse, y qué queda tras corregirlo.

**Sobre la regresión**
- ¿Qué corrige Newey-West y qué no corrige?
- Con VIF ≈ 7, ¿por qué no se leen los coeficientes individuales? ¿Qué se reporta en
  su lugar?
- ¿Por qué el R² fuera de muestra es negativo con TimeSeriesSplit y positivo con
  k-fold aleatorio?

**Sobre el análisis bayesiano**
- Derivar la posterior Beta-Binomial desde la verosimilitud y el prior.
- Derivar el prior de Jeffreys a partir de la información de Fisher del modelo binomial.
- Explicar qué significa el tamaño de muestra equivalente del prior y por qué se eligió
  m = 500 y no 37 992.
- Explicar la diferencia entre un intervalo de confianza y uno creíble.

**Sobre el sampler Metropolis-Hastings**
- Escribir la razón de aceptación y explicar por qué q se cancela con propuesta simétrica.
- Explicar el balance detallado y por qué implica que pi es invariante.
- Explicar cuándo hace falta el jacobiano al muestrear en escala logarítmica y cuándo no
  (y por qué en `log_posterior_gamma` NO va, pero en el caso conjugado SÍ).
- Explicar por qué la adaptación se congela al terminar el calentamiento.
- Interpretar R-hat y ESS.
