# Declaración individual de contribución

**Grupo:** 1 — Clima espacial y geomagnetismo
**Curso:** MCC002 — Probabilidad y Estadística Computacional
**Periodo:** 2026-1

| Miembro | Tareas asumidas | % contrib. | Firma |
|---|---|---|---|
| Aldo Ygnacio Arriola Córdova | | | |
| Niels Víctor Pacheco Barrios | | | |
| David Saúl Quispe Calloapaza | | | |

Declaramos que todos los miembros conocen y comprenden la totalidad del proyecto,
incluido el análisis bayesiano, y que se encuentran en condiciones de explicar cualquier
sección durante la sustentación oral.

Firmas: ______________________  ______________________  ______________________

Fecha: ____ / ____ / 2026

---

## Orientación para completar la declaración

El enunciado establece que todos los miembros son corresponsables del proyecto en su
totalidad, y que cualquier integrante puede ser interrogado sobre cualquier tabla,
figura, prueba, conclusión o línea de código. La distribución de tareas no distribuye,
por tanto, la responsabilidad sobre el conjunto.

Con vistas a la sustentación, cada integrante debería estar en condiciones de responder
sin apoyo las preguntas que se enumeran a continuación.

### Sobre el diseño del estudio

- ¿Por qué las fases del ciclo se definen mediante terciles del número de manchas
  suavizado y no a partir del propio índice Kp? ¿Qué problema evita esa decisión?
- ¿Por qué la regresión se ajusta sobre el panel diario y las proporciones sobre el
  panel trihorario?

### Sobre la inferencia frecuentista

- Derivar el intervalo de Wilson mediante la inversión de la prueba de puntuación.
- Explicar qué mide el tiempo de autocorrelación integrado, y por qué la regla de Geyer
  emplea sumas apareadas en lugar de truncar en el primer valor negativo de ρ.
- Explicar por qué el bootstrap por bloques produce un intervalo más ancho que el
  ordinario, y cómo se determina el largo de bloque.
- Explicar por qué un valor p del orden de 10⁻⁹⁷ no resulta creíble en este contexto, y
  qué queda de la conclusión tras corregirlo.

### Sobre el modelo de regresión

- ¿Qué corrige el estimador de Newey-West y qué no corrige?
- Con un factor de inflación de la varianza cercano a 7, ¿por qué no se interpretan los
  coeficientes individuales? ¿Qué se reporta en su lugar?
- ¿Por qué el coeficiente de determinación fuera de muestra resulta negativo bajo
  validación temporal y positivo bajo k-fold aleatorio?
- ¿Por qué los armónicos de periodo doce meses no capturan la estacionalidad
  geomagnética, y qué predice al respecto el efecto Russell-McPherron?

### Sobre el análisis bayesiano

- Derivar la distribución posterior Beta-Binomial a partir de la verosimilitud y de la
  distribución previa.
- Derivar la distribución previa de Jeffreys a partir de la información de Fisher del
  modelo binomial.
- Explicar qué representa el tamaño de muestra equivalente de la distribución previa, y
  por qué se fijó en 500 observaciones y no en las 37 992 disponibles del ciclo anterior.
- Explicar la diferencia conceptual entre un intervalo de confianza y uno creíble.

### Sobre el muestreador de Metropolis-Hastings

- Escribir la razón de aceptación y explicar por qué el término q se cancela cuando la
  distribución propuesta es simétrica.
- Explicar la condición de balance detallado y por qué implica que π es invariante.
- Explicar en qué casos resulta necesario el término jacobiano al muestrear en escala
  logarítmica y en cuáles no, con referencia a las dos funciones del proyecto donde la
  situación difiere.
- Explicar por qué la adaptación de la escala se congela al concluir el calentamiento.
- Interpretar los diagnósticos R̂ y ESS.
