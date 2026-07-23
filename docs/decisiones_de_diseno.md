# Registro de decisiones de diseño

Este documento reúne las decisiones metodológicas del proyecto que admitían más de
una resolución razonable. De cada una se consigna el contexto que la motivó, la
opción adoptada, las alternativas que se descartaron y las consecuencias que
acarrea. El propósito es doble: disponer de una justificación explícita durante la
sustentación oral, y saber con precisión qué habría que rehacer si alguna de estas
decisiones resultara equivocada.

---

## D1. Definición de la fase del ciclo solar

**Contexto.** La pregunta central del trabajo compara el índice Kp entre máximos y
mínimos del ciclo solar, de modo que resulta necesario asignar cada día a una fase.
Esa asignación condiciona el resultado que después se mide.

**Decisión adoptada.** Se clasifican los meses por terciles del número de manchas
solares suavizado a trece meses, según la norma del SIDC. La regla quedó fijada
antes de examinar los valores de Kp y no emplea ninguna variable geomagnética.

**Alternativas descartadas.**

- *Clasificar según el nivel de actividad geomagnética observada.* El
  procedimiento sería circular, puesto que definiría el predictor a partir del
  desenlace que se pretende explicar.
- *Emplear únicamente las fechas oficiales de máximo y mínimo del ciclo 24.* Esta
  regla descarta la mayor parte de las observaciones. Se conserva como
  verificación de robustez (`ciclo.fase_por_ventanas_fisicas`) y conduce a la
  misma conclusión.
- *Sustituir el contraste entre fases por una regresión sobre el número de manchas
  tratado como variable continua.* Tal especificación supondría una relación
  monótona que los datos contradicen, según se discute en la decisión D8.

**Consecuencias.** La comparación queda a salvo de la objeción de circularidad. El
precio es que los cortes de tercil constituyen una elección: la magnitud del efecto
depende de dónde se sitúen, aunque su signo y su significancia no.

---

## D2. Tratamiento diferenciado de las dos granularidades temporales

**Contexto.** El índice Kp se publica con resolución trihoraria (40 904
observaciones en la ventana de estudio), mientras que los índices solares son
diarios (5 113 observaciones).

**Decisión adoptada.** Las proporciones de tormenta se calculan sobre el panel
trihorario, que es la resolución nativa del evento. La regresión se ajusta sobre el
panel diario, tomando como respuesta el valor máximo de Kp del día.

**Alternativa descartada.** Unir ambas fuentes por fecha y ajustar la regresión
sobre los 40 904 intervalos. Ese procedimiento replicaría ocho veces cada
observación solar, con lo que el tamaño de muestra aparente se multiplicaría por
ocho y los errores estándar disminuirían por un factor cercano a √8 ≈ 2.8 sin que
mediara información adicional alguna.

**Consecuencias.** Los errores estándar de la regresión reflejan la información
efectivamente disponible. Se pierde resolución intradiaria en la variable
respuesta, si bien el máximo diario resulta además la magnitud operativamente
pertinente, dado que el pico determina la severidad de la jornada.

---

## D3. Corrección sistemática por dependencia temporal

**Contexto.** El tiempo de autocorrelación integrado alcanza 141 intervalos en el
caso de Kp, equivalentes a unas 424 horas de memoria, y 4.3 intervalos en el del
indicador binario de tormenta.

**Decisión adoptada.** Cada procedimiento clásico se reporta acompañado de su
versión corregida: intervalo de Wilson con tamaño de muestra efectivo, bootstrap
por bloques, prueba de Welch con tamaño efectivo, errores estándar HAC en la
regresión y verosimilitud atenuada en el modelo bayesiano.

**Alternativas descartadas.**

- *Omitir la corrección.* La consigna del grupo señala expresamente la
  autocorrelación entre los errores que deben evitarse.
- *Submuestrear hasta obtener intervalos independientes.* El procedimiento
  descartaría alrededor del 97 % de las observaciones y sesgaría la muestra hacia
  los periodos de calma, que son los más numerosos.
- *Modelar la dependencia de forma explícita* mediante un Beta-Binomial jerárquico
  o una cadena de Markov de dos estados con distribuciones previas sobre las
  probabilidades de transición. Constituye la solución formalmente correcta y así
  se consigna en las limitaciones del informe, pero excede el alcance de la
  consigna.

**Consecuencias.** Los intervalos resultan aproximadamente el doble de anchos y los
valores p se elevan en varios órdenes de magnitud. Las conclusiones se mantienen,
si bien con la fuerza que los datos efectivamente sostienen.

---

## D4. Verosimilitud censurada por intervalo en el ajuste de la cola

**Contexto.** Los valores de Kp se publican redondeados a múltiplos de un tercio,
de manera que las 706 observaciones en régimen de tormenta toman únicamente once
valores distintos. Ajustar densidades continuas a datos redondeados conduce a que
la prueba de Kolmogorov-Smirnov rechace cualquier modelo, con independencia de su
adecuación.

**Decisión adoptada.** Se maximiza la verosimilitud que corresponde al dato
efectivamente observado, P(Y = y) = F(y + h) − F(y − h) con h = 1/6, y la bondad de
ajuste se evalúa mediante una prueba chi-cuadrado sobre las celdas discretas.

**Alternativas descartadas.**

- *Sumar una constante arbitraria para evitar los ceros exactos*, procedimiento que
  emplea el proyecto de referencia con un desplazamiento de 0.005. Carece de
  justificación y el resultado depende del valor escogido.
- *Añadir ruido uniforme mediante dithering.* El método funciona, pero introduce
  aleatoriedad en el resultado y su explicación resulta menos directa.

**Consecuencias.** El cambio de verosimilitud modifica la respuesta a la primera
pregunta secundaria: bajo el ajuste continuo la distribución seleccionada es la
Lognormal, mientras que bajo la verosimilitud correcta lo es la Gamma, con un peso
de Akaike de 0.96. El problema de los ceros exactos se resuelve por añadidura,
puesto que la celda correspondiente al cero es [−h, h] y su probabilidad equivale
sencillamente a F(h).

---

## D5. Coherencia entre la verosimilitud estimada y la muestreada

**Contexto.** El bloque dedicado a los ajustes paramétricos concluye que la
verosimilitud continua resulta inadecuada para un índice redondeado.

**Decisión adoptada.** El muestreador de Metropolis-Hastings tiene por objetivo la
distribución posterior construida sobre la verosimilitud censurada por intervalo.
La versión continua se conserva únicamente como término de contraste.

**Alternativa descartada.** Muestrear la verosimilitud continua, que constituye la
opción más simple desde el punto de vista de la implementación. Resultaría
incoherente demostrar la inadecuación de una especificación y proceder acto seguido
a estimarla.

**Consecuencias.** El parámetro de forma estimado pasa de α ≈ 1.45 a α ≈ 0.72. Dado
que α > 1 implica una densidad con moda interior y α < 1 una densidad monótona
decreciente, la elección de verosimilitud altera la descripción cualitativa del
fenómeno y no solamente la precisión de las estimaciones.

---

## D6. Tratamiento del jacobiano en el cambio a escala logarítmica

**Contexto.** El muestreador opera sobre (log α, log θ) con el fin de respetar la
positividad de ambos parámetros.

**Decisión adoptada.** No se incorpora el término jacobiano en
`log_posterior_gamma`, dado que en esa función las distribuciones previas están ya
declaradas sobre log α y log θ. Sí se incorpora en
`log_posterior_tasa_gamma_conjugada`, donde la distribución previa se escribe como
densidad sobre λ.

**Justificación.** Incorporarlo en el primer caso transformaría la distribución
previa efectiva sobre log α de N(0, 2) en N(4, 2), lo que equivale a situar la
mediana de α en torno a 55 en lugar de 1. Con n = 706 el efecto numérico resulta
despreciable, pero la especificación quedaría descrita de manera incorrecta.

**Regla general.** El jacobiano corrige el cambio de variable de la densidad que se
ha escrito, de modo que resulta necesario únicamente cuando la distribución previa
se declaró sobre el parámetro original.

---

## D7. Empleo de dos esquemas de validación cruzada

**Contexto.** La consigna solicita validación cruzada por k-fold. En una serie
temporal autocorrelacionada, el k-fold aleatorio entrena el modelo con días
posteriores y lo evalúa sobre días anteriores.

**Decisión adoptada.** Se reportan ambos esquemas: el k-fold aleatorio, que es el
solicitado, y una partición temporal con separación de catorce días entre los
tramos de entrenamiento y prueba. La capacidad predictiva se juzga sobre el segundo,
acompañado de tres referencias de comparación: la media del tramo de entrenamiento,
la persistencia y la climatología mensual.

**Justificación de la separación temporal.** Sin ella, la última observación de
entrenamiento y la primera de prueba se encuentran correlacionadas, de modo que
parte del acierto aparente proviene de la memoria de la serie y no de una capacidad
predictiva genuina.

**Consecuencias.** El contraste entre ambos esquemas constituye en sí mismo un
resultado: el coeficiente de determinación fuera de muestra alcanza +0.04 bajo
k-fold aleatorio y −0.09 bajo validación temporal. La discrepancia cuantifica el
sesgo optimista que introduce ignorar el ordenamiento temporal.

---

## D8. Comunicación del carácter no monótono de la relación

**Contexto.** La fase intermedia del ciclo registra un valor medio de Kp de 1.770,
superior al 1.702 correspondiente a la fase de máximo. El año 2014, que constituye
el máximo del ciclo 24, presenta una de las tasas de tormenta más bajas del periodo.

**Decisión adoptada.** El hallazgo se presenta como resultado central y no como
observación marginal, y las afirmaciones se limitan a lo que sostiene el contraste
binario entre terciles extremos.

**Alternativa descartada.** Reportar únicamente el contraste entre máximo y mínimo.
El resultado sería más nítido, pero sugeriría una relación de dosis y respuesta que
los datos no respaldan.

**Consecuencias.** La conclusión resulta más matizada y menos vistosa, si bien es la
que corresponde a la evidencia disponible, y posee una implicación operativa
concreta: planificar exclusivamente en función del máximo de manchas solares
subestima el riesgo asociado a la fase descendente del ciclo.

---

## D9. Restricción del modo de desarrollo

**Contexto.** La invocación `ejecutar_analisis.py --rapido` reduce el número de
repeticiones del bootstrap a la quinta parte y las iteraciones del muestreador MCMC
a la cuarta.

**Decisión adoptada.** El script rechaza por construcción la escritura en el
directorio `resultados/` cuando se invoca en modo rápido, y redirige la salida a
`resultados_borrador/`.

**Alternativa descartada.** Confiar en la disciplina de quien ejecuta el análisis.
Se trata precisamente de la clase de error que no produce síntoma alguno: el informe
citaría cifras calculadas con menos repeticiones de las declaradas sin que ningún
mecanismo lo advirtiera.

**Consecuencias.** Los documentos finales solo pueden contener cifras procedentes de
una ejecución completa.

---

## D10. Generación automática de todas las cantidades numéricas

**Contexto.** La consigna contempla una penalización de hasta cuatro puntos sobre
veinte por inconsistencias entre el notebook, el informe y la exposición oral.

**Decisión adoptada.** El análisis genera el archivo `resultados/macros.tex` con 125
cantidades, que el informe y las diapositivas consumen mediante macros de LaTeX. Se
valida además que los nombres de macro contengan únicamente letras, dado que la
presencia de un dígito interrumpe la compilación con un mensaje de error poco
informativo.

**Consecuencias.** La inconsistencia entre documentos resulta imposible por
construcción. El mecanismo ya evitó un error real: el número de días de la ventana
figuraba calculado como 14 × 365 = 5110, cifra que ignora los tres años bisiestos
del periodo; el valor correcto es 5113.
