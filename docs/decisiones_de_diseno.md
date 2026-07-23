# Decisiones de diseño

Registro de las decisiones que podrían haberse tomado de otra manera, con el contexto que
las motivó y la consecuencia de haberlas tomado. Sirve para dos cosas: defenderlas en la
sustentación, y saber qué habría que rehacer si alguna resultara equivocada.

Formato: **contexto → decisión → alternativas descartadas → consecuencia**.

---

## D1. La fase del ciclo se define solo con información solar

**Contexto.** La pregunta central compara Kp entre máximos y mínimos solares. Hay que
decidir qué día pertenece a qué fase, y esa decisión puede fabricar el resultado.

**Decisión.** Terciles del número de manchas suavizado a 13 meses (norma SIDC), fijados
antes de mirar Kp. La clasificación no usa ninguna variable geomagnética.

**Alternativas descartadas.**
- *Clasificar por nivel de actividad geomagnética.* Circular: se estaría definiendo el
  predictor con el desenlace.
- *Usar solo las fechas oficiales de máximo y mínimo del ciclo 24.* Descarta la mayor
  parte de los datos. Se conserva como verificación de robustez
  (`ciclo.fase_por_ventanas_fisicas`) y da la misma conclusión.
- *Regresión sobre SN continuo en vez de contraste por fases.* Supondría monotonía, que
  los datos contradicen (ver D8).

**Consecuencia.** La comparación es defendible frente a la acusación de circularidad. El
precio es que los cortes de tercil son una elección: la magnitud del efecto depende de
dónde se pongan, aunque el signo y la significancia no.

---

## D2. Dos paneles con granularidades distintas

**Contexto.** Kp es trihorario (40 904 valores) y los índices solares son diarios (5 113).

**Decisión.** Las proporciones de tormenta se calculan sobre el panel trihorario; la
regresión se ajusta sobre el diario, con `Kp_max` del día como respuesta.

**Alternativa descartada.** Unir por fecha y ajustar sobre los 40 904 intervalos. Cada
valor solar se replicaría ocho veces: el tamaño de muestra aparente se multiplica por 8 y
los errores estándar caen por √8 ≈ 2.8 sin que exista información nueva.

**Consecuencia.** Los errores estándar de la regresión son honestos. El costo es que se
pierde resolución intradiaria en la respuesta, pero `Kp_max` es además la variable
operativamente relevante: el pico define la severidad del día.

---

## D3. Nada supone independencia sin corregirlo

**Contexto.** El tiempo de autocorrelación integrado es de 141 intervalos para Kp (unas
424 horas) y de 4.3 para el indicador de tormenta.

**Decisión.** Cada procedimiento clásico se reporta junto con su versión corregida:
Wilson con n efectivo, bootstrap por bloques, Welch con n efectivo, errores HAC en la
regresión y verosimilitud atenuada en el modelo bayesiano.

**Alternativas descartadas.**
- *Ignorarlo.* Es el "error a evitar" que la consigna del grupo menciona explícitamente.
- *Submuestrear a intervalos independientes.* Descartaría el 97 % de los datos y sesgaría
  la muestra hacia periodos de calma.
- *Modelar la dependencia explícitamente* (Beta-Binomial jerárquico, cadena de Markov de
  dos estados con priors). Es la solución formal y queda señalada en las limitaciones;
  excede el alcance de la consigna.

**Consecuencia.** Los intervalos son ~2× más anchos y los p-valores, varios órdenes de
magnitud mayores. Las conclusiones sobreviven, pero con la fuerza que los datos realmente
sostienen.

---

## D4. Verosimilitud censurada por intervalo para el ajuste de la cola

**Contexto.** Kp está redondeado a múltiplos de 1/3; los 706 valores de tormenta toman
solo 11 valores distintos. Ajustar densidades continuas a datos redondeados hace que
Kolmogorov-Smirnov rechace cualquier modelo.

**Decisión.** Maximizar la verosimilitud que corresponde al dato observado,
P(Y = y) = F(y+h) − F(y−h) con h = 1/6, y evaluar la bondad de ajuste con chi-cuadrado
sobre las celdas discretas.

**Alternativas descartadas.**
- *Sumar una constante arbitraria* (el proyecto de referencia sumaba 0.005) para evitar
  los ceros exactos. Sin justificación y sensible al valor elegido.
- *Añadir ruido uniforme (dithering).* Funciona, pero introduce aleatoriedad en el
  resultado y es menos directo de explicar.

**Consecuencia.** **Cambia la respuesta a la pregunta secundaria 1**: con el ajuste
continuo ingenuo gana la Lognormal; con la verosimilitud correcta gana la Gamma (peso de
Akaike 0.96). Y el problema del cero exacto se resuelve solo, porque la celda del cero es
[−h, h] y su probabilidad es simplemente F(h).

---

## D5. El MCMC muestrea la misma verosimilitud que el trabajo defiende

**Contexto.** El bloque de ajustes concluye que la verosimilitud continua es incorrecta
para un índice redondeado.

**Decisión.** El muestreador Metropolis-Hastings tiene como objetivo la posterior con
verosimilitud censurada por intervalo. La versión continua se conserva solo como
contraste explícito.

**Alternativa descartada.** Muestrear la verosimilitud continua, que es lo más simple.
Sería incoherente demostrar que un modelo está mal y después estimarlo.

**Consecuencia.** La forma estimada pasa de α ≈ 1.45 a α ≈ 0.72. Como α > 1 implica una
densidad con moda interior y α < 1 una monótona decreciente, la elección de verosimilitud
cambia la **descripción cualitativa** del fenómeno.

---

## D6. Sin jacobiano en `log_posterior_gamma`, con jacobiano en el caso conjugado

**Contexto.** El muestreador se mueve en (log α, log θ) para respetar la positividad de
los parámetros.

**Decisión.** No sumar el jacobiano en `log_posterior_gamma`, porque allí el prior ya está
declarado sobre log α y log θ. Sí sumarlo en `log_posterior_tasa_gamma_conjugada`, donde
el prior se escribe como densidad sobre λ.

**Por qué importa.** Sumarlo en el primer caso convertiría el prior efectivo sobre log α
de N(0, 2) en N(4, 2), es decir una mediana de α cercana a 55 en vez de 1. El efecto
numérico con n = 706 es despreciable, pero la especificación quedaría mal descrita.

**Regla general que se sigue.** El jacobiano corrige el cambio de variable **de la densidad
que uno escribió**: solo hace falta si el prior se declaró sobre el parámetro original.

---

## D7. Dos esquemas de validación cruzada, y se cree el segundo

**Contexto.** La consigna pide k-fold. En una serie temporal autocorrelacionada, el k-fold
aleatorio entrena con días posteriores y evalúa en días anteriores.

**Decisión.** Reportar ambos: k-fold aleatorio (lo pedido) y TimeSeriesSplit con
separación de 14 días entre entrenamiento y prueba. Se usa el segundo para juzgar la
capacidad predictiva, y se acompaña de tres baselines (media del entrenamiento,
persistencia y climatología mensual).

**Por qué la separación.** Sin ella, la última observación de entrenamiento y la primera
de prueba están correlacionadas, y parte del "acierto" es memoria, no predicción.

**Consecuencia.** El contraste es el resultado: R² = +0.02 con k-fold aleatorio y −0.11
con validación temporal. La brecha es el precio de ignorar el tiempo.

---

## D8. Se reporta que la relación no es monótona

**Contexto.** La fase intermedia registra un Kp medio (1.770) mayor que la de máximo
(1.702), y 2014 —el máximo del ciclo 24— tiene una de las tasas de tormenta más bajas.

**Decisión.** Presentarlo como hallazgo central y no como nota al pie, y limitar la
afirmación a lo que sostiene el contraste binario entre terciles.

**Alternativa descartada.** Reportar solo el contraste máximo/mínimo, que da un resultado
limpio y sugiere una relación dosis-respuesta que los datos no sostienen.

**Consecuencia.** La conclusión es más matizada y menos vendible, pero es la correcta y
tiene una consecuencia operativa concreta: planificar solo por el pico de manchas
subestima el riesgo de la fase descendente.

---

## D9. El modo de desarrollo no puede publicar resultados

**Contexto.** `ejecutar_analisis.py --rapido` usa un quinto de las repeticiones de
bootstrap y un cuarto de las iteraciones de MCMC.

**Decisión.** El script se niega por código a escribir en `resultados/` cuando se invoca
en modo rápido, y redirige a `resultados_borrador/`.

**Alternativa descartada.** Confiar en la disciplina de quien ejecuta. Es exactamente el
tipo de error que no produce ningún síntoma: el informe citaría cifras calculadas con
menos repeticiones de las declaradas y nadie lo notaría.

**Consecuencia.** Los PDF solo pueden contener cifras de una corrida completa.

---

## D10. Ninguna cifra de los PDF se escribe a mano

**Contexto.** La consigna penaliza con hasta 4 puntos sobre 20 las inconsistencias entre
notebook, informe y exposición.

**Decisión.** El análisis emite `resultados/macros.tex` con 117 cantidades; el informe y
las diapositivas las consumen mediante macros de LaTeX. Se valida que los nombres de macro
sean solo letras, porque un dígito rompe la compilación con un error oscuro.

**Consecuencia.** La inconsistencia es imposible por construcción. Ya evitó un error real:
el número de días estaba calculado como 14 × 365 = 5110, ignorando los tres años
bisiestos; el valor correcto es 5113.
