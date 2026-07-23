# Declaración de uso de herramientas de inteligencia artificial

**Grupo:** 1 — Clima espacial y geomagnetismo
**Curso:** MCC002 — Probabilidad y Estadística Computacional
**Periodo:** 2026-1

| Herramienta | Propósito | Sección | Nivel de uso |
|---|---|---|---|
| Claude (Anthropic) | Depuración de código Python, sugerencias de redacción en español y revisión adversarial del análisis estadístico | Todas | Asistencia bajo control del grupo |

## Alcance del uso

La herramienta intervino en tres tareas. Contribuyó a la depuración del código del
paquete `src/kp_mcc002`, a la revisión de la redacción del informe y del notebook, y,
de manera central, a someter el análisis a una revisión adversarial: se le solicitó de
forma explícita que localizara errores estadísticos en el trabajo, no que valorara su
calidad.

Esa revisión identificó defectos que fueron corregidos y que quedaron cubiertos por
pruebas de regresión en `tests/test_correcciones_revision.py`. Los defectos fueron los
siguientes: el truncamiento silencioso del tiempo de autocorrelación integrado, que
subestimaba el parámetro τ y en consecuencia exageraba la significancia corregida; un
término jacobiano contabilizado dos veces en la log-posterior de la distribución Gamma;
un largo de bloque insuficiente en el bootstrap; el tratamiento de las fases del ciclo
solar como series temporalmente contiguas cuando no lo son; una cifra del informe
calculada como 14 × 365, que ignoraba los años bisiestos del periodo; y una
especificación de la estacionalidad restringida a armónicos anuales, cuando el efecto
Russell-McPherron es de periodo semianual.

## Responsabilidad del grupo

El diseño estadístico del trabajo corresponde íntegramente al grupo. Ello comprende la
formulación de las preguntas, la elección de los métodos, la definición de las fases del
ciclo solar y el juicio sobre qué supuestos resultan defendibles. La interpretación de
los resultados y la totalidad de las conclusiones son asimismo responsabilidad del
grupo. Ninguna sección se incorporó al trabajo sin haber sido leída, comprendida y
verificada.

## Verificación

Toda afirmación cuantitativa del informe procede de código ejecutable y verificable. Las
91 pruebas unitarias del proyecto comparan las implementaciones propias contra
implementaciones de referencia de `statsmodels` y `scipy`, o bien contra resultados
analíticos conocidos. El muestreador de Metropolis-Hastings se valida frente a una
distribución posterior conjugada de forma cerrada, con un error relativo del orden de
10⁻⁵.

## Declaración

Declaramos que comprendemos plenamente el contenido del informe y del notebook, incluido
el análisis bayesiano y el código del muestreador de Metropolis-Hastings, y que estamos
en condiciones de explicar cualquier parte del trabajo durante la sustentación oral.

Firmas: ______________________  ______________________  ______________________

Fecha: ____ / ____ / 2026
