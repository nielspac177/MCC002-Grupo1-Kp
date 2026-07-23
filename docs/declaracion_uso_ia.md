# Declaración de uso de IA

**Grupo:** 1 — Clima espacial y geomagnetismo
**Curso:** MCC002 — Probabilidad y Estadística Computacional
**Periodo:** 2026-1

| Herramienta | Propósito | Sección | Nivel de uso |
|---|---|---|---|
| Claude (Anthropic) | Depuración de código Python, sugerencias de redacción en español, revisión adversarial del análisis estadístico | Todas | Asistencia bajo control del grupo |

## Detalle del uso

**Lo que la herramienta hizo.** Ayudó a depurar el código del paquete `src/kp_mcc002`,
a redactar y pulir la prosa del informe y del notebook, y —de forma central— a someter
el análisis a una **revisión adversarial**: se le pidió explícitamente que buscara
errores estadísticos en el trabajo, no que lo elogiara. Esa revisión encontró defectos
reales que fueron corregidos y quedaron cubiertos por pruebas de regresión en
`tests/test_correcciones_revision.py`:

- el truncamiento silencioso del tiempo de autocorrelación integrado, que subestimaba
  tau y por lo tanto exageraba la significancia corregida;
- un término jacobiano contado dos veces en la log-posterior de la Gamma;
- un largo de bloque insuficiente en el bootstrap;
- el tratamiento de las fases del ciclo como series contiguas cuando no lo son;
- una cifra del informe calculada como 14 × 365, ignorando los años bisiestos.

**Lo que hizo el grupo.** El diseño estadístico —qué preguntas hacer, qué métodos
aplicar, cómo definir las fases del ciclo, qué supuestos son defendibles y cuáles no—,
la interpretación de los resultados y todas las conclusiones son responsabilidad del
grupo. Ninguna sección se incorporó sin ser leída, entendida y verificada.

**Verificación.** Cada afirmación cuantitativa del informe proviene de código ejecutable
y verificable: 91 pruebas unitarias comparan las implementaciones propias contra
implementaciones de referencia (`statsmodels`, `scipy`) o contra resultados analíticos
conocidos. El muestreador Metropolis-Hastings se valida contra una posterior conjugada
con fórmula cerrada, con error relativo del orden de 1e-5.

## Declaración

Declaramos que entendemos plenamente todo el contenido del informe y del notebook,
incluido el análisis bayesiano y el código del sampler Metropolis-Hastings, y que somos
capaces de explicar cualquier parte del trabajo durante la sustentación oral.

Firmas: ______________________  ______________________  ______________________

Fecha: ____ / ____ / 2026
