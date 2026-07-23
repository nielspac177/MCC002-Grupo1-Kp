"""Paquete de analisis del proyecto MCC002 -- Grupo 1 (clima espacial).

El codigo esta separado del notebook a proposito: el notebook cuenta la
historia (problema -> marco teorico -> solucion algoritmica -> evaluacion
critica) y este paquete guarda las funciones verificables, que ademas tienen
pruebas unitarias en `tests/`.

Modulos
-------
datos         lectura y armado del panel de datos
ciclo         fase del ciclo solar (maximo / intermedio / minimo)
descriptivos  resumenes por anio y por fase
frecuentista  intervalos de confianza, pruebas de hipotesis, ajustes MLE
regresion     OLS multiple, errores HAC, diagnosticos y validacion cruzada
bayes         modelo Beta-Binomial conjugado y sensibilidad al prior
mh            Metropolis-Hastings implementado desde cero y sus diagnosticos
markov        matriz de transicion empirica del indice Kp
viz           estilo grafico comun a todas las figuras
"""

__version__ = "1.0.0"
__all__ = [
    "datos",
    "ciclo",
    "descriptivos",
    "frecuentista",
    "regresion",
    "bayes",
    "mh",
    "markov",
    "viz",
]

# Semilla maestra del proyecto. Todo resultado aleatorio (bootstrap, MCMC,
# validacion cruzada) se deriva de ella para que el analisis sea reproducible.
SEMILLA = 20260101
