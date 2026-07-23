"""Regresion lineal multiple, diagnostico y validacion cruzada.

Modelo
------
    Kp_max(t) = b0 + b1 SN(t-k) + b2 F10.7(t-k) + b3 sen(2 pi mes/12)
                   + b4 cos(2 pi mes/12) + e(t)

Tres decisiones merecen defensa explicita:

1. **Respuesta diaria, no trihoraria.** Los regresores solares son diarios. Si
   se ajustara sobre los 40 904 intervalos trihorarios, cada valor solar se
   repetiria ocho veces y los errores estandar caerian por un factor cercano a
   sqrt(8) sin que exista informacion nueva. Usamos Kp_max diario, que ademas
   es la variable operativamente relevante (el pico define la severidad del dia).

2. **Estacionalidad en senos y cosenos.** Meter "mes" como numero trata
   diciembre y enero como opuestos cuando estan pegados. La pareja
   (sen, cos) de periodo 12 respeta la circularidad del calendario con solo dos
   grados de libertad, en vez de las once variables ficticias de un factor.

3. **Errores estandar HAC.** Los residuos de una serie geomagnetica estan
   autocorrelacionados: una tormenta abarca varios dias. El estimador OLS sigue
   siendo insesgado, pero su varianza clasica esta mal. Newey-West corrige la
   matriz de covarianza sin cambiar los coeficientes. Es el "error a evitar"
   que menciona la consigna del grupo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import KFold, TimeSeriesSplit
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor


def rezago_newey_west(n: int) -> int:
    """Regla de dedo de Newey-West para el numero de rezagos: 4 (n/100)^(2/9)."""
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


@dataclass
class ResultadoOLS:
    modelo: object
    tabla: pd.DataFrame
    vif: pd.DataFrame
    n: int
    rezagos_hac: int
    r2: float
    r2_ajustado: float

    def __str__(self) -> str:
        return (f"OLS n={self.n}, R2={self.r2:.4f} (ajustado {self.r2_ajustado:.4f}), "
                f"HAC con {self.rezagos_hac} rezagos")


def ajustar_ols(df: pd.DataFrame, y: str, x: list[str]) -> ResultadoOLS:
    """Ajusta el OLS y devuelve coeficientes con errores clasicos y HAC lado a lado.

    La comparacion de columnas SE_OLS y SE_HAC es el argumento visual de por que
    la autocorrelacion importa: si la razon SE_HAC/SE_OLS es 1.5, los p-valores
    clasicos estaban calculados con un error estandar 33 % mas chico del real.
    """
    datos = df[[y] + x].dropna()
    X = sm.add_constant(datos[x])
    Y = datos[y]
    modelo = sm.OLS(Y, X).fit()

    rez = rezago_newey_west(len(datos))
    modelo_hac = sm.OLS(Y, X).fit(cov_type="HAC", cov_kwds={"maxlags": rez, "use_correction": True})

    tabla = pd.DataFrame({
        "variable": modelo.params.index,
        "coef": modelo.params.values,
        "SE_OLS": modelo.bse.values,
        "SE_HAC": modelo_hac.bse.values,
        "razon_SE": modelo_hac.bse.values / modelo.bse.values,
        "t_HAC": modelo_hac.tvalues.values,
        "p_HAC": modelo_hac.pvalues.values,
        "ic_inf_HAC": modelo_hac.conf_int()[0].values,
        "ic_sup_HAC": modelo_hac.conf_int()[1].values,
    })

    # El VIF de la constante no se interpreta (mide la colinealidad del
    # intercepto con las medias de los regresores, no un problema del modelo),
    # asi que se calcula sobre todas las columnas pero se reporta sin ella.
    vif = pd.DataFrame({
        "variable": X.columns,
        "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
    })
    vif = vif[vif["variable"] != "const"].reset_index(drop=True)

    return ResultadoOLS(modelo, tabla, vif, len(datos), rez,
                        float(modelo.rsquared), float(modelo.rsquared_adj))


def prueba_conjunta(resultado_ols, variables: list[str]) -> dict:
    """Prueba de Wald conjunta HAC sobre un grupo de coeficientes.

    Por que hace falta
    ------------------
    SN y F10.7 tienen VIF cercano a 7: miden lo mismo (actividad solar) con
    instrumentos distintos. Cuando dos regresores estan casi colineales, el
    modelo no puede repartir el credito entre ellos y los coeficientes
    individuales se vuelven inestables: en nuestro ajuste el de SN sale con
    p = 0.996 y el de F10.7 con p = 0.004, y seria **falso** concluir de ahi
    que "el flujo de radio predice y las manchas no".

    La pregunta bien planteada no es sobre cada coeficiente por separado sino
    sobre el bloque: *conjuntamente*, aportan algo los indices solares? Eso lo
    responde una prueba de Wald sobre la hipotesis nula de que todos los
    coeficientes del grupo son cero, usando la matriz de covarianza HAC.

    Lo mismo aplica a la pareja (sen, cos) de la estacionalidad: cada uno por
    separado no significa nada, porque la fase del ciclo anual se reparte entre
    ambos. La hipotesis con sentido es "no hay estacionalidad", o sea los dos
    coeficientes nulos a la vez.
    """
    modelo = resultado_ols.modelo
    rez = resultado_ols.rezagos_hac
    modelo_hac = sm.OLS(modelo.model.endog, modelo.model.exog).fit(
        cov_type="HAC", cov_kwds={"maxlags": rez, "use_correction": True})
    nombres = list(modelo.params.index)
    restricciones = []
    for v in variables:
        fila = [0.0] * len(nombres)
        fila[nombres.index(v)] = 1.0
        restricciones.append(fila)
    prueba = modelo_hac.f_test(np.array(restricciones))
    return {"variables": variables,
            "estadistico_F": float(np.squeeze(prueba.fvalue)),
            "p_valor": float(np.squeeze(prueba.pvalue)),
            "gl_numerador": int(np.squeeze(prueba.df_num)),
            "gl_denominador": int(np.squeeze(prueba.df_denom)),
            "hipotesis_nula": " = ".join(variables) + " = 0 (conjuntamente)"}


def pruebas_supuestos(modelo, semilla: int = 0) -> pd.DataFrame:
    """Breusch-Pagan (homocedasticidad), Shapiro-Wilk y Jarque-Bera (normalidad).

    Shapiro-Wilk pierde validez sobre mas de 5 000 observaciones, asi que se
    aplica a una submuestra aleatoria y se acompana de Jarque-Bera, que si
    admite muestras grandes. Con miles de datos cualquier prueba de normalidad
    rechaza ante desviaciones minusculas: el grafico QQ pesa mas que el p-valor.
    """
    resid = np.asarray(modelo.resid)
    exog = np.asarray(modelo.model.exog)
    lm, lm_p, f, f_p = het_breuschpagan(resid, exog)

    rng = np.random.default_rng(semilla)
    sub = resid if len(resid) <= 5000 else rng.choice(resid, 5000, replace=False)
    w, w_p = stats.shapiro(sub)
    jb, jb_p = stats.jarque_bera(resid)[:2]
    dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2))

    return pd.DataFrame([
        {"prueba": "Breusch-Pagan (LM)", "estadistico": float(lm), "p_valor": float(lm_p),
         "hipotesis_nula": "residuos homocedasticos"},
        {"prueba": f"Shapiro-Wilk (n={len(sub)})", "estadistico": float(w), "p_valor": float(w_p),
         "hipotesis_nula": "residuos normales"},
        {"prueba": "Jarque-Bera", "estadistico": float(jb), "p_valor": float(jb_p),
         "hipotesis_nula": "residuos normales"},
        {"prueba": "Durbin-Watson", "estadistico": dw, "p_valor": float("nan"),
         "hipotesis_nula": "residuos sin autocorrelacion de orden 1 (DW ~ 2)"},
    ])


def validacion_cruzada(df: pd.DataFrame, y: str, x: list[str], k: int = 5,
                       semilla: int = 0, gap: int = 14,
                       columna_persistencia: str | None = None) -> pd.DataFrame:
    """Validacion cruzada con dos particiones distintas, y no es un capricho.

    * **K-fold aleatorio** (lo que pide la consigna) mezcla el orden temporal:
      el modelo se entrena con dias posteriores y se evalua en dias anteriores.
      En una serie autocorrelacionada eso filtra informacion del futuro y da un
      RMSE optimista.
    * **TimeSeriesSplit con separacion** entrena siempre con el pasado y evalua
      en el futuro. El parametro `gap` descarta los `gap` dias inmediatamente
      anteriores a cada bloque de prueba: sin esa separacion, la
      autocorrelacion de la serie hace que la ultima observacion de
      entrenamiento y la primera de prueba esten correlacionadas, y parte del
      "acierto" es memoria, no prediccion. Con un tiempo de memoria de dias,
      catorce dias de separacion son holgados.

    Baselines
    ---------
    Un R^2 fuera de muestra negativo es dificil de interpretar por si solo,
    porque se calcula contra la media del propio bloque de prueba, que en
    operacion nadie conoce. Por eso cada pliegue reporta ademas el RMSE de tres
    referencias honestas:

    * `media_entrenamiento`: predecir siempre la media del tramo de entrenamiento;
    * `persistencia`: predecir el valor del dia anterior (si se indica la columna);
    * `climatologia_mensual`: predecir la media historica del mes calendario.

    Un modelo util tiene que ganarle al menos a la primera y, si aspira a servir
    para algo, a la segunda.
    """
    columnas = [y] + x + ([columna_persistencia] if columna_persistencia else [])
    if "mes" in df.columns:
        columnas.append("mes")
    datos = df[list(dict.fromkeys(columnas))].dropna().reset_index(drop=True)
    X = sm.add_constant(datos[x]).to_numpy()
    Y = datos[y].to_numpy()
    persistencia = (datos[columna_persistencia].to_numpy()
                    if columna_persistencia else None)
    meses = datos["mes"].to_numpy() if "mes" in datos.columns else None

    particiones = [
        ("K-fold aleatorio", KFold(n_splits=k, shuffle=True, random_state=semilla)),
        (f"TimeSeriesSplit (gap={gap})", TimeSeriesSplit(n_splits=k, gap=gap)),
    ]

    def _rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    filas = []
    for nombre, particion in particiones:
        for i, (idx_tr, idx_te) in enumerate(particion.split(X), start=1):
            mod = sm.OLS(Y[idx_tr], X[idx_tr]).fit()
            pred = mod.predict(X[idx_te])
            resid = Y[idx_te] - pred
            sst = np.sum((Y[idx_te] - Y[idx_te].mean()) ** 2)

            fila = {
                "esquema": nombre, "pliegue": i,
                "n_entrena": len(idx_tr), "n_prueba": len(idx_te),
                "RMSE": _rmse(Y[idx_te], pred),
                "MAE": float(np.mean(np.abs(resid))),
                "R2_fuera_de_muestra": float(1 - np.sum(resid ** 2) / sst),
                "RMSE_media_entrenamiento": _rmse(Y[idx_te], Y[idx_tr].mean()),
            }
            if persistencia is not None:
                fila["RMSE_persistencia"] = _rmse(Y[idx_te], persistencia[idx_te])
            if meses is not None:
                climatologia = pd.Series(Y[idx_tr]).groupby(meses[idx_tr]).mean()
                pred_clim = pd.Series(meses[idx_te]).map(climatologia).fillna(
                    Y[idx_tr].mean()).to_numpy()
                fila["RMSE_climatologia"] = _rmse(Y[idx_te], pred_clim)
            filas.append(fila)
    return pd.DataFrame(filas)


def resumen_validacion(cv: pd.DataFrame) -> pd.DataFrame:
    """Media y desviacion de cada metrica por esquema de particion.

    Las columnas se aplanan a nombres simples (`RMSE_media`, `RMSE_desv`, ...)
    porque un indice jerarquico no se puede serializar a JSON ni volcar a LaTeX
    sin fricciones, y estas tablas viajan a las dos salidas.
    """
    metricas = [c for c in ["RMSE", "MAE", "R2_fuera_de_muestra",
                            "RMSE_media_entrenamiento", "RMSE_persistencia",
                            "RMSE_climatologia"] if c in cv.columns]
    res = cv.groupby("esquema")[metricas].agg(["mean", "std"]).round(4)
    res.columns = [f"{metrica}_{'media' if est == 'mean' else 'desv'}"
                   for metrica, est in res.columns]
    return res.reset_index()


def curva_correlacion_rezagos(diario: pd.DataFrame, respuesta: str, variables: tuple[str, ...],
                              rezagos: range) -> pd.DataFrame:
    """Correlacion de la respuesta con cada variable solar a distintos rezagos.

    Advertencia metodologica que se repite en el informe: elegir el rezago que
    maximiza la correlacion y despues reportar el p-valor de ese rezago como si
    hubiera sido elegido de antemano es seleccion post hoc, e infla la
    significancia. Por eso el modelo principal usa un rezago fijado por fisica
    y el rezago optimo se reporta solo como analisis de robustez.
    """
    filas = []
    for k in rezagos:
        fila = {"rezago_dias": k}
        for var in variables:
            fila[f"corr_{var}"] = float(diario[respuesta].corr(diario[var].shift(k)))
        filas.append(fila)
    return pd.DataFrame(filas)
