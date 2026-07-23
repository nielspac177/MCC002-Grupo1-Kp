# Diccionario de variables

Documento generado por `scripts/construir_dataset.py`. No debe editarse a mano:
cualquier modificacion se pierde en la siguiente ejecucion del flujo.

## Unidades y convenciones

Todas las marcas temporales se expresan en tiempo universal (UT).

El indice Kp carece de unidades y se define sobre una escala cuasi logaritmica,
en pasos de un tercio entre 0 y 9. Su equivalente en escala lineal es `ap`, y la
media diaria de este ultimo es `Ap`, ambos expresados en nanoteslas. La media
aritmetica de Kp y la de ap no describen la misma magnitud, dado que la escala
logaritmica comprime los eventos de mayor amplitud.

La unidad de flujo solar (s.f.u.) equivale a 1e-22 W m^-2 Hz^-1. El umbral de
tormenta geomagnetica se fija en Kp >= 5, valor que corresponde a la categoria G1
o superior de la escala de NOAA.

## `dataset_principal.csv` (una fila por intervalo de 3 h UT)

| Variable | Tipo / rango | Descripcion |
|---|---|---|
| `instante` | datetime UTC | Inicio del intervalo de 3 h UT |
| `fecha` | date | Dia UT al que pertenece el intervalo |
| `anio` | int | Ano calendario |
| `mes` | int 1-12 | Mes calendario |
| `dia` | int 1-31 | Dia del mes |
| `hora` | int {0,3,...,21} | Hora UT de inicio del intervalo |
| `Kp` | float, multiplos de 1/3, rango 0-9 | Indice planetario Kp de 3 h (cuasi logaritmico) |
| `tormenta` | 0/1 | Indicador de Kp >= 5 (tormenta geomagnetica G1+ NOAA) |
| `SN` | int >= 0 | Numero diario total de manchas solares, version 2.0 |
| `F10_7obs` | float, s.f.u. | Flujo solar en 10.7 cm observado al mediodia |
| `F10_7adj` | float, s.f.u. | Flujo solar en 10.7 cm ajustado a 1 UA |
| `Ap` | int, nT | Amplitud planetaria diaria equivalente (escala lineal) |
| `D` | int {0,1,2} | 2 = Kp y SN definitivos; 1 = SN provisional; 0 = ambos provisionales |
| `fase` | {minimo, intermedio, maximo} | Fase del ciclo por terciles del SN suavizado a 13 meses |
| `SN_suave` | float | Numero de manchas suavizado a 13 meses (norma SIDC) |
| `fase_fisica` | {minimo, intermedio, maximo} | Fase por ventanas fijas del ciclo 24 (robustez) |

## `dataset_diario.csv` (una fila por dia UT)

| Variable | Tipo / rango | Descripcion |
|---|---|---|
| `anio` | int | Ano calendario |
| `mes` | int 1-12 | Mes calendario |
| `dia` | int 1-31 | Dia del mes |
| `dias` | int | Dias transcurridos desde 1932-01-01 (columna original de GFZ) |
| `dias_m` | float | Idem, referido al mediodia del dia UT |
| `BSR` | int | Numero de rotacion solar de Bartels (periodos de 27 dias) |
| `dB` | int 1-27 | Dia dentro de la rotacion de Bartels |
| `Kp_00` | - | - |
| `Kp_03` | - | - |
| `Kp_06` | - | - |
| `Kp_09` | - | - |
| `Kp_12` | - | - |
| `Kp_15` | - | - |
| `Kp_18` | - | - |
| `Kp_21` | - | - |
| `ap_00` | - | - |
| `ap_03` | - | - |
| `ap_06` | - | - |
| `ap_09` | - | - |
| `ap_12` | - | - |
| `ap_15` | - | - |
| `ap_18` | - | - |
| `ap_21` | - | - |
| `Ap` | int, nT | Amplitud planetaria diaria equivalente (escala lineal) |
| `SN` | int >= 0 | Numero diario total de manchas solares, version 2.0 |
| `F10_7obs` | float, s.f.u. | Flujo solar en 10.7 cm observado al mediodia |
| `F10_7adj` | float, s.f.u. | Flujo solar en 10.7 cm ajustado a 1 UA |
| `D` | int {0,1,2} | 2 = Kp y SN definitivos; 1 = SN provisional; 0 = ambos provisionales |
| `fecha` | date | Dia UT al que pertenece el intervalo |
| `Kp_max` | float | Maximo de los 8 valores de Kp del dia |
| `Kp_med` | float | Media de los 8 valores de Kp del dia |
| `n_tormenta` | int 0-8 | Intervalos del dia con Kp >= 5 |
| `mes_sin` | float [-1,1] | sen(2 pi mes / 12): armonico estacional anual |
| `mes_cos` | float [-1,1] | cos(2 pi mes / 12): armonico estacional anual |
| `semi_sin` | float [-1,1] | sen(4 pi mes / 12): armonico semianual (efecto Russell-McPherron) |
| `semi_cos` | float [-1,1] | cos(4 pi mes / 12): armonico semianual (efecto Russell-McPherron) |
| `F10_7obs_limpio` | float, s.f.u. | F10_7obs con las rafagas de radio puestas a NaN |
| `F10_7adj_limpio` | float, s.f.u. | F10_7adj con las rafagas de radio puestas a NaN |
| `rafaga_f107` | bool | Dia marcado como contaminado por rafaga de radio |
| `fase` | {minimo, intermedio, maximo} | Fase del ciclo por terciles del SN suavizado a 13 meses |
| `SN_suave` | float | Numero de manchas suavizado a 13 meses (norma SIDC) |
| `fase_fisica` | {minimo, intermedio, maximo} | Fase por ventanas fijas del ciclo 24 (robustez) |

## Fuentes y licencias

| Fuente | Contenido | Licencia | Cita |
|---|---|---|---|
| GFZ Potsdam, Observatorio de Niemegk | Kp, ap, Ap, SN, F10.7 diarios desde 1932 | CC BY 4.0 | Matzka et al. (2021), doi:10.1029/2020SW002641 |
| WDC-SILSO, Real Observatorio de Belgica | Numero diario de manchas solares v2.0 | CC BY-NC 4.0 | Clette y Lefevre (2016), doi:10.1007/s11207-016-1014-y |

La licencia CC BY-NC del numero de manchas solares restringe el uso comercial. El
presente trabajo es academico y carece de fines de lucro, y ambas fuentes se citan
en el informe y en el notebook.
