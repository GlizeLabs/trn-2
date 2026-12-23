# Benchmark TRN vs Transformer entrenado

Generado por `cargo run --release --bin bench`. Tiempo total 0s con 16 hilos. 6234 configuraciones entrenadas.

Protocolo: train/val/test disjuntos; cada modelo elige config por exactitud en **val**; se reporta **test** (1000 entradas no vistas, salvo XOR) como media ± desviación sobre 3 semilla(s). Exactitud por token (y de secuencia completa para tareas seq→seq).

Modelos: `TRN-literal` = especificación tal cual · `TRN-v3` = códigos de bloque corregidos + memoria k-NN · `TRN-v4` = memoria de contadores entrenada por refuerzo con margen (**matemáticamente un perceptrón**: se parece a una red neuronal) · `TRN-v5` = **sin neuronas**: una sola pasada de almacenamiento (surcos) + lectura por fatiga informacional o por backoff del surco más puro (elegida por val); sin pesos ajustados por error ni gradientes · `TRN-v5+H` = lo mejor (por val) entre TRN-v5 y las **hipótesis estructurales** `TRN-H`: *cristalización algebraica* (grupo cíclico resuelto por propagación de restricciones), *puntero* (salida j = copia de la entrada k) y *orden cristalizado* (orden total deducido de las salidas). Las hipótesis se verifican contra train y se rechazan si no encajan; son sesgos inductivos fuertes, no memoria.

`TRN-unbind*` = mecanismo de unbinding del paper con binding corregido, **programado a mano** para la tarea (no aprende); se incluye como referencia, no como competidor.

## xor(4 patrones)

_train=test: con 4 entradas posibles no existe generalización; mide capacidad de memorizar_

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 4 | 100.0 ± 0.0 | 50.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v3 = TRN-v4 = TRN-v5 |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 4 | Transformer | d=64 lr=0.001 wd=0.01 | 1.543 | 1430.9 | 67074 parámetros f64 |
| 4 | TRN-literal | D=10000 W=200 | 0.002 | 105.9 | 800 índices guardados |
| 4 | TRN-v3 | pos k=1 | 0.000 | 51.4 | 1024 segmentos guardados |
| 4 | TRN-v4 | pos+rpos+3gram m=1 | 0.001 | 16.8 | 494 contadores i32 ≠ 0 |
| 4 | TRN-v5 | surcos pos+rpos+3gram L=64 (fatiga a=1 γ=1) | 0.000 | 43.6 | 1181 contadores u32 ≠ 0 |
| 4 | TRN-v5+H | surcos pos+rpos+3gram L=64 (fatiga a=1 γ=1) | 0.000 | 43.6 | 1181 (ver config) |

## copy(L=8,V=10)

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 100.0 ± 0.0 | 10.2 ± 0.3 | 42.9 ± 0.2 | 69.7 ± 0.6 | 89.7 ± 0.1 | 100.0 ± 0.0 | Transformer |
| 128 | 100.0 ± 0.0 | 10.0 ± 0.3 | 57.7 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 512 | 100.0 ± 0.0 | 9.9 ± 0.3 | 69.3 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 2048 | 100.0 ± 0.0 | 10.2 ± 0.5 | 79.4 ± 0.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |

**Exactitud en test (secuencia completa)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 3.8 ± 0.3 | 40.9 ± 1.4 | 100.0 ± 0.0 | Transformer |
| 128 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.1 | 99.6 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 512 | 100.0 ± 0.0 | 0.0 ± 0.0 | 2.2 ± 0.4 | 100.0 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 2048 | 100.0 ± 0.0 | 0.0 ± 0.0 | 9.9 ± 1.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 32 | Transformer | d=64 lr=0.001 wd=0.01 | 14.659 | 2323.8 | 68362 parámetros f64 |
| 32 | TRN-literal | D=10000 W=200 | 0.036 | 243.0 | 6400 índices guardados |
| 32 | TRN-v3 | pos k=5 | 0.007 | 184.7 | 8192 segmentos guardados |
| 32 | TRN-v4 | pos m=16 | 7.170 | 864.5 | 213568 contadores i32 ≠ 0 |
| 32 | TRN-v5 | surcos pos L=64 (backoff z=1) | 0.003 | 139.3 | 87867 contadores u32 ≠ 0 |
| 32 | TRN-v5+H | hipótesis puntero (hipótesis consistente con train) | 0.000 | 0.1 | 0 (ver config) |
| 128 | Transformer | d=64 lr=0.001 wd=0.01 | 14.856 | 2266.9 | 68362 parámetros f64 |
| 128 | TRN-literal | D=10000 W=200 | 0.064 | 215.5 | 25600 índices guardados |
| 128 | TRN-v3 | pos+rpos k=5 | 0.022 | 194.0 | 32768 segmentos guardados |
| 128 | TRN-v4 | pos m=4 | 1.480 | 683.3 | 202422 contadores i32 ≠ 0 |
| 128 | TRN-v5 | surcos pos L=64 (fatiga a=0.1 γ=2) | 0.004 | 1221.7 | 179779 contadores u32 ≠ 0 |
| 128 | TRN-v5+H | surcos pos L=64 (fatiga a=0.1 γ=2) | 0.004 | 1221.7 | 179779 (ver config) |
| 512 | Transformer | d=64 lr=0.001 wd=0.01 | 15.907 | 2196.1 | 68362 parámetros f64 |
| 512 | TRN-literal | D=10000 W=200 | 0.398 | 503.4 | 102400 índices guardados |
| 512 | TRN-v3 | pos k=5 | 0.085 | 200.4 | 131072 segmentos guardados |
| 512 | TRN-v4 | pos m=1 | 0.361 | 399.7 | 163610 contadores i32 ≠ 0 |
| 512 | TRN-v5 | surcos pos L=64 (fatiga a=1 γ=1) | 0.014 | 1040.6 | 217931 contadores u32 ≠ 0 |
| 512 | TRN-v5+H | surcos pos L=64 (fatiga a=1 γ=1) | 0.014 | 1040.6 | 217931 (ver config) |
| 2048 | Transformer | d=64 lr=0.001 wd=0.01 | 16.279 | 2001.5 | 68362 parámetros f64 |
| 2048 | TRN-literal | D=10000 W=200 | 1.120 | 2092.4 | 409600 índices guardados |
| 2048 | TRN-v3 | pos+rpos k=5 | 0.305 | 571.3 | 524288 segmentos guardados |
| 2048 | TRN-v4 | pos m=1 | 0.744 | 323.8 | 159032 contadores i32 ≠ 0 |
| 2048 | TRN-v5 | surcos pos L=64 (fatiga a=1 γ=1) | 0.153 | 1410.9 | 218417 contadores u32 ≠ 0 |
| 2048 | TRN-v5+H | surcos pos L=64 (fatiga a=1 γ=1) | 0.153 | 1410.9 | 218417 (ver config) |

## reverse(L=8,V=10)

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 99.4 ± 0.1 | 10.2 ± 0.3 | 42.9 ± 0.2 | 69.7 ± 0.6 | 89.7 ± 0.1 | 100.0 ± 0.0 | Transformer |
| 128 | 99.9 ± 0.1 | 10.0 ± 0.3 | 57.7 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 512 | 100.0 ± 0.0 | 9.9 ± 0.3 | 69.3 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 2048 | 100.0 ± 0.0 | 10.2 ± 0.5 | 79.4 ± 0.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |

**Exactitud en test (secuencia completa)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 95.2 ± 0.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 3.8 ± 0.3 | 40.9 ± 1.4 | 100.0 ± 0.0 | Transformer |
| 128 | 99.6 ± 0.5 | 0.0 ± 0.0 | 0.1 ± 0.1 | 99.6 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 512 | 99.8 ± 0.2 | 0.0 ± 0.0 | 2.2 ± 0.4 | 100.0 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |
| 2048 | 100.0 ± 0.1 | 0.0 ± 0.0 | 9.9 ± 1.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | Transformer = TRN-v4 = TRN-v5 |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 32 | Transformer | d=64 lr=0.003 wd=0.01 | 382.513 | 1959.1 | 68362 parámetros f64 |
| 32 | TRN-literal | D=10000 W=200 | 0.017 | 218.4 | 6400 índices guardados |
| 32 | TRN-v3 | pos k=5 | 0.005 | 189.9 | 8192 segmentos guardados |
| 32 | TRN-v4 | pos m=16 | 2.613 | 319.7 | 213568 contadores i32 ≠ 0 |
| 32 | TRN-v5 | surcos pos L=64 (backoff z=1) | 0.002 | 175.5 | 87867 contadores u32 ≠ 0 |
| 32 | TRN-v5+H | hipótesis puntero (hipótesis consistente con train) | 0.000 | 0.2 | 0 (ver config) |
| 128 | Transformer | d=64 lr=0.001 wd=0.01 | 20.070 | 2049.0 | 68362 parámetros f64 |
| 128 | TRN-literal | D=10000 W=200 | 0.081 | 322.6 | 25600 índices guardados |
| 128 | TRN-v3 | pos+rpos k=5 | 0.022 | 189.5 | 32768 segmentos guardados |
| 128 | TRN-v4 | pos m=4 | 1.233 | 342.6 | 202422 contadores i32 ≠ 0 |
| 128 | TRN-v5 | surcos pos L=64 (fatiga a=0.1 γ=2) | 0.003 | 1391.6 | 179779 contadores u32 ≠ 0 |
| 128 | TRN-v5+H | surcos pos L=64 (fatiga a=0.1 γ=2) | 0.003 | 1391.6 | 179779 (ver config) |
| 512 | Transformer | d=64 lr=0.001 wd=0.01 | 14.487 | 1695.4 | 68362 parámetros f64 |
| 512 | TRN-literal | D=10000 W=200 | 0.519 | 776.6 | 102400 índices guardados |
| 512 | TRN-v3 | pos k=5 | 0.097 | 267.1 | 131072 segmentos guardados |
| 512 | TRN-v4 | pos m=1 | 0.325 | 375.1 | 163610 contadores i32 ≠ 0 |
| 512 | TRN-v5 | surcos pos L=64 (fatiga a=1 γ=1) | 0.019 | 1222.5 | 217931 contadores u32 ≠ 0 |
| 512 | TRN-v5+H | surcos pos L=64 (fatiga a=1 γ=1) | 0.019 | 1222.5 | 217931 (ver config) |
| 2048 | Transformer | d=64 lr=0.001 wd=0.01 | 14.402 | 2417.6 | 68362 parámetros f64 |
| 2048 | TRN-literal | D=10000 W=200 | 1.091 | 2277.8 | 409600 índices guardados |
| 2048 | TRN-v3 | pos+rpos k=5 | 0.338 | 544.9 | 524288 segmentos guardados |
| 2048 | TRN-v4 | pos m=1 | 1.133 | 429.2 | 159032 contadores i32 ≠ 0 |
| 2048 | TRN-v5 | surcos pos L=64 (fatiga a=1 γ=1) | 0.071 | 1096.6 | 218417 contadores u32 ≠ 0 |
| 2048 | TRN-v5+H | surcos pos L=64 (fatiga a=1 γ=1) | 0.071 | 1096.6 | 218417 (ver config) |

## sort(L=8,V=10)

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 49.0 ± 1.2 | 25.5 ± 2.3 | 40.1 ± 0.5 | 43.4 ± 1.7 | 42.0 ± 1.1 | 100.0 ± 0.0 | Transformer |
| 128 | 67.1 ± 1.4 | 25.8 ± 5.1 | 44.6 ± 1.5 | 56.3 ± 1.2 | 51.2 ± 1.1 | 100.0 ± 0.0 | Transformer |
| 512 | 99.6 ± 0.0 | 22.6 ± 5.0 | 49.7 ± 0.8 | 78.3 ± 0.6 | 61.8 ± 0.5 | 100.0 ± 0.0 | Transformer |
| 2048 | 99.9 ± 0.1 | 26.6 ± 4.1 | 52.9 ± 0.5 | 97.4 ± 0.4 | 68.3 ± 1.1 | 100.0 ± 0.0 | Transformer |

**Exactitud en test (secuencia completa)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 0.3 ± 0.1 | 0.0 ± 0.0 | 0.1 ± 0.1 | 0.3 ± 0.2 | 0.1 ± 0.1 | 100.0 ± 0.0 | Transformer = TRN-literal = TRN-v3 = TRN-v4 = TRN-v5 |
| 128 | 3.4 ± 0.6 | 0.0 ± 0.1 | 0.2 ± 0.1 | 1.6 ± 0.6 | 0.7 ± 0.2 | 100.0 ± 0.0 | Transformer |
| 512 | 97.5 ± 0.4 | 0.0 ± 0.0 | 0.3 ± 0.1 | 16.5 ± 1.1 | 3.8 ± 0.7 | 100.0 ± 0.0 | Transformer |
| 2048 | 99.2 ± 1.0 | 0.0 ± 0.0 | 0.6 ± 0.2 | 84.3 ± 2.4 | 3.9 ± 0.1 | 100.0 ± 0.0 | Transformer |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 32 | Transformer | d=64 lr=0.003 wd=0.01 | 232.253 | 1856.8 | 68362 parámetros f64 |
| 32 | TRN-literal | D=10000 W=200 | 0.015 | 218.8 | 6400 índices guardados |
| 32 | TRN-v3 | pos+rpos+3gram k=5 | 0.011 | 324.6 | 8192 segmentos guardados |
| 32 | TRN-v4 | pos+rpos+3gram m=16 | 6.906 | 2035.8 | 287353 contadores i32 ≠ 0 |
| 32 | TRN-v5 | surcos pos+rpos+3gram L=1024 (fatiga a=0.1 γ=2) | 0.022 | 4059.4 | 340009 contadores u32 ≠ 0 |
| 32 | TRN-v5+H | hipótesis orden cristalizado (hipótesis consistente con train) | 0.000 | 0.7 | 0 (ver config) |
| 128 | Transformer | d=64 lr=0.001 wd=0.1 | 456.478 | 2031.9 | 68362 parámetros f64 |
| 128 | TRN-literal | D=10000 W=200 | 0.081 | 344.7 | 25600 índices guardados |
| 128 | TRN-v3 | pos+rpos+3gram@fin k=5 | 0.036 | 298.6 | 32768 segmentos guardados |
| 128 | TRN-v4 | pos+rpos+3gram m=16 | 16.495 | 1995.7 | 301703 contadores i32 ≠ 0 |
| 128 | TRN-v5 | surcos pos L=64 (fatiga a=0.1 γ=2) | 0.005 | 1182.6 | 120403 contadores u32 ≠ 0 |
| 128 | TRN-v5+H | hipótesis orden cristalizado (hipótesis consistente con train) | 0.000 | 0.6 | 0 (ver config) |
| 512 | Transformer | d=64 lr=0.003 wd=0.01 | 341.208 | 1246.5 | 68362 parámetros f64 |
| 512 | TRN-literal | D=10000 W=200 | 0.368 | 498.8 | 102400 índices guardados |
| 512 | TRN-v3 | pos+rpos+3gram k=5 | 0.145 | 366.8 | 131072 segmentos guardados |
| 512 | TRN-v4 | pos+rpos m=4 | 66.926 | 592.6 | 239677 contadores i32 ≠ 0 |
| 512 | TRN-v5 | surcos pos+rpos+3gram L=256 (fatiga a=0.1 γ=2) | 0.218 | 5441.3 | 703756 contadores u32 ≠ 0 |
| 512 | TRN-v5+H | hipótesis orden cristalizado (hipótesis consistente con train) | 0.000 | 0.7 | 0 (ver config) |
| 2048 | Transformer | d=64 lr=0.003 wd=0.01 | 247.843 | 2062.8 | 68362 parámetros f64 |
| 2048 | TRN-literal | D=10000 W=200 | 0.973 | 2036.6 | 409600 índices guardados |
| 2048 | TRN-v3 | pos+rpos+3gram k=5 | 0.805 | 969.0 | 524288 segmentos guardados |
| 2048 | TRN-v4 | pos+rpos m=1 | 254.612 | 1037.8 | 247616 contadores i32 ≠ 0 |
| 2048 | TRN-v5 | surcos pos+rpos+3gram L=1024 (fatiga a=0.1 γ=2) | 0.806 | 5204.5 | 1847909 contadores u32 ≠ 0 |
| 2048 | TRN-v5+H | hipótesis orden cristalizado (hipótesis consistente con train) | 0.001 | 1.1 | 0 (ver config) |

## sentimiento(negación+pero)

_etiqueta = polaridad de la última cláusula, invertida por 'no'_

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 32 | 51.0 ± 2.4 | 50.9 ± 1.5 | 56.2 ± 1.3 | 54.4 ± 1.4 | 54.8 ± 3.1 | 54.8 ± 3.1 | TRN-v3 |
| 128 | 57.2 ± 5.7 | 49.6 ± 0.4 | 70.3 ± 2.9 | 68.3 ± 4.2 | 69.7 ± 2.2 | 69.7 ± 2.2 | TRN-v3 |
| 512 | 98.6 ± 1.7 | 50.7 ± 1.4 | 78.4 ± 3.9 | 85.9 ± 2.3 | 94.5 ± 0.9 | 94.5 ± 0.9 | Transformer |
| 2048 | 100.0 ± 0.1 | 50.8 ± 2.9 | 92.3 ± 0.8 | 99.6 ± 0.3 | 99.8 ± 0.2 | 99.8 ± 0.2 | Transformer = TRN-v4 = TRN-v5 |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 32 | Transformer | d=64 lr=0.003 wd=0.01 | 183.486 | 2441.4 | 69058 parámetros f64 |
| 32 | TRN-literal | D=10000 W=200 | 0.026 | 295.3 | 6400 índices guardados |
| 32 | TRN-v3 | pos+rpos+3gram@fin k=1 | 0.015 | 338.3 | 8192 segmentos guardados |
| 32 | TRN-v4 | pos+rpos+3gram@fin+induct m=4 | 0.069 | 168.3 | 7810 contadores i32 ≠ 0 |
| 32 | TRN-v5 | surcos pos+rpos+3gram@fin L=64 (fatiga a=0.1 γ=2) | 0.001 | 202.6 | 8073 contadores u32 ≠ 0 |
| 32 | TRN-v5+H | surcos pos+rpos+3gram@fin L=64 (fatiga a=0.1 γ=2) | 0.001 | 202.6 | 8073 (ver config) |
| 128 | Transformer | d=32 lr=0.003 wd=0.01 | 129.729 | 995.0 | 18146 parámetros f64 |
| 128 | TRN-literal | D=10000 W=200 | 0.076 | 448.3 | 25600 índices guardados |
| 128 | TRN-v3 | pos+rpos+induct k=1 | 0.045 | 540.0 | 32768 segmentos guardados |
| 128 | TRN-v4 | pos+rpos+3gram@fin+induct m=16 | 0.262 | 98.2 | 8146 contadores i32 ≠ 0 |
| 128 | TRN-v5 | surcos pos+rpos+3gram@fin L=1024 (fatiga a=0.1 γ=2) | 0.009 | 293.5 | 65430 contadores u32 ≠ 0 |
| 128 | TRN-v5+H | surcos pos+rpos+3gram@fin L=1024 (fatiga a=0.1 γ=2) | 0.009 | 293.5 | 65430 (ver config) |
| 512 | Transformer | d=32 lr=0.003 wd=0.01 | 67.181 | 1669.6 | 18146 parámetros f64 |
| 512 | TRN-literal | D=10000 W=200 | 0.404 | 1432.7 | 102400 índices guardados |
| 512 | TRN-v3 | pos+rpos+induct k=5 | 0.274 | 639.0 | 131072 segmentos guardados |
| 512 | TRN-v4 | pos+rpos+3gram@fin+induct m=16 | 0.645 | 103.1 | 8178 contadores i32 ≠ 0 |
| 512 | TRN-v5 | surcos pos+rpos+3gram@fin L=1024 (backoff z=1) | 0.056 | 146.7 | 93033 contadores u32 ≠ 0 |
| 512 | TRN-v5+H | surcos pos+rpos+3gram@fin L=1024 (backoff z=1) | 0.056 | 146.7 | 93033 (ver config) |
| 2048 | Transformer | d=64 lr=0.001 wd=0.01 | 46.828 | 2589.0 | 69058 parámetros f64 |
| 2048 | TRN-literal | D=10000 W=200 | 2.463 | 4627.4 | 409600 índices guardados |
| 2048 | TRN-v3 | pos+rpos+induct k=5 | 0.540 | 977.5 | 524288 segmentos guardados |
| 2048 | TRN-v4 | pos+rpos+3gram m=1 | 1.568 | 114.4 | 8142 contadores i32 ≠ 0 |
| 2048 | TRN-v5 | surcos pos+rpos+3gram@fin L=1024 (fatiga a=1 γ=2) | 0.165 | 488.7 | 108415 contadores u32 ≠ 0 |
| 2048 | TRN-v5+H | surcos pos+rpos+3gram@fin L=1024 (fatiga a=1 γ=2) | 0.165 | 488.7 | 108415 (ver config) |

## recall(pares=4,K=16,V=16)

_la salida se evalúa solo en la última posición_

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | TRN-unbind* | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|---|
| 128 | 20.5 ± 1.9 | 5.4 ± 0.6 | 28.3 ± 1.7 | 72.1 ± 3.3 | 99.5 ± 0.6 | 99.5 ± 0.6 | 100.0 ± 0.0 | TRN-v5 |
| 512 | 27.8 ± 2.8 | 5.8 ± 0.5 | 38.1 ± 1.2 | 98.3 ± 1.6 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | TRN-v5 |
| 2048 | 35.1 ± 5.3 | 6.0 ± 0.6 | 47.6 ± 1.6 | 99.9 ± 0.2 | 99.8 ± 0.2 | 99.8 ± 0.2 | 100.0 ± 0.0 | TRN-v4 = TRN-v5 |
| 8192 | 99.5 ± 0.2 | 6.3 ± 0.3 | 57.2 ± 3.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | TRN-v4 = TRN-v5 |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 128 | Transformer | d=64 lr=0.003 wd=0.01 | 643.590 | 1040.8 | 70224 parámetros f64 |
| 128 | TRN-literal | D=10000 W=200 | 0.213 | 519.7 | 25600 índices guardados |
| 128 | TRN-v3 | pos+rpos+induct k=5 | 0.034 | 315.7 | 32768 segmentos guardados |
| 128 | TRN-v4 | pos+rpos+induct m=16 | 9.576 | 2022.8 | 64465 contadores i32 ≠ 0 |
| 128 | TRN-v5 | surcos pos+rpos+induct L=64 (backoff z=1) | 0.007 | 140.9 | 58404 contadores u32 ≠ 0 |
| 128 | TRN-v5+H | surcos pos+rpos+induct L=64 (backoff z=1) | 0.007 | 140.9 | 58404 (ver config) |
| 128 | TRN-unbind* | W=256 L=64 | 0.000 | 151.0 | 0  |
| 512 | Transformer | d=64 lr=0.003 wd=0.01 | 726.771 | 2457.5 | 70224 parámetros f64 |
| 512 | TRN-literal | D=10000 W=200 | 0.579 | 808.6 | 102400 índices guardados |
| 512 | TRN-v3 | pos+rpos+induct k=5 | 0.147 | 332.3 | 131072 segmentos guardados |
| 512 | TRN-v4 | pos+rpos+induct m=1 | 2.934 | 2326.8 | 59972 contadores i32 ≠ 0 |
| 512 | TRN-v5 | surcos pos+rpos+induct L=64 (backoff z=1) | 0.035 | 86.7 | 65449 contadores u32 ≠ 0 |
| 512 | TRN-v5+H | surcos pos+rpos+induct L=64 (backoff z=1) | 0.035 | 86.7 | 65449 (ver config) |
| 512 | TRN-unbind* | W=256 L=64 | 0.000 | 142.4 | 0  |
| 2048 | Transformer | d=64 lr=0.001 wd=0.1 | 1492.223 | 2465.1 | 70224 parámetros f64 |
| 2048 | TRN-literal | D=10000 W=200 | 2.340 | 2080.5 | 409600 índices guardados |
| 2048 | TRN-v3 | pos+rpos+induct k=5 | 0.541 | 692.3 | 524288 segmentos guardados |
| 2048 | TRN-v4 | pos+rpos+induct m=1 | 1.099 | 1656.5 | 60178 contadores i32 ≠ 0 |
| 2048 | TRN-v5 | surcos pos+rpos+induct L=64 (fatiga a=1 γ=1) | 0.094 | 498.0 | 65536 contadores u32 ≠ 0 |
| 2048 | TRN-v5+H | surcos pos+rpos+induct L=64 (fatiga a=1 γ=1) | 0.094 | 498.0 | 65536 (ver config) |
| 2048 | TRN-unbind* | W=256 L=64 | 0.000 | 163.8 | 0  |
| 8192 | Transformer | d=64 lr=0.001 wd=0.01 | 426.598 | 2120.0 | 70224 parámetros f64 |
| 8192 | TRN-literal | D=10000 W=200 | 11.439 | 10642.3 | 1638400 índices guardados |
| 8192 | TRN-v3 | pos+rpos+induct k=5 | 3.455 | 2849.2 | 2097152 segmentos guardados |
| 8192 | TRN-v4 | pos+rpos+induct m=1 | 1.358 | 2337.5 | 60390 contadores i32 ≠ 0 |
| 8192 | TRN-v5 | surcos pos+rpos+induct L=64 (fatiga a=1 γ=1) | 0.357 | 528.5 | 65536 contadores u32 ≠ 0 |
| 8192 | TRN-v5+H | surcos pos+rpos+induct L=64 (fatiga a=1 γ=1) | 0.357 | 528.5 | 65536 (ver config) |
| 8192 | TRN-unbind* | W=256 L=64 | 0.000 | 187.8 | 0  |

## modadd(p=23,train=50%)

_test = pares (a,b) nunca vistos_

**Exactitud en test (por token)**

| N train | Transformer | TRN-literal | TRN-v3 | TRN-v4 | TRN-v5 | TRN-v5+H | mejor (sin contar v5+H) |
|---|---|---|---|---|---|---|---|
| 265 | 19.7 ± 27.0 | 1.0 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | Transformer |

**Coste (media sobre semillas, config elegida)**

| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |
|---|---|---|---|---|---|
| 265 | Transformer | d=64 lr=0.003 wd=1 | 603.931 | 312.7 | 71127 parámetros f64 |
| 265 | TRN-literal | D=10000 W=200 | 0.039 | 802.9 | 53000 índices guardados |
| 265 | TRN-v3 | pos k=1 | 0.020 | 97.1 | 67840 segmentos guardados |
| 265 | TRN-v4 | pos m=1 | 0.035 | 8.1 | 17362 contadores i32 ≠ 0 |
| 265 | TRN-v5 | surcos pos+rpos+3gram@fin L=64 (fatiga a=1 γ=4) | 0.003 | 133.3 | 61331 contadores u32 ≠ 0 |
| 265 | TRN-v5+H | cristalización Z_C (abstenciones test 0) | 0.001 | 0.3 | 1104 (ver config) |

## Resumen: TRN-v5 (sin neuronas) vs Transformer (exactitud por token en test)

| tarea | N train | TRN-v5 (memoria pura) | TRN-v5+H (con hipótesis) | TRN-v4 (perceptrón) | Transformer | veredicto v5 | veredicto v5+H |
|---|---|---|---|---|---|---|---|
| xor(4 patrones) | 4 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| copy(L=8,V=10) | 32 | 89.7 | 100.0 | 69.7 | 100.0 | Transformer gana | empate (±1) |
| copy(L=8,V=10) | 128 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| copy(L=8,V=10) | 512 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| copy(L=8,V=10) | 2048 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| reverse(L=8,V=10) | 32 | 89.7 | 100.0 | 69.7 | 99.4 | Transformer gana | empate (±1) |
| reverse(L=8,V=10) | 128 | 100.0 | 100.0 | 100.0 | 99.9 | empate (±1) | empate (±1) |
| reverse(L=8,V=10) | 512 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| reverse(L=8,V=10) | 2048 | 100.0 | 100.0 | 100.0 | 100.0 | empate (±1) | empate (±1) |
| sort(L=8,V=10) | 32 | 42.0 | 100.0 | 43.4 | 49.0 | Transformer gana | **TRN gana** |
| sort(L=8,V=10) | 128 | 51.2 | 100.0 | 56.3 | 67.1 | Transformer gana | **TRN gana** |
| sort(L=8,V=10) | 512 | 61.8 | 100.0 | 78.3 | 99.6 | Transformer gana | empate (±1) |
| sort(L=8,V=10) | 2048 | 68.3 | 100.0 | 97.4 | 99.9 | Transformer gana | empate (±1) |
| sentimiento(negación+pero) | 32 | 54.8 | 54.8 | 54.4 | 51.0 | **TRN gana** | **TRN gana** |
| sentimiento(negación+pero) | 128 | 69.7 | 69.7 | 68.3 | 57.2 | **TRN gana** | **TRN gana** |
| sentimiento(negación+pero) | 512 | 94.5 | 94.5 | 85.9 | 98.6 | Transformer gana | Transformer gana |
| sentimiento(negación+pero) | 2048 | 99.8 | 99.8 | 99.6 | 100.0 | empate (±1) | empate (±1) |
| recall(pares=4,K=16,V=16) | 128 | 99.5 | 99.5 | 72.1 | 20.5 | **TRN gana** | **TRN gana** |
| recall(pares=4,K=16,V=16) | 512 | 100.0 | 100.0 | 98.3 | 27.8 | **TRN gana** | **TRN gana** |
| recall(pares=4,K=16,V=16) | 2048 | 99.8 | 99.8 | 99.9 | 35.1 | **TRN gana** | **TRN gana** |
| recall(pares=4,K=16,V=16) | 8192 | 100.0 | 100.0 | 100.0 | 99.5 | empate (±1) | empate (±1) |
| modadd(p=23,train=50%) | 265 | 0.0 | 100.0 | 0.0 | 19.7 | Transformer gana | **TRN gana** |
