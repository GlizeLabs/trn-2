# Lenguaje real: Tiny Shakespeare (caracteres)

Generado por `cargo run --release --bin lm -- --budget 1200 --d 128 --layers 4 --ctx 64 --frac 0.3` con 16 hilos.

Texto: 1115394 caracteres, vocabulario 65. Train usado = [0, 286098) (30 % del tramo de train), val = [953661, 1003854), test = [1003854, 1115394).

## TRN-LM (sin neuronas)

| orden | descuento | entrenamiento (s) | contextos guardados | val bpc (sin sonda) |
|---|---|---|---|---|
| 3 | KN | 0.6 | 9375 | 2.7906 |
| 3 | KN modificado | 0.5 | 9375 | 2.7441 |
| 4 | KN | 0.9 | 38645 | 2.6726 |
| 4 | KN modificado | 0.9 | 38645 | 2.5998 |
| 5 | KN | 1.4 | 105867 | 2.6655 |
| 5 | KN modificado | 1.4 | 105867 | 2.5731 |
| 6 | KN | 2.1 | 218931 | 2.6752 |
| 6 | KN modificado | 2.0 | 218931 | 2.5737 |
| 7 | KN | 2.8 | 375079 | 2.6814 |
| 7 | KN modificado | 2.8 | 375079 | 2.5761 |
| 8 | KN | 3.7 | 567961 | 2.6811 |
| 8 | KN modificado | 3.7 | 567961 | 2.5756 |
| 10 | KN | 5.8 | 1028390 | 2.6792 |
| 10 | KN modificado | 5.8 | 1028390 | 2.5747 |

Elegido por val: orden 5 (KN modificado), sonda de inducción λ=0.2, sufijo 3, ventana 4000 (val bpc 2.3418).
**TRN-LM test: 2.3715 bpc, exactitud top-1 51.1 %**. Entrenamiento 1.4 s (1 hilo), inferencia 15 µs/carácter.

## Transformer causal

Configuración: d=128, 4 capas, 4 cabezas, contexto 64, 816193 parámetros. AdamW lr 1e-3, batch 32, wd 0.1, warmup 200, coseno. Pasos planificados: 2956 (presupuesto 1200 s).

| paso | tiempo (s) | loss train (nats) | val bpc |
|---|---|---|---|
| 246 | 100 | 2.411 | 3.4632 |
| 492 | 199 | 1.967 | 3.1059 |
| 738 | 298 | 1.772 | 2.9691 |
| 984 | 397 | 1.665 | 2.9071 |
| 1230 | 495 | 1.583 | 2.8328 |
| 1476 | 592 | 1.531 | 2.7866 |
| 1722 | 689 | 1.476 | 2.7651 |
| 1968 | 786 | 1.438 | 2.7458 |
| 2214 | 883 | 1.404 | 2.7294 |
| 2460 | 979 | 1.389 | 2.7202 |
| 2706 | 1073 | 1.356 | 2.7143 |
| 2952 | 1168 | 1.354 | 2.7210 |
| 2956 | 1169 | 1.354 | 2.7202 |

**Transformer test: 2.8437 bpc, exactitud top-1 46.7 %**. Entrenamiento 1169 s con 16 hilos (2956 pasos), inferencia ≈ 1465 µs/carácter·hilo.

## Resumen

| modelo | test bpc | exactitud top-1 | entrenamiento |
|---|---|---|---|
| TRN-LM (sin neuronas) | 2.3715 | 51.1 % | 1.4 s · 1 hilo |
| Transformer | 2.8437 | 46.7 % | 1169 s · 16 hilos |

El Transformer NO alcanzó en val a la TRN-LM (val 2.3418) dentro del presupuesto.

## Muestras (temperatura 0.8, mismo prompt)

**TRN-LM**

```
ROMEO:
He that with a lives execution
'Smally with thy scorn wroubled us hand the goes well as cannot that liberties, he is a temptious Clarence
To he matter?

GLOUCESTER:
Have done deed face thy soul wrous to stand in the deep desire as cheap against my lord, as I did not;
My wife's no more a dozel'Peace; and pardons, and in the noble could them that says sing could therefore a pe
Nor my motherefore law
```

**Transformer**

```
ROMEO:
He villay that of all the good Catesby your voices.

CORIOLANUS:
That, sir, by burnefit
Citizens and in ellected for betterings? 'never tell him:
So!

First Comesby, Come:
As end if he was reventives to the state,
That the tory as discent for a deed, though up.

Mest Servingman:
I less I proceed indence particulain and well.

Second Citizen:
Our, sweet that are master than false to the people:
O s
```
