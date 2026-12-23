# Lenguaje real: Tiny Shakespeare (caracteres)

Generado por `cargo run --release --bin lm -- --budget 1200 --d 128 --layers 4 --ctx 64 --frac 0.1` con 16 hilos.

Texto: 1115394 caracteres, vocabulario 65. Train usado = [0, 95366) (10 % del tramo de train), val = [953661, 1003854), test = [1003854, 1115394).

## TRN-LM (sin neuronas)

| orden | descuento | entrenamiento (s) | contextos guardados | val bpc (sin sonda) |
|---|---|---|---|---|
| 3 | KN | 0.2 | 6940 | 3.0306 |
| 3 | KN modificado | 0.2 | 6940 | 2.9505 |
| 4 | KN | 0.3 | 24951 | 2.9742 |
| 4 | KN modificado | 0.3 | 24951 | 2.8644 |
| 5 | KN | 0.5 | 59622 | 2.9747 |
| 5 | KN modificado | 0.5 | 59622 | 2.8530 |
| 6 | KN | 0.7 | 110157 | 2.9796 |
| 6 | KN modificado | 0.7 | 110157 | 2.8554 |
| 7 | KN | 0.9 | 173602 | 2.9813 |
| 7 | KN modificado | 0.9 | 173602 | 2.8565 |
| 8 | KN | 1.2 | 246916 | 2.9793 |
| 8 | KN modificado | 1.3 | 246916 | 2.8555 |
| 10 | KN | 2.0 | 411386 | 2.9780 |
| 10 | KN modificado | 2.0 | 411386 | 2.8543 |

Elegido por val: orden 5 (KN modificado), sonda de inducción λ=0.2, sufijo 3, ventana 4000 (val bpc 2.5366).
**TRN-LM test: 2.5552 bpc, exactitud top-1 49.1 %**. Entrenamiento 0.5 s (1 hilo), inferencia 15 µs/carácter.

## Transformer causal

Configuración: d=128, 4 capas, 4 cabezas, contexto 64, 816193 parámetros. AdamW lr 1e-3, batch 32, wd 0.1, warmup 200, coseno. Pasos planificados: 2889 (presupuesto 1200 s).

| paso | tiempo (s) | loss train (nats) | val bpc |
|---|---|---|---|
| 240 | 99 | 2.367 | 3.5572 |
| 480 | 198 | 1.891 | 3.2333 |
| 720 | 294 | 1.691 | 3.1312 |
| 960 | 389 | 1.561 | 3.0780 |
| 1200 | 484 | 1.465 | 3.0390 |
| 1440 | 579 | 1.386 | 3.0553 |
| 1680 | 672 | 1.306 | 3.0935 |
| 1920 | 765 | 1.248 | 3.1480 |
| 2160 | 857 | 1.188 | 3.2052 |
| 2400 | 948 | 1.132 | 3.2663 |
| 2640 | 1039 | 1.099 | 3.3124 |
| 2880 | 1130 | 1.074 | 3.3585 |
| 2889 | 1133 | 1.075 | 3.3519 |

**Transformer test: 3.2004 bpc, exactitud top-1 42.0 %**. Entrenamiento 1133 s con 16 hilos (2889 pasos), inferencia ≈ 1467 µs/carácter·hilo.

## Resumen

| modelo | test bpc | exactitud top-1 | entrenamiento |
|---|---|---|---|
| TRN-LM (sin neuronas) | 2.5552 | 49.1 % | 0.5 s · 1 hilo |
| Transformer | 3.2004 | 42.0 % | 1133 s · 16 hilos |

El Transformer NO alcanzó en val a la TRN-LM (val 2.5366) dentro del presupuesto.

## Muestras (temperatura 0.8, mismo prompt)

**TRN-LM**

```
ROMEO:
I'll fierce
Half this to be see
Corioury; together had you
To putin,
You, my poor it as before that had be accent, go do sort: yond curne
My forth therefore for your as he,
That I abhors; which youry with therefore in the common
Wd-for in my shield-incensibly every well, shield:
He do o' the charges of Rome thus I cannot go with his good upon you our age
Man-ented the people
But sweet lady: do soo
```

**Transformer**

```
ROMEO:
I hear but dies every with him Capituw you.
Alm's makester jourself honour.

MENENIUS:
A conform as he in a cittle?

BRUTUS:
Out,
I grant must for to the corn:
Ay,'tis be the fight a nather.

BRUTUS:
The senate, sir, and give your countroch,
Were they lorfe their vaugeter and bile.

MENENIUS:
Condition!
Call'dience againg horous, what sing upon of you,
That be so; but said fallows: our power,
In p
```
