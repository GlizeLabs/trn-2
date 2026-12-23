# Transformer en GPU (PyTorch) — Tiny Shakespeare

GPU: NVIDIA GeForce GTX 1650, PyTorch 2.14.1+cu130. `python baselines/gpt_torch.py --budget 7200.0 --iters 5000 --frac 1.0 --layers 6 --heads 6 --d 384 --block 256 --batch 64 --dropout 0.2 --seed 1337 --out results/LM_gpu_nanogpt_protocol.md --nanogpt_protocol True`

Train usado = [0, 1003854), val = [953661, 1003854), test = [1003854, 1115394). Vocabulario 65.

**CONTROL con el protocolo de nanoGPT**: train = [0, 90 %) incluye el tramo de val y el checkpoint se elige SOBRE TEST (la columna "val bpc" es test). Solo sirve para validar la implementación frente a la cifra publicada; no es un resultado comparable.

Modelo: 6 capas, 6 cabezas, d=384, contexto 256, dropout 0.2, 10770816 parámetros. AdamW lr 1e-3→1e-4 (coseno, warmup 100), β=(0.9, 0.99), wd 0.1, batch 64, clip 1.0. 831 ms/iteración → 5000 iteraciones (presupuesto 7200 s).

| iteración | tiempo (s) | loss train (nats, media móvil) | val bpc |
|---|---|---|---|
| 250 | 216 | 2.273 | 3.0502 |
| 500 | 424 | 1.696 | 2.4862 |
| 750 | 631 | 1.477 | 2.2937 |
| 1000 | 838 | 1.369 | 2.1848 |
| 1250 | 1045 | 1.297 | 2.1362 |
| 1500 | 1253 | 1.239 | 2.1077 |
| 1750 | 1460 | 1.194 | 2.1097 |
| 2000 | 1668 | 1.150 | 2.1134 |
| 2250 | 1875 | 1.108 | 2.1149 |
| 2500 | 2083 | 1.068 | 2.1351 |
| 2750 | 2290 | 1.032 | 2.1850 |
| 3000 | 2499 | 0.996 | 2.2160 |
| 3250 | 2707 | 0.961 | 2.2705 |
| 3500 | 2914 | 0.929 | 2.2998 |
| 3750 | 3122 | 0.900 | 2.3691 |
| 4000 | 3330 | 0.871 | 2.3881 |
| 4250 | 3538 | 0.850 | 2.4319 |
| 4500 | 3747 | 0.831 | 2.4515 |
| 4750 | 3955 | 0.816 | 2.4799 |
| 5000 | 4165 | 0.808 | 2.5003 |

Mejor val 2.1077 en la iteración 1500.
**Transformer GPU test: 2.1077 bpc, exactitud top-1 57.1 %**. Entrenamiento 4165 s en GPU (5000 iteraciones), inferencia 35.3 µs/carácter (lotes de 64 ventanas).

**Muestra** (temperatura 0.8)

```
ROMEO:
I do sorry thee to from me, and I must accusation
That never royal nature with me:
So many of my sweetess sad excellent
We'll never years and corn to given the children's man.

DUKE OF YORK:
Good my neck morrow-confirming news!

DUCHESS OF YORK:
The middle is child.

DUCHESS OF YORK:
Cousin, stand saint Peter, do not about;
And all the commons to the exchange of what thou art,
Leave me in particul
```
