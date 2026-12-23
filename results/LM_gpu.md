# Transformer en GPU (PyTorch) — Tiny Shakespeare

GPU: NVIDIA GeForce GTX 1650, PyTorch 2.14.1+cu130. `python baselines/gpt_torch.py --budget 7200.0 --iters 5000 --frac 1.0 --layers 6 --heads 6 --d 384 --block 256 --batch 64 --dropout 0.2 --seed 1337 --out results/LM_gpu.md`

Train usado = [0, 953661), val = [953661, 1003854), test = [1003854, 1115394). Vocabulario 65.

Modelo: 6 capas, 6 cabezas, d=384, contexto 256, dropout 0.2, 10770816 parámetros. AdamW lr 1e-3→1e-4 (coseno, warmup 100), β=(0.9, 0.99), wd 0.1, batch 64, clip 1.0. 828 ms/iteración → 5000 iteraciones (presupuesto 7200 s).

| iteración | tiempo (s) | loss train (nats, media móvil) | val bpc |
|---|---|---|---|
| 250 | 216 | 2.263 | 3.0041 |
| 500 | 432 | 1.684 | 2.4929 |
| 750 | 648 | 1.467 | 2.3434 |
| 1000 | 866 | 1.359 | 2.2509 |
| 1250 | 1092 | 1.286 | 2.2211 |
| 1500 | 1299 | 1.232 | 2.1987 |
| 1750 | 1504 | 1.186 | 2.2128 |
| 2000 | 1710 | 1.139 | 2.2219 |
| 2250 | 1916 | 1.092 | 2.2658 |
| 2500 | 2136 | 1.054 | 2.3047 |
| 2750 | 2354 | 1.013 | 2.3234 |
| 3000 | 2566 | 0.972 | 2.3859 |
| 3250 | 2780 | 0.935 | 2.4444 |
| 3500 | 2995 | 0.903 | 2.4863 |
| 3750 | 3211 | 0.872 | 2.5488 |
| 4000 | 3426 | 0.846 | 2.5914 |
| 4250 | 3641 | 0.822 | 2.6238 |
| 4500 | 3856 | 0.802 | 2.6731 |
| 4750 | 4067 | 0.786 | 2.7028 |
| 5000 | 4273 | 0.775 | 2.7352 |

Mejor val 2.1987 en la iteración 1500.
**Transformer GPU test: 2.4821 bpc, exactitud top-1 53.6 %**. Entrenamiento 4273 s en GPU (5000 iteraciones), inferencia 34.6 µs/carácter (lotes de 64 ventanas).

**Muestra** (temperatura 0.8)

```
ROMEO:
I do sorry thee, madam, and her heart is with thee
And not God fearfully as neckled of my love.

PARIS:
Give me me me not me, my lord,
I would make thee some disposed must be contented
That I may rejoice my sovereign liege.

FRIAR LAURENCE:
For ship me, I will meet you word;
Let me them not shake your champions and all.

LADY ANNE:
I know my name, I am any sort:
That I am a prayer 'scape; and, to 
```
