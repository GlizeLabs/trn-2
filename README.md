# trn-2: TRN auditada, corregida y sin neuronas frente a un Transformer entrenado (Rust puro)

Reimplementación desde cero, **solo con `std`** (sin crates), de:

- la teoría TRN tal como está escrita (`TRN-literal`),
- la **TRN v5 corregida y sin neuronas**: códigos de bloque con binding modular, memoria de surcos de una sola pasada, lectura por fatiga informacional o backoff, sonda de inducción por unbinding, hipótesis estructurales verificables y contadores de 4 bits,
- versiones intermedias (`TRN-v3` k-NN; `TRN-v4`, que resultó ser un perceptrón y se conserva solo como referencia),
- un **Transformer entrenado de verdad** (autograd propio verificado por gradient-check, AdamW, early stopping).

📄 **Paper actualizado: [`PAPER.md`](PAPER.md)** · 📝 Notas y lista de errores de la teoría original: [`NOTAS.md`](NOTAS.md) · 📊 Resultados: [`results/BENCH.md`](results/BENCH.md), [`results/AUDITORIA.md`](results/AUDITORIA.md)

## Resultado en una línea

Frente a un Transformer entrenado (3 semillas, selección solo por validación), la TRN-v5+H **gana en 8 de 22 casos, empata en 13 y pierde en 1**, y entrena entre 10³ y 10⁵ veces más rápido. Gana en memoria asociativa y con pocos datos. Las victorias en sort y en la suma modular vienen de hipótesis estructurales (ver PAPER §6).

**Texto real (Tiny Shakespeare, PAPER §7).** La TRN-LM jerárquica sin neuronas obtiene **2,123 bpc en test** (2,139 con contadores de 4 bits). Ajustarla cuesta 8,6 s en 1 hilo.

**Duelo en GPU.** El "baby GPT" de nanoGPT (10,8 M de parámetros), reimplementado en PyTorch y entrenado en GPU, obtiene 2,482 con el mismo protocolo. Con los datos de entrenamiento de nanoGPT:
- la TRN obtiene **2,030 sin mirar test**;
- el Transformer obtiene 2,108 eligiendo su checkpoint sobre test, como hace nanoGPT, que publica ≈ 2,120.

Al Transformer no le falta cómputo: le faltan datos, porque sobreajusta.

**Memoria.** Con surcos compactos, la TRN ocupa 30 MB (antes 350) con resultados idénticos. Con olvido de surcos débiles, 12 MB dan 2,129 bpc y 3,5 MB dan 2,247. Con la misma memoria que el Transformer pequeño (3,3 MB, 2,440), la TRN sigue ganando.

**Escala (PAPER §8).** En enwik8 (100 MB), la TRN llega a 1,561 bpc, pero el Transformer en GPU va mejor (1,40 en val): con mucho texto, **la TRN pierde**.

**Composición (PAPER §10).** La TRN responde relaciones de 2 y 3 pasos que nunca guardó, con un 100 % hasta 100.000 entidades.

La TRN-LM es honestamente un modelo de n-gramas con caché y mezcla bayesiana: competitivo a esta escala, pero no un sustituto de los Transformers a gran escala. La generalización por similitud de SDRs (PAPER §7.8) da clases de palabras con sentido, pero no mejora el modelo: es un resultado negativo.

## Ejecutar

```bash
cargo test --release                 # 34 tests: gradient-check, invertibilidad, controles negativos, splits disjuntos…
cargo run --release --bin audit      # verifica numéricamente las afirmaciones de la teoría → results/AUDITORIA.md
cargo run --release --bin bench      # benchmark completo (≈1-2 h con 16 hilos) → results/BENCH.md + bench_raw.csv
cargo run --release --bin bench -- --quick            # 1 semilla, 1 tamaño (≈8 min)
cargo run --release --bin bench -- --only senti,recall
cargo run --release --bin bench -- --reuse results/bench_raw.csv   # reutiliza resultados ya calculados
cargo run --release --example quant4  # entrenamiento con contadores de 4 bits
```

### Lenguaje real (Tiny Shakespeare)

Los datos no se incluyen en el repositorio:

```bash
mkdir -p data && curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
sha256sum data/tinyshakespeare.txt   # 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
cargo run --release --bin lm -- --budget 4500 --d 128 --layers 4 --ctx 64   # TRN-LM vs Transformer → results/LM.md
cargo run --release --example lmmix         # TRN-LM jerárquica (búsqueda de estructura por val)
cargo run --release --example lmq           # ídem con contadores de 4 bits
cargo run --release --example lmsim         # clases por resonancia de SDRs vs control aleatorio
cargo run --release --example lmnano        # TRN con los datos de entrenamiento de nanoGPT
cargo run --release --example lmprune       # curva memoria-bpc del olvido de surcos
python baselines/gpt_torch.py               # Transformer en GPU (PyTorch + CUDA) → results/LM_gpu.md
```

`TRN_THREADS=n` limita los hilos.

## Estructura

| archivo | qué hace |
|---|---|
| `src/rng.rs` | PRNG xoshiro256** + SplitMix64 (determinista) |
| `src/ag.rs` | autograd en modo reverso (matmul, layernorm, softmax causal, CE…) + gradient-check |
| `src/transformer.rs` | Transformer pre-LN, multi-cabeza, entrenamiento con AdamW + warmup/coseno + early stopping |
| `src/sdr.rs` | SDR plano del paper (XOR/OR/AND/thinning) y SDR segmentado corregido (bind modular, bundle por mayoría) |
| `src/trn.rs` | `Literal`, `Mem` (v3), `Proto` (v4), `GrooveModel` (v5, con contadores de 4 bits) y el codificador de rasgos |
| `src/algebra.rs` | hipótesis estructurales: cristalización algebraica, puntero, orden cristalizado |
| `src/lm.rs` | TRN-LM: memoria de contextos con claves SDR, Kneser-Ney (simple/modificado), sonda de inducción |
| `src/sim.rs` | SDRs distribucionales (PPMI + weighted MinHash), resonancia, cristalización de clases y control aleatorio |
| `src/lm2.rs` | TRN-LM jerárquica: cadenas de contextos (caracteres, palabras, línea, salto), inducción y mezcla bayesiana *fixed share* |
| `src/tasks.rs` | XOR, copy, reverse, sort, sentimiento con negación y "pero", recall asociativo, suma modular |
| `src/bin/audit.rs` | auditoría A1–A9 |
| `src/bin/bench.rs` | protocolo de comparación |
| `src/bin/lm.rs` | duelo en Tiny Shakespeare: TRN-LM vs Transformer causal (paralelismo de datos) |
| `examples/lm*.rs` | TRN-LM jerárquica (`lmmix`), 4 bits (`lmq`), barridos (`lmtrn`) y diagnóstico por experto (`lmdiag`), similitud (`lmsim`, `simdiag`) y datos de nanoGPT (`lmnano`) |
| `baselines/gpt_torch.py` | Transformer "baby GPT" en GPU (PyTorch), mismo split y métrica; `--nanogpt-protocol` = control |

## Protocolo de comparación

- train / val / test **disjuntos** (se comprueba con `assert_disjoint`). Test = 1000 entradas nunca vistas.
- Cada modelo elige su configuración **solo por validación**. Test se evalúa una vez.
- 3 semillas por punto, media ± desviación.
- **Ninguna cifra está escrita a mano**: todo sale de la ejecución.

`.cargo/config.toml` compila con `target-cpu=native` (popcount por hardware). Bórralo si necesitas binarios portables.

## Créditos

Teoría original: Glize Labs. Auditoría, correcciones, v5 y experimentos: Glize Labs con la asistencia de Claude (Anthropic).
