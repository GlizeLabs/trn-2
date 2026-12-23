# trn-2: TRN auditada, corregida y sin neuronas frente a un Transformer entrenado (Rust puro)

Reimplementación desde cero, **solo con `std`** (sin crates), de:

- la teoría TRN tal como está escrita (`TRN-literal`),
- la **TRN v5 corregida y sin neuronas**: códigos de bloque con binding modular, memoria de surcos de una sola pasada, lectura por fatiga informacional o backoff, sonda de inducción por unbinding, hipótesis estructurales verificables y contadores de 4 bits,
- versiones intermedias (`TRN-v3` k-NN; `TRN-v4`, que resultó ser un perceptrón y se conserva solo como referencia),
- un **Transformer entrenado de verdad** (autograd propio verificado por gradient-check, AdamW, early stopping).

📄 **Paper actualizado: [`PAPER.md`](PAPER.md)** · 📝 Notas y lista de errores de la teoría original: [`NOTAS.md`](NOTAS.md) · 📊 Resultados: [`results/BENCH.md`](results/BENCH.md), [`results/AUDITORIA.md`](results/AUDITORIA.md)

## Resultado en una línea

Frente a un Transformer entrenado (3 semillas, selección solo por validación), la TRN-v5+H **gana en 8 de 22 casos, empata en 13 y pierde en 1**, y entrena entre 10³ y 10⁵ veces más rápido. Gana en memoria asociativa y con pocos datos. Las victorias en sort y en la suma modular vienen de hipótesis estructurales (ver PAPER §6).

## Ejecutar

```bash
cargo test --release                 # 27 tests: gradient-check, invertibilidad, controles negativos, splits disjuntos…
cargo run --release --bin audit      # verifica numéricamente las afirmaciones de la teoría → results/AUDITORIA.md
cargo run --release --bin bench      # benchmark completo (≈1-2 h con 16 hilos) → results/BENCH.md + bench_raw.csv
cargo run --release --bin bench -- --quick            # 1 semilla, 1 tamaño (≈8 min)
cargo run --release --bin bench -- --only senti,recall
cargo run --release --bin bench -- --reuse results/bench_raw.csv   # reutiliza resultados ya calculados
cargo run --release --example quant4  # entrenamiento con contadores de 4 bits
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
| `src/tasks.rs` | XOR, copy, reverse, sort, sentimiento con negación y "pero", recall asociativo, suma modular |
| `src/bin/audit.rs` | auditoría A1–A9 |
| `src/bin/bench.rs` | protocolo de comparación |

## Protocolo de comparación

- train / val / test **disjuntos** (se comprueba con `assert_disjoint`). Test = 1000 entradas nunca vistas.
- Cada modelo elige su configuración **solo por validación**. Test se evalúa una vez.
- 3 semillas por punto, media ± desviación.
- **Ninguna cifra está escrita a mano**: todo sale de la ejecución.

`.cargo/config.toml` compila con `target-cpu=native` (popcount por hardware). Bórralo si necesitas binarios portables.

## Créditos

Teoría original: Glize Labs. Auditoría, correcciones, v5 y experimentos: Glize Labs con la asistencia de Claude (Anthropic).
