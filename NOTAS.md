# Notas: TRN (Topological Resonance Networks). Qué es, qué está mal y qué se corrigió

Fuentes auditadas (repositorios de Glize Labs; trn-2.1, trn3.0 y trn-experiments **ahora son privados** por contener resultados no válidos; trn-1.0 sigue público como versión inicial):

| repo | contenido | estado |
|---|---|---|
| `GlizeLabs/trn-1.0` | 10 experimentos (Rust), `RESULTS_SUMMARY.md` | cifras mayormente fabricadas (ver C2–C7) |
| `GlizeLabs/trn-2.1` | `TRN_english.md` (la teoría), `TRN_v2_corrected.md`, v3.1 "Neural TRN" | teoría con errores (T1–T13); Parte II sobre un baseline sin entrenar |
| `GlizeLabs/trn3.0` | `trn_theory.py` + 4 `.rs` | el Python corre; los `.rs` no compilan (C15) |
| `Samuv5/trn-experiments` | — | **vacío** (repositorio sin commits) |

Todas las cifras marcadas **[A#]** salen de `cargo run --release --bin audit` (`results/AUDITORIA.md`) y las **[B]** de `cargo run --release --bin bench` (`results/BENCH.md`).

---

## 1. Qué es la teoría (resumen fiel)

1. **Espacio.** Vectores binarios de dimensión D (p. ej. 10⁶) con exactamente W bits a 1 (2 %): un *SDR* (Sparse Distributed Representation). Dos SDR al azar comparten ≈ W²/D bits (400), así que son casi ortogonales.
2. **Vocabulario.** Cada palabra arranca con un SDR aleatorio *mutable*.
3. **Entrenamiento: "sedimentación topológica", sin función de pérdida.** En una ventana de K palabras, el SDR de la palabra objetivo se fusiona por OR con el OR de su contexto. Después se adelgaza otra vez a W bits por **fatiga**: cada bit tiene una energía que baja cuando se enciende. Sobreviven los bits con más energía (los menos usados), lo que en teoría produce un efecto IDF. Se supone que así "perro" y "gato" migran a la misma zona (**gravedad semántica**).
4. **Orden (binding).** Cada palabra se liga a un vector de posición fijo con XOR (V⊕Pᵢ). La frase es el OR de los pares ligados, adelgazado. Según el paper, "Juan golpeó a Pedro" y "Pedro golpeó a Juan" quedan casi ortogonales.
5. **Memoria asociativa.** Se guarda el SDR de cada frase (clave). Repetir una frase "profundiza el surco" (contador de 8 bits).
6. **Inferencia.** El prompt se codifica igual. Se buscan las memorias con mayor popcount(AND) ("resonancia"). Se aplica XOR con P_{n+1} para desligar la siguiente palabra (**unbinding**). El resultado ruidoso se limpia comparándolo con el diccionario (*cleanup*). Para generar se perturba el estado con "deriva térmica" y se reabsorbe la palabra ganadora.
7. **Anexo A.** D se divide en W segmentos, con exactamente 1 bit activo por segmento. Los conflictos del OR se resuelven por energía local, y tras el XOR se "repara" cada segmento con 0 o 2 bits.
8. **Anexo B.** Estadística de falsos positivos: μ = 400, σ ≈ 20, umbral ≈ μ + 8σ = 560 para N = 10⁹ memorias.

En una frase: es **computación hiperdimensional / VSA** (Kanerva, Plate, Rachkovskij) con códigos dispersos, más una memoria asociativa por contenido, más un mecanismo hebbiano de thinning.

---

## 2. Errores en la teoría (`TRN_english.md`)

| # | Afirmación del paper | Qué pasa realmente | Evidencia |
|---|---|---|---|
| **T1** | V⊕P "ocupa una región totalmente distinta" de V (§4, Diseño 5) | Con SDRs dispersos, A⊕B = (A∪B) − (A∩B) y A∩B ≈ 0, así que **V⊕P ≈ V∪P**. El resultado conserva el 97,9 % de V y tiene 39.176 bits, **el doble de W**. Viola la "ley inmutable" de dispersión y no esconde nada. | [A2] |
| **T2** | "Juan golpeó a Pedro" y "Pedro golpeó a Juan" quedan casi ortogonales (§4) | Con la especificación literal se solapan en un **99,3 %** (azar: 2 %). Como XOR ≈ OR, la frase es la unión de todas las palabras y posiciones: el orden se pierde. | [A3] |
| **T3** | Unbinding con P_{n+1} + cleanup recupera la siguiente palabra (Inferencia, Fase 3) | Con la especificación literal se acierta un **24,8 %** contra un 20 % de azar entre las palabras de la frase: sabe *qué* palabras hay, no *cuál* va en cada posición. Además, el paper no define cómo se alinean las posiciones del prompt con las de una memoria más larga. | [A5] |
| **T4** | Anexo A: XOR entre códigos segmentados + "reparación" | El XOR deja 2 bits en el **98 %** de los segmentos, así que la reparación es la norma y no la excepción. Con una regla fija el binding **no es invertible**: el unbinding recupera solo un 49,8 % de V, y el código ligado se parece a V en un 48 % (debería ser un 2 %). | [A4] |
| **T5** | Conflictos de bundling resueltos por "energía local" (Anexo A) | No es una superposición: con energías iguales gana siempre el mismo operando (en `trn3.0` gana el primero), y el bundle de N elementos degenera en el primero. El desempate por energía tampoco está definido en el paper. | [A9], código de `trn3.0` |
| **T6** | Gravedad semántica emergente (Fases 2–4) | Es transitoria: el contraste misma/distinta categoría pasa de **3,74×** (100 ventanas) a **0,90×** (10.000 ventanas), y todo colapsa hacia los mismos bits. Causa: el mismo vector hace de identidad y de contexto. *Random Indexing* (Kanerva, Sahlgren) usa vectores índice fijos y vectores de contexto aparte. | [A6] |
| **T7** | Tokens mutables + memoria de claves (§2, §5) | Las claves guardadas se calculan con los SDR viejos. Cuando los tokens mutan, **las claves quedan obsoletas**. Por eso la TRN literal no memoriza ni los 4 patrones de XOR (50 %). | [B] XOR |
| **T8** | La fatiga borra solo los bits "genéricos" (Fase 3) | Los bits más fatigados de una palabra frecuente son **sus propios bits de identidad**, que se encienden cada vez que aparece. El mecanismo borra la identidad de las palabras frecuentes, no solo el ruido. | análisis + [A6] |
| **T9** | "El entrenamiento no optimiza ninguna pérdida / no corrige errores" | La Parte II introduce `train_with_feedback` ("si la predicción fue errónea, repetir"): eso **es** aprendizaje dirigido por error (tipo perceptrón). Contradicción interna. | `TRN_v2_corrected.md` §2.2 |
| **T10** | El índice invertido reduce la búsqueda a pocos candidatos (§5, Anexo A) | Con densidad del 2 %, cada lista contiene el 2 % de las memorias y una consulta toca W listas: **400·N lecturas**. La probabilidad de compartir al menos un bit es 1,000000. Sigue siendo O(N). | [A7] |
| **T11** | AND/POPCOUNT "en un ciclo de reloj sobre miles de bits"; FP16 "requiere decenas de ciclos" | SIMD procesa ≤ 512 bits por instrucción. Un AND+popcount de 10⁶ bits mide **3,9 µs**, es decir **~3.900 s de CPU por token** con N = 10⁹. Las GPUs hacen cientos de FMA FP16 por ciclo y núcleo; la comparación es retórica. | [A8] |
| **T12** | "La maldición de la dimensionalidad se invierte pasadas ~10.000 dimensiones" (Diseño 2) | No existe tal umbral. La separabilidad depende de W²/D y de N, que es exactamente lo que calcula el Anexo B. | — |
| **T13** | Almacenar "un contador de 8 bits en la coordenada del SDR" (Fase 5) | Un SDR de 10⁶ bits no es una coordenada; hace falta un hash, que no se especifica. Y la memoria **son parámetros**: 10⁹ memorias × 20.000 índices × 4 B = **80 TB**. | [A8] |
| **T14** | Anexo B: μ = 400, σ ≈ 20, Hamming = 39.200, umbral 560 | **Correcto.** Medido: μ = 400,1, σ = 19,7 (exacta 19,60), Hamming = 39.200. La cola hipergeométrica exacta es más pesada que la normal: hacen falta **566** bits, no 560 (el propio paper lo advierte). | [A1] |

**Lo que sí es correcto:** la aritmética del Anexo B, la idea de dividir el espacio en segmentos (Anexo A) y la idea general de cleanup memory (Plate 1995). El problema es que el *binding* elegido (XOR) no funciona con códigos dispersos.

---

## 3. Errores en el código y en los "resultados" de los repos

| # | Dónde | Error |
|---|---|---|
| **C1** | `trn-2.1` Parte II, `TRN_v2_corrected.md` | "XOR: TRN 100 % vs Transformer 47,5 %": el Transformer **no se entrena** (pesos aleatorios). Es un hombre de paja. Además, en XOR train = test (4 patrones): es memorización. Un Transformer entrenado saca 100 % [B]. |
| **C2** | `trn-1.0/src/main.rs:207-208` | IMDB 89 % / AG News 87 % están **escritos a mano** en el código. No se carga ningún dataset. |
| **C3** | `trn-1.0/src/main.rs` exp6 | El "escalado logarítmico" es la fórmula `75 + d/800` frente a `75 + d/500`: inventado. |
| **C4** | `trn-1.0/src/main.rs` exp2 | La "alineación de gradiente 0,999" es `1 − d/10⁶`: inventado. |
| **C5** | `trn-1.0` exp3, `trn-2.1@5fab5fc` exp3 | "Copy 100 %" = `predict().is_some()`, que es `Some` siempre que exista alguna memoria. "Invert" y "sort" son `acc×95` y `acc×90`. |
| **C6** | exp5 (ambas versiones) | "Composicional unseen 100 %" también es `is_some()`; el objetivo ("unknown") nunca se compara. |
| **C7** | `trn-1.0` exp7/exp8 | Las ablaciones llaman "accuracy" a la *confianza* de una predicción sobre una secuencia de entrenamiento. |
| **C8** | Exp 0/9, Part II §19.5 | "1.000 parámetros, 200 FLOPs": no cuenta la memoria asociativa, que crece con los datos. No es comparable. |
| **C9** | `RESULTS_SUMMARY.md` vs `TRN_english.md` | Uno dice "XOR = limitación fundamental (50 %)" y el otro "XOR 100 %". Ambos se apoyan en cifras de C2–C7. |
| **C10** | `trn-2.1/src/main.rs:85` (v3.1) | La exactitud de train de LogReg se imprime como `lin_ok_seen / 5.0` (aciertos/semillas), no como porcentaje. El "**7 %**" del paper es en realidad **100 %**. |
| **C11** | v3.1 Exp B | "maravilloso" **nunca aparece en el entrenamiento**: su embedding sigue siendo el aleatorio inicial (no recibe gradiente). El "pos 98 %" lo decide "bueno". Los cosenos (−0,207 frente a −0,257) son ambos negativos y no demuestran sinonimia. |
| **C12** | v3.1 Exp C | Con 12 palabras hay 72 entradas posibles y 160 muestras de entrenamiento: el test está casi seguro **dentro del train** (fuga). |
| **C13** | v3.1 | "Cero alucinación garantizada": es un softmax, que siempre devuelve una clase, también ante entradas fuera de distribución. Además v3.1 es una red con descenso de gradiente; ya no es la TRN de la teoría. |
| **C14** | `trn-2.1@5fab5fc` exp4 | Sentimiento: el test usa las mismas 4+4 palabras y los mismos 16 pares del entrenamiento. Es memorización. |
| **C15** | `trn3.0/experiments/*.rs` | Importan `trn_benchmark::trn::TRN` y `tiny_nn`, pero no existen ni ese crate ni `Cargo.toml`. **No compila**; sus cifras no se pueden reproducir. |
| **C16** | `trn3.0` honest/scan/diag | El test "XOR entrenado con 3 patrones, se reserva (1,1)" está mal planteado: con (0,0)→0, (0,1)→1, (1,0)→1 la función más simple consistente es OR, que predice (1,1)→1. Ningún aprendiz *debería* predecir 0, así que el test no mide generalización. |
| **C17** | `trn3.0/src/trn_theory.py` | (a) `xor_like` hace `(a^b) % 50`, que **no es biyectivo** (480 de 2.500 pares colisionan) [A4]. (b) `or_acc` con energías iguales elige siempre el primer operando. (c) `init_positions` **regenera todas las posiciones** al llegar una frase más larga, lo que invalida las memorias guardadas (líneas 118-119). (d) Los tokens mutan después de guardar las claves. (e) `get_seq` no existe e imprime "?". (f) `conf = ov/(ov+1)` no significa nada: con overlap 11, por debajo del azar (40), reporta conf 0,92. Lo que sí reproduje: "overlap cruzado 281, consigo misma 2000". |

---

## 4. Correcciones implementadas (en `src/`)

| versión | qué cambia | por qué |
|---|---|---|
| **TRN-literal** | La especificación tal cual: XOR disperso, OR, thinning por fatiga, tokens mutables, 1-NN por popcount(AND). | Para medir la teoría original sin ayudarla. |
| **TRN-v3** (corregida) | Códigos segmentados del Anexo A. **Binding = suma modular del índice dentro del segmento**: biyectivo, conserva 1 bit por segmento y el unbinding es exacto (100/100 [A4]). Bundling por **mayoría** por segmento. Memoria k-NN por resonancia. Tokens con códigos fijos (índice) | Arregla T1–T5 y T7 (códigos de bloque dispersos: Laiho et al. 2015; Frady, Kleyko y Sommer 2021). |
| **TRN-v4** | La "memoria de surcos" (§5) como tabla de **contadores enteros** [segmento][índice][clase]. Entrenamiento por **refuerzo con margen**: si la resonancia de la clase correcta no supera a la rival más fuerte por un margen, +1 a la correcta y −1 a la rival. Sin gradientes y sin floats. Rasgos genéricos: token⊛Pᵢ, token⊛R(distancia al final), n-gramas ligados (libres o anclados al final), pares (conjunciones ⇒ no linealidad). | Hace explícito el `train_with_feedback` de la Parte II (T9). La sedimentación pura (conteo) daba 52 % en copy porque el sesgo de frecuencia de clase domina; con margen se llega al 99,5 %. |
| **TRN-v4 + sonda de inducción** | Rasgo genérico basado en la Fase 3 del paper: para cada bigrama previo (tᵢ ⊛ ρtᵢ₊₁), ρ⁻¹(bigrama ⊘ t_último). Si tᵢ = t_último, el rasgo es exactamente tᵢ₊₁ ("qué siguió antes al último token"). Se superpone como multiconjunto (la memoria es lineal: sumar rasgos es un bundling sin pérdida). | Es el análogo TRN de un *induction head*. Con bundle WTA daba 34 % en recall; como multiconjunto, 98 %. |
| ⚠️ **v4 descartada como "TRN"** | El refuerzo con margen es **matemáticamente un perceptrón** (Rosenblatt, 1958), una red neuronal de una capa. Contradice el propósito de la teoría. | Se mantiene solo como referencia. |
| **TRN-v5 (sin neuronas)** | **Entrenar = guardar**: cada ejemplo incrementa una sola vez sus celdas (surcos). Sin corrección de error. Lectura elegida por validación: **fatiga informacional** (peso de celda = 1 − H(clase)/ln C; las celdas compartidas por todas las clases pesan 0) o **backoff del surco más puro** (count-min del rasgo completo + cota de Wilson). | La sedimentación cruda daba 52 % en copy por el sesgo de frecuencia. Normalizar + fatiga: 100 %. L=1024 evita la saturación del count-min (sentimiento N=2048: 95,5 → 100 %). |
| **TRN-H (hipótesis estructurales)** | *Cristalización algebraica* (códigos resueltos como Sudoku: código(a)+código(b)=código(c)), *puntero* (salida j = entrada k) y *orden cristalizado* (orden total deducido de las salidas). Se verifican contra el train y se **rechazan** con datos que no encajan (tests de control). | Son sesgos inductivos fuertes, no memoria. Se reportan aparte (columna v5+H). |
| **Contadores de 4 bits** | Saturante, Morris e híbrido "mini-float" (exacto hasta 5, Morris base 2 por encima; insesgado). | Entrenar a 4 bits: memoria 8 veces menor, pérdida nula salvo con muchos datos y proporciones finas (−4 a −8 puntos). |

Todas las opciones de rasgos y márgenes se eligen **por validación**, igual que la tasa de aprendizaje y el tamaño del Transformer.

---

## 5. Resultados experimentales (finales)

Tabla completa en `results/BENCH.md` y discusión en `PAPER.md`. Exactitud en test (3 semillas, configuración elegida por validación):

- **TRN-literal** (la teoría tal cual): al nivel del azar en todo; falla incluso XOR (50 %).
- **TRN-v5+H frente a Transformer entrenado**: gana en 8 casos, empata en 13 y pierde en 1 (sentimiento N=512: 94,5 frente a 98,6).
  - Gana en recall con 128–2048 ejemplos (99,5–100 frente a 20–35), en sentimiento con 32–128, y en sort con 32–128 y la suma modular gracias a las hipótesis.
  - Empata en XOR, copy, reverse, recall con N=8192, sort con N≥512 y sentimiento con N=2048.
- **TRN-v5 de memoria pura** (sin hipótesis): pierde sort y la suma modular frente al Transformer.
- **Coste**: la TRN entrena entre 10³ y 10⁵ veces más rápido. Su memoria no siempre es menor en número de contadores, pero a 4 bits sí lo es en bytes.

**Lectura honesta:** la TRN corregida es una memoria asociativa barata y excelente con pocos datos. No es un sustituto general de los Transformers. Las victorias en sort y en la suma modular vienen de hipótesis estructurales, no de memoria.

---

## 6. Lenguaje real: Tiny Shakespeare (añadido en v5.1)

Detalle en `PAPER.md` §7. Test = último 10 % del texto, el mismo tramo que usa nanoGPT como validación.

- **TRN-LM** = memoria de contextos (claves = SDRs ligados, que equivalen exactamente a una tabla de n-gramas) + Kneser-Ney + sonda de inducción (caché). Entrenar = contar.
- **TRN-LM jerárquica** = expertos de caracteres(8), palabras y línea, más inducción {2, 4, 6, 10} con ventana de 4000. Se mezclan de forma bayesiana con *fixed share* por selector de contexto; los pesos son probabilidades posteriores, sin gradiente. La estructura se eligió por val entre 120.
- **Resultados en test (bpc):**
  - TRN jerárquica: 2,1231 (4 bits híbrido: 2,1390);
  - TRN simple: 2,19–2,23;
  - Transformer A (816 k parámetros, 4.022 s × 16 hilos): 2,4404;
  - Transformer B (2,7 M parámetros, 5.403 s × 16 hilos): 2,5480;
  - nanoGPT en GPU (referencia externa): ≈ 2,120.
- **Curva de datos (test bpc, TRN jerárquica frente a Transformer A):**
  - 10 %: 2,419 frente a 3,200;
  - 30 %: 2,257 frente a 2,844;
  - 100 %: 2,123 frente a 2,440.

  La ventaja crece con menos datos.
- **Errores encontrados y corregidos durante el experimento:**
  - Los expertos "dormidos" (inducción sin coincidencia) ganaban peso de forma espuria en la mezcla. Se corrigió actualizándolos con la probabilidad de la mezcla; val pasó de 2,194 a 2,086.
  - Congelar una instantánea de los pesos era frágil; ahora se congela su promedio temporal.
  - El tramo de test es intrínsecamente más difícil para los n-gramas que val (caracteres(6): 2,232 en val y 2,419 en test). Se diagnosticó con `examples/lmdiag.rs`; no es un error.
- **Lectura honesta:** es la familia clásica n-gramas + caché + mezcla de contextos (PPM, PAQ). A gran escala no hay evidencia a su favor, y su memoria crece con los datos.

---

## 7. Duelo en GPU y similitud (añadido en v5.2)

- **Error propio corregido.** En v5.1 se afirmó que el Transformer perdía "porque está limitado por el cómputo de una CPU". **Era falso.**
  - Se reimplementó el "baby GPT" de nanoGPT en PyTorch (10,8 M de parámetros) y se entrenó en una GTX 1650.
  - Llega a val 2,199, casi lo mismo que el Transformer A de CPU (2,208), y sobreajusta desde la iteración 1.500.
  - Su test es 2,482, frente a 2,123 de la TRN.
  - El límite es la cantidad de datos.
- **De dónde sale el ≈ 2,12 de nanoGPT.** nanoGPT entrena con [0, 90 %), que incluye nuestro tramo de val, de las mismas obras que test, y elige su checkpoint sobre test.
  - Replicado en la GPU local: 2,108. La implementación es correcta.
  - La TRN con esos mismos datos de entrenamiento obtiene **2,030 sin mirar test** (`examples/lmnano.rs`).
- **Similitud por resonancia (`src/sim.rs`).**
  - Errores encontrados y corregidos durante el experimento:
    - con PPMI y argmax por segmento, solo el 12–24 % de los vecinos coincidía con el coseno exacto. Con *weighted MinHash* coincide el 47 % (`examples/simdiag.rs`);
    - el centroide de cristalización necesitaba ≈ 1 GB de votos; se sustituyó por un búfer por segmento.
  - Resultado:
    - las clases cristalizadas tienen sentido (modales, preposiciones, posesivos, personajes) y superan a un control aleatorio con los mismos tamaños;
    - pero no mejoran la TRN-LM en test: 2,1282 frente a 2,1231 de la base con el 100 % de los datos, y 2,4669 frente a 2,4625 con el 10 %.
  - **Resultado negativo.**
