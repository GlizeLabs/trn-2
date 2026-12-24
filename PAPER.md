# Topological Resonance Networks v5: especificación corregida y validación honesta

**Glize Labs** · diciembre de 2026 · versión 5.4
Reconstrucción, auditoría y experimentos en Rust puro: este repositorio (`trn-2`).

---

## Resumen

La especificación TRN original (v1–v3) proponía sustituir el aprendizaje por gradiente por operaciones binarias sobre representaciones dispersas: XOR para ligar, OR para agrupar, thinning por fatiga y memoria asociativa. La auditoría numérica de este trabajo muestra que su mecanismo central **no funciona tal como estaba escrito**:

- el XOR entre SDRs dispersos se comporta como un OR (conserva el 97,9 % del operando);
- "Juan golpeó a Pedro" y "Pedro golpeó a Juan" producen códigos con un **99,3 %** de solapamiento;
- el binding segmentado con "reparación" no es invertible;
- la gravedad semántica colapsa: el contraste entre categorías pasa de 3,74× a 0,90×.

Además, los resultados publicados en versiones anteriores (v2.1, v3.1) se apoyaban en un Transformer **sin entrenar** y en **cifras escritas a mano en el código**.

Presentamos la **TRN v5**, que corrige la teoría sin convertirla en una red neuronal:

- **binding por suma modular** dentro de cada segmento (códigos de bloque dispersos);
- **memoria de surcos de una sola pasada**: entrenar es contar, sin corrección de error;
- lectura por **fatiga informacional** o por el **surco más puro** (backoff);
- una **sonda de inducción** construida solo con unbinding;
- **hipótesis estructurales verificables**: cristalización algebraica, puntero y orden cristalizado, que se rechazan solas cuando los datos no encajan.

Frente a un Transformer **entrenado de verdad** (AdamW, búsqueda de hiperparámetros por validación, 3 semillas), en 7 tareas simples y hasta 4 tamaños de datos, la TRN-v5+H **gana en 8 de 22 casos, empata en 13 y pierde en 1**. Entrena entre 10³ y 10⁵ veces más rápido y admite **entrenamiento con contadores de 4 bits** con pérdida nula o pequeña. Las victorias se concentran en **pocos datos** y en **memoria asociativa**. Las de sort y suma modular se deben a hipótesis estructurales, que son sesgos inductivos fuertes y no memoria (§6).

**En texto real** (Tiny Shakespeare, §7), una TRN-LM jerárquica sin neuronas (memorias de contexto + Kneser-Ney + inducción por unbinding + mezcla bayesiana) obtiene **2,123 bpc en test** con 8,6 s de ajuste en 1 hilo, o **2,139 bpc con contadores de 4 bits**.

**Duelo en GPU (§7.7).** El Transformer "baby GPT" de nanoGPT (10,8 M de parámetros), reimplementado en PyTorch y entrenado 71 min en una GTX 1650, queda en **2,482 bpc** con el mismo protocolo: selección por val y test evaluado una vez. Con el protocolo de nanoGPT (train = primer 90 % y checkpoint elegido sobre test) reproduce la cifra publicada: 2,108 bpc frente a ≈ 2,120. Con esos mismos datos de entrenamiento y sin mirar test, **la TRN obtiene 2,030 bpc**.

En GPU el Transformer no está limitado por el cómputo: sobreajusta desde la iteración 1.500. Lo que le limita es la cantidad de datos.

La TRN-LM es, sin eufemismos, un modelo de n-gramas con caché y mezcla: competitivo a esta escala, sin evidencia de que escale como un Transformer.

**Escala (§8).** En enwik8 (90 MB de train), la mejor TRN obtiene 1,561 bpc en test, y la tendencia del Transformer en GPU (1,40 en val y bajando) indica que **pierde por ~0,15–0,2 bpc**. La corrida del Transformer se cortó antes de su evaluación en test.

**Composición (§10).** Con lectura por resonancia, la TRN responde relaciones de 2 y 3 pasos que nunca almacenó, con un 100 % hasta 100.000 entidades. Lo consigue por construcción algebraica.

**Similitud entre palabras (§7.8).** Las clases de palabras cristalizadas por resonancia de SDRs distribucionales capturan categorías reales: modales, preposiciones, posesivos y nombres de personaje. Superan siempre a un control aleatorio con los mismos tamaños de clase, pero **no mejoran la TRN-LM en test**. Es un resultado negativo.

---

## 1. Qué estaba mal en la TRN v1–v3

El detalle con evidencia está en `NOTAS.md` y `results/AUDITORIA.md`. En resumen:

| problema | consecuencia medida |
|---|---|
| XOR disperso ≈ OR | V⊕P conserva el 97,9 % de V y duplica la densidad (39.176 bits en lugar de 20.000) |
| el orden no se codifica | frases invertidas: 99,3 % de solapamiento |
| unbinding + cleanup | 24,8 % de aciertos (azar = 20 %) |
| XOR segmentado + reparación | no invertible: recupera el 49,8 % de V |
| mismo vector como identidad y como contexto | colapso semántico (3,74× → 0,90×) |
| tokens mutables frente a claves guardadas | claves obsoletas: la TRN literal falla incluso en XOR (50 %) |
| índice invertido al 2 % de densidad | sigue siendo O(N): 400·N lecturas por consulta |
| "1 ciclo de reloj por AND/POPCOUNT" | 3,9 µs por comparación de 10⁶ bits ⇒ ~3.900 s por token con N = 10⁹ |
| Anexo B | **correcto** (μ = 400, σ = 19,6); el umbral exacto es 566, no 560 |

---

## 2. Especificación TRN v5

### 2.1 Espacio y álgebra

- **SDR segmentado.** W segmentos de tamaño L (D = W·L) con exactamente un índice activo por segmento. Un SDR es un vector de W enteros en [0, L).
- **Binding** `a ⊛ b`: suma modular por segmento, `(aₛ + bₛ) mod L`. Es biyectivo, así que el **unbinding** `a ⊘ b` (resta modular) es **exacto**. Conserva "un bit por segmento" por construcción y el resultado no se parece a los operandos (≈ W/L coincidencias por azar).
- **Permutación** ρᵏ: rotación de segmentos. Marca rol u orden ("siguiente").
- **Resonancia**: número de segmentos coincidentes, equivalente a popcount(AND) sobre la expansión one-hot.
- **Bundling**: por mayoría por segmento cuando hace falta un único SDR. En la memoria se suma como **multiconjunto** (conteos), sin pérdida.
- **Códigos fijos.** Los tokens y posiciones tienen SDRs fijos, generados por hash. Ya no mutan, lo que elimina las claves obsoletas.

### 2.2 Rasgos topológicos de una secuencia

Todos se construyen solo con ⊛, ⊘ y ρ:

| rasgo | definición | captura |
|---|---|---|
| posición | tᵢ ⊛ Pᵢ | qué hay en cada posición |
| posición desde el final | tᵢ ⊛ R_{n−1−i} | anclaje al final |
| n-grama | tᵢ ⊛ ρtᵢ₊₁ ⊛ ρ²tᵢ₊₂ (opcionalmente ⊛ R_fin) | orden local, negación |
| par | (tᵢ⊛Pᵢ) ⊛ ρ(tⱼ⊛Pⱼ) | conjunciones (XOR, no linealidad) |
| **sonda de inducción** | ρ⁻¹((tᵢ ⊛ ρtᵢ₊₁) ⊘ t_último) para cada i | si tᵢ = t_último, el rasgo **es exactamente** tᵢ₊₁: "qué siguió antes a esto" |

La sonda de inducción es la Fase 3 del paper original (unbinding + cleanup) bien hecha: un análogo discreto de los *induction heads* de los Transformers.

### 2.3 Memoria de surcos (entrenamiento)

Una tabla de contadores `[segmento][índice][clase]` por cada posición de salida. **Entrenar = guardar.** Cada ejemplo incrementa **una vez** las celdas que activan sus rasgos, en la fila de su clase. No hay pesos ajustados por error, gradientes ni varias pasadas.

### 2.4 Lectura (inferencia)

Se elige entre dos modos por validación:

1. **Fatiga informacional.** Para cada celda se calcula la distribución de clases qₖ ∝ (conteoₖ + α)/(Nₖ + αL), corregida por frecuencia de clase y suavizada. Su peso es w = (1 − H(q)/ln C)^γ. Una celda que todas las clases activan por igual está **fatigada** (w = 0); una exclusiva de una clase pesa 1. Puntuación: Σ w·(qₖ − 1/C). Es el efecto IDF que buscaba la Fase 3 original, como estadística de la celda en lugar de thinning destructivo.
2. **El surco más puro decide (backoff).** Se estima la cuenta de cada rasgo **completo** con un count-min sobre sus W celdas. Decide el rasgo cuya clase dominante tiene la mayor cota inferior de Wilson. Es el análogo del backoff de los modelos de n-gramas.

### 2.5 Hipótesis estructurales (TRN-H)

Son hipótesis discretas que **se verifican contra todo el conjunto de entrenamiento** y se **rechazan** si algún ejemplo las contradice. Si varias soluciones discrepan, la TRN **se abstiene**.

- **Cristalización algebraica.** Si el binding es suma modular, una tarea de dos operandos que sea un grupo cíclico cumple código(a) + código(b) = código(c). Los códigos se **resuelven** por propagación de restricciones y búsqueda con vuelta atrás, como un Sudoku. Con etiquetas aleatorias la hipótesis se rechaza (test de control).
- **Puntero.** "La salida j es una copia de la entrada k". Es una atención discreta.
- **Orden cristalizado.** Deduce de las salidas un orden total entre símbolos (clausura transitiva, sin ciclos) y ordena. Se rechaza si alguna salida no es una permutación de su entrada.

La **TRN-v5+H** elige por validación entre la memoria de surcos y las hipótesis aplicables.

### 2.6 Contadores de 4 bits

Como entrenar es contar, la memoria admite contadores de pocos bits:

- **saturante** (0–15);
- **Morris** (exponente de 4 bits, incremento con probabilidad 2⁻ᵉ);
- **híbrido "mini-float"**: exacto hasta `lin` y Morris en base 2^shift por encima. Es insesgado (comprobado en test).

### 2.7 Qué se eliminó de v1–v3

El XOR disperso como binding, el OR + thinning por fatiga, la mutación de los SDR de tokens, la resolución de conflictos por "energía local" y la reparación de segmentos.

---

## 3. Protocolo experimental

- **Tareas** (`src/tasks.rs`):
  - XOR (4 patrones);
  - copy / reverse / sort (longitud 8, vocabulario 10);
  - sentimiento sintético con negación y "pero" (la etiqueta depende de la última cláusula);
  - recall asociativo en contexto (4 pares clave→valor y una consulta);
  - suma modular p = 23 con el 50 % de los pares para entrenar.
- **Divisiones**: train / val (200) / test (1000) con entradas **disjuntas**, verificado por código. En XOR train = test por definición.
- **Selección**: cada modelo elige su configuración **solo por exactitud en validación**. Test se evalúa una vez. Se usan 3 semillas.
- **Transformer**: pre-LN, 2 capas, 4 cabezas, d ∈ {32, 64}, AdamW con warmup y coseno, early stopping. Configuraciones: lr ∈ {1e-3, 3e-3}, wd ∈ {0,01, 0,1}; wd ∈ {0,1, 1} y 10.000 pasos en la suma modular, para permitir *grokking*; hasta 10.000 pasos y paciencia de 4.000 en recall. Su autograd está verificado por gradient-check, operación a operación y del modelo completo.
- **Sin cifras escritas a mano**: todo sale de `cargo run --release --bin bench` (CSV crudo en `results/`).

---

## 4. Resultados

Exactitud por token en test (%), media de 3 semillas. **Negrita** = gana la TRN por más de 1 punto.

| tarea | N | TRN-literal (v1–v3) | TRN-v3 corregida (k-NN) | TRN-v5 (memoria pura) | TRN-v5+H | TRN-v4 (perceptrón) | Transformer |
|---|---|---|---|---|---|---|---|
| XOR | 4 | 50,0 | 100 | 100 | 100 | 100 | 100 |
| copy | 32 | 10,2 | 42,9 | 89,7 | 100 | 69,7 | 100 |
| copy | 128 / 512 / 2048 | 10,0 / 9,9 / 10,2 | 57,7 / 69,3 / 79,4 | 100 | 100 | 100 | 100 |
| reverse | 32 | 10,2 | 42,9 | 89,7 | 100 | 69,7 | 99,4 |
| reverse | 128 / 512 / 2048 | ≈10 | 57,7 / 69,3 / 79,4 | 100 | 100 | 100 | 99,9 / 100 / 100 |
| sort | 32 | 25,5 | 40,1 | 42,0 | **100** | 43,4 | 49,0 |
| sort | 128 | 25,8 | 44,6 | 51,2 | **100** | 56,3 | 67,1 |
| sort | 512 | 22,6 | 49,7 | 61,8 | 100 | 78,3 | 99,6 |
| sort | 2048 | 26,6 | 52,9 | 68,3 | 100 | 97,4 | 99,9 |
| sentimiento | 32 | 50,9 | **56,2** | **54,8** | **54,8** | 54,4 | 51,0 |
| sentimiento | 128 | 49,6 | **70,3** | **69,7** | **69,7** | 68,3 | 57,2 |
| sentimiento | 512 | 50,7 | 78,4 | 94,5 | 94,5 | 85,9 | **98,6** |
| sentimiento | 2048 | 50,8 | 92,3 | 99,8 | 99,8 | 99,6 | 100 |
| recall | 128 | 5,4 | 28,3 | **99,5** | **99,5** | 72,1 | 20,5 |
| recall | 512 | 5,8 | 38,1 | **100** | **100** | 98,3 | 27,8 |
| recall | 2048 | 6,0 | 47,6 | **99,8** | **99,8** | 99,9 | 35,1 |
| recall | 8192 | 6,3 | 57,2 | 100 | 100 | 100 | 99,5 |
| suma modular (pares no vistos) | 265 | 1,0 | 0,0 | 0,0 | **100** | 0,0 | 19,7 ± 27 |

Desviaciones típicas por celda en `results/BENCH.md`. La TRN-literal queda al nivel del azar en todas las tareas salvo XOR, e incluso ahí falla (50 %). El Transformer en la suma modular varía mucho entre semillas (19,7 ± 27): solo en algunas semillas empieza el *grokking* dentro de los 10.000 pasos.

**Coste** (configuración elegida, CPU, 1 hilo por modelo):

| | entrenamiento | inferencia | memoria |
|---|---|---|---|
| Transformer | 1,5 – 1.492 s | 0,3 – 2,6 ms/ejemplo | 18–71 k parámetros f64 (145–570 KB) |
| TRN-v5 | ≤ 0,8 s | 0,04 – 5,4 ms/ejemplo | 1,2 k – 1,8 M contadores ≠ 0 (a 4 bits: 0,6 KB – 0,9 MB) |
| TRN-H (hipótesis) | ≤ 0,001 s | ≤ 0,001 ms/ejemplo | ≈ 0 |

---

## 5. Entrenamiento en 4 bits

`cargo run --release --example quant4`. Exactitud en test con lectura elegida por validación:

| tarea | 32 bits | saturante 4b | Morris 4b | **híbrido 4b (lin=5, base 2)** |
|---|---|---|---|---|
| copy N=32 | 89,6 | 89,6 | 80,7 | 89,6 |
| copy N=128 | 100 | 100 | 100 | 100 |
| sentimiento N=512 | 89,8 | 89,8 | 78,0 | 89,1 |
| sentimiento N=2048 | 95,5 (96,6 en otro split) | 88,9 | 79,7 | 91,4 (88,1 en el otro split) |
| recall N=512 / 8192 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| sort N=2048 | 62,4 | 19,8 | 62,4 | 62,4 |

(L=256 en esta prueba.) Con 4 bits la memoria es **8 veces menor**. La pérdida es nula salvo cuando la tarea depende de proporciones finas entre clases con muchos datos (sentimiento N=2048: entre −4 y −8 puntos según el split).

---

## 6. Discusión honesta

**Dónde gana la TRN y por qué.**

1. **Memoria asociativa en contexto.** La sonda de inducción resuelve el recall desde 128 ejemplos; el Transformer necesita 8.192 para formar sus *induction heads*. La razón es estructural: el unbinding es una operación exacta del álgebra; el Transformer tiene que descubrirla.
2. **Pocos datos.** Contar o recordar no sobreajusta como optimizar. Con 32–128 ejemplos, tanto la v5 como la v3 corregida (k-NN, también sin neuronas) superan al Transformer en sentimiento.
3. **Coste de entrenamiento**: 10³–10⁵ veces menor, y viable con contadores de 4 bits.

**Qué NO demuestran estos resultados.**

- **Las victorias en sort y suma modular vienen de hipótesis estructurales**, no de la memoria. Funcionan porque los datos *son* un orden total y un grupo cíclico. En datos que no lo son, se rechazan (está comprobado) y no aportan nada. Son sesgos inductivos fuertes, análogos a dar al modelo un "programa" candidato. La memoria pura (TRN-v5) **pierde** sort y la suma modular.
- El Transformer aún gana en **sentimiento con N=512**, y empata o gana en copy/reverse/sort cuando hay datos suficientes. Con datos abundantes, el aprendizaje de representaciones sigue siendo superior.
- La memoria de la TRN **crece con los datos**. No comprime como una red: a escala de corpus grandes el coste de memoria vuelve a ser el problema (§1, A8).
- Son **tareas de juguete** y un Transformer pequeño entrenado en CPU. El texto real se trata en §7, a pequeña escala; no se afirma nada sobre lenguaje natural a gran escala.
- La TRN probó muchas más configuraciones que el Transformer: 24 memorias × 6 modos de lectura más las hipótesis, frente a 4–6 configuraciones del Transformer (entrenar la TRN cuesta milisegundos). La selección es solo por validación, así que no hay fuga, pero el presupuesto de búsqueda no es idéntico.

**Conclusión.** La TRN corregida es una **memoria asociativa dispersa** sólida y extremadamente barata de entrenar, con un álgebra que sí funciona (binding modular) y un mecanismo de inducción exacto. No es un sustituto general de los Transformers. Su lugar natural es el aprendizaje con pocos datos, la memoria asociativa y el hardware mínimo (4 bits, sin coma flotante).

---

## 7. Lenguaje real: Tiny Shakespeare (modelado de caracteres)

Las tareas de §4 son juguetes. Aquí la TRN se enfrenta a texto real: predecir el siguiente carácter de las obras de Shakespeare.

**Datos.** `tinyshakespeare.txt` (1.115.394 caracteres, vocabulario 65, sha256 `86c4e6aa…565ed`).
- train = [0, 953.661) (85,5 %);
- val = [953.661, 1.003.854) (4,5 %), solo para elegir configuración;
- **test = [1.003.854, 1.115.394)**, el último 10 %. Es exactamente el mismo tramo que nanoGPT usa como validación (`data[int(n*0.9):]`).

**Métrica.** Bits por carácter (bpc) en test, evaluado una sola vez. Menos es mejor.

### 7.1 TRN-LM: la memoria de surcos aplicada a texto

- **Claves de contexto.** La clave de un contexto es el SDR segmentado del n-grama anclado al final, c₁ ⊛ ρc₂ ⊛ … ⊛ ρⁿ⁻¹cₙ ⊛ Rₙ, direccionado por hash de sus segmentos. Como el SDR es inyectivo (salvo probabilidad despreciable), **esto es exactamente una tabla de n-gramas**. Lo decimos sin rodeos.
- **Probabilidades.** Kneser-Ney interpolado, simple o modificado (Chen y Goodman), con cuentas de continuación en los órdenes bajos. **Entrenar = contar en una pasada.**
- **Sonda de inducción.** Es el unbinding de §2.2 aplicado al propio texto: qué siguió antes al sufijo actual dentro de una ventana reciente. Equivale a una caché.

### 7.2 TRN-LM jerárquica (la "estructura superior")

Para darle a la TRN una estructura comparable a la profundidad de un Transformer, se usan varias memorias (expertos). Cada una es una cadena de contextos anidados con KN modificado:

| experto | contextos (de general a específico) |
|---|---|
| caracteres(k) | sufijos de longitud 0…k |
| palabras | prefijo de la palabra actual → + palabra anterior → + las dos anteriores |
| línea | columna (agrupada) → + último carácter → + dos últimos |
| salto | c₋₂ → c₋₃c₋₂ → c₋₄c₋₃c₋₂ (ignora c₋₁) |
| inducción(m) | qué siguió al sufijo de longitud m ∈ {2, 4, 6, 10} en las últimas `ventana` posiciones |

**Mezcla bayesiana con *fixed share*.**
- Regla: w ← w·pᵢ(x), luego (1−α)·w + α/N.
- Hay un juego de pesos por **selector**: 8 selectores, formados por la clase del último carácter (salto de línea, espacio, letra u otro) por si el contexto largo de caracteres fue visto o no.
- Los expertos que no opinan (inducción sin coincidencia) se actualizan con la probabilidad de la mezcla, de modo que su peso relativo no cambia por callar (*sleeping experts*).
- Los pesos son probabilidades posteriores, **no hay gradiente**.
- Se aprenden recorriendo val de forma secuencial: primero se predice y después se actualiza. Para test se **congelan** en su promedio temporal.

**Búsqueda de estructura por val.** 120 estructuras: k ∈ {5, 6, 8} × memorias auxiliares × inducción × ventana × α. Gana **caracteres(8) + palabras + línea + inducción {2, 4, 6, 10}, ventana 4000, α = 0,02**.

Ablación en **val** (es decir, en los datos de selección; caracteres(5), ventana 4000, α = 0,02):

| estructura | val bpc |
|---|---|
| caracteres | 2,2394 |
| caracteres + palabras + línea | 2,1991 |
| caracteres + inducción | 2,1337 |
| + palabras | 2,1063 |
| + palabras + línea | **2,0909** |
| + palabras + línea + salto | 2,0957 (el salto no aporta) |

### 7.3 Transformer

- Mismo autograd verificado que en §3: pre-LN, causal y 4 cabezas.
- AdamW con lr 1e-3, batch 32, wd 0,1, warmup 200 y coseno ajustado al presupuesto.
- Entrenamiento con paralelismo de datos en **16 hilos**.
- Se guardan instantáneas de los pesos 12 veces durante el entrenamiento y se elige la mejor por val, lo que equivale a early stopping. No se usa dropout.

Configuraciones:

| | d | capas | contexto | parámetros | presupuesto | pasos |
|---|---|---|---|---|---|---|
| **A** | 128 | 4 | 64 | 816.193 | 4.500 s | 10.367 |
| **B** | 192 | 6 | 128 | 2.714.561 | 5.400 s | 1.699 |

**Control de la implementación.** El README de nanoGPT describe una configuración para CPU casi igual a A (d=128, 4 capas, contexto 64, 2.000 iteraciones) y reporta una pérdida de 1,88 (en nats, 2,71 bpc). Nuestro A llega a 2,21 bpc en val y 2,44 en test. Por tanto, nuestro Transformer no está roto.

*Corrección (v5.2):* en v5.1 se añadía aquí que el Transformer "está limitado por el cómputo de una CPU". **Era falso.** En GPU, un modelo 13 veces mayor llega a val 2,199, prácticamente lo mismo que A (2,208), y después sobreajusta (§7.7).

### 7.4 Resultados en test

| modelo | test bpc | exactitud top-1 | coste de entrenamiento |
|---|---|---|---|
| TRN-LM simple: orden 5, KN + inducción | 2,2335 | 52,8 % | 4,8 s · 1 hilo |
| TRN-LM simple: orden 6, KN modificado + inducción | 2,1870 | 53,7 % | 6,9 s · 1 hilo |
| **TRN-LM jerárquica, 32 bits** | **2,1231** (2,1199 con pesos online) | **57,5 %** | ajuste final 8,6 s; con la búsqueda de estructura, 1.169 s · 1 hilo |
| TRN-LM jerárquica, **4 bits** híbrido | 2,1390 | 57,0 % | ídem |
| TRN-LM jerárquica, 4 bits saturante | 2,1665 | 56,0 % | ídem |
| Transformer A (816 k parámetros) | 2,4404 | 52,5 % | 4.022 s · 16 hilos ≈ 17,9 CPU·h |
| Transformer B (2,7 M parámetros) | 2,5480 | 49,7 % | 5.403 s · 16 hilos ≈ 24 CPU·h |
| Transformer GPU "baby GPT" (10,8 M parámetros, PyTorch, §7.7) | 2,4821 | 53,6 % | 4.273 s · GTX 1650 |

**Curvas de val.** Ninguno de los dos Transformers alcanzó en val a la TRN-LM dentro de su presupuesto:
- A bajó de 2,70 a 2,208 bpc, todavía mejorando lentamente;
- B, más grande, solo pudo dar 1.699 pasos y quedó en 2,336: con este cómputo, más grande es peor;
- la TRN jerárquica tiene val 2,0861.

Logs: `results/LM_d128.md`, `results/LM_d192.md`, `results/lmmix_full.log` y `results/lmq.log`.

**Tiempo "equivalente".** Se ofreció a la TRN el mismo presupuesto que al Transformer. Usó 1.169 s de un hilo (≈ 0,3 CPU·h), casi todo en la búsqueda de estructura, porque contar converge en una pasada y repetirla no mejora nada. Comparado con el Transformer A: **≈ 55 veces menos cómputo con la búsqueda incluida y ≈ 7.500 veces menos en el ajuste final**.

**Inferencia.** TRN jerárquica: 102 µs por carácter con 1 hilo. Transformer A: ≈ 1,5 ms por carácter·hilo, medido con ventanas solapadas.

**Contadores de 4 bits** (`examples/lmq.rs`). El contador híbrido pierde 0,016 bpc y el saturante 0,043. Los 3.528.482 contadores pasan de 14,1 MB a 1,8 MB.

### 7.5 Curva de datos

Se entrena con el primer 10 %, 30 % o 100 % del tramo de train; val y test no cambian. El Transformer tiene la configuración A con 1.200 s en las fracciones parciales.

| fracción de train | caracteres | TRN jerárquica (test bpc) | TRN-LM simple (test bpc) | Transformer A (test bpc) |
|---|---|---|---|---|
| 10 % | 95.366 | 2,4192 | 2,5552 | 3,2004 (sobreajusta: val mínimo 3,039 en el paso 1.200 de 2.889) |
| 30 % | 286.098 | 2,2569 | 2,3715 | 2,8437 (val se estanca en 2,714) |
| 100 % | 953.661 | 2,1231 | 2,1870 | 2,4404 (4.022 s) |

La ventaja de la TRN **crece cuando hay menos datos**: es de 0,32 bpc con el 100 %, 0,59 con el 30 % y 0,78 con el 10 %. Es el mismo patrón de las tareas de juguete: contar no sobreajusta, mientras que optimizar sí. Con el 10 % de los datos, el Transformer (que no usa dropout) empeora en val a partir del paso 1.200 (de 2.889); el early stopping por val lo deja en 3,039. Nota: el Transformer tuvo 1.200 s en las fracciones parciales y 4.022 s con el 100 %.

Logs: `results/lmmix_frac10.log`, `results/lmmix_frac30.log`, `results/LM_frac10.md` y `results/LM_frac30.md`.

### 7.6 Muestras

Temperatura 0,8, prompt "ROMEO:", modelos simples de `results/LM_d128.md`:

```
TRN-LM:      I know how he had been so far a crowns with usurp the wrong, forgive young and crave at he hath been man…
Transformer: I have brought the regior of dagger wretched myself! / Third Messenger: So many fools as children as he sea…
```

Ambos producen el formato de la obra (nombres de personaje y versos) con sintaxis local verosímil y sin coherencia global. En la escala de este experimento no hay diferencia cualitativa clara.

### 7.7 Duelo en GPU (PyTorch) y el protocolo de nanoGPT

Para descartar que el Transformer perdiera por falta de cómputo, se reimplementó el "baby GPT" de nanoGPT en PyTorch (`baselines/gpt_torch.py`, implementación propia) y se entrenó en la GPU local.

- **Hardware.** NVIDIA GTX 1650 (4 GB), PyTorch 2.14.1, fp32.
- **Modelo.** 6 capas, 6 cabezas, d=384, contexto 256, dropout 0,2 y *weight tying*: 10.770.816 parámetros.
- **Entrenamiento.** AdamW con lr 1e-3→1e-4 (coseno, warmup 100), β=(0,9, 0,99), wd 0,1, batch 64, clip 1,0 y 5.000 iteraciones. Es la configuración publicada por nanoGPT.
- **Evaluación.** Se puntúa **cada** carácter del tramo una vez, con al menos 128 caracteres de contexto.

**Mismo protocolo que el resto de §7** (train = [0, 85,5 %), checkpoint elegido por val, test evaluado una vez):

| iteración | 250 | 500 | 1.000 | **1.500** | 2.000 | 3.000 | 4.000 | 5.000 |
|---|---|---|---|---|---|---|---|---|
| val bpc | 3,004 | 2,493 | 2,251 | **2,199** | 2,222 | 2,386 | 2,591 | 2,735 |

- Mejor val 2,1987 en la iteración 1.500. **Test 2,4821 bpc** (exactitud 53,6 %) tras 4.273 s.
- Desde la iteración 1.500 el modelo sobreajusta: la pérdida de train sigue bajando de 1,23 a 0,78 nats.
- El Transformer A de CPU (816 k parámetros) llegó a val 2,208. Con 13 veces más parámetros, contexto 4 veces mayor y GPU, val solo baja 0,009.
- **El límite es la cantidad de datos, no el cómputo.**

**Control con el protocolo de nanoGPT.** Train = [0, 90 %), es decir, incluye nuestro tramo de val, y el checkpoint se elige **sobre test**. No es un resultado válido; solo sirve para validar la implementación frente a la cifra publicada.
- Mejor test 2,1077 bpc, en la iteración 1.500 (exactitud 57,1 %).
- nanoGPT publica 1,4697 nats = 2,1203 bpc en una A100. **La implementación reproduce la cifra publicada.**

**La TRN con los mismos datos de entrenamiento que nanoGPT** (`examples/lmnano.rs`):
- los pesos de la mezcla se aprenden en val con las memorias ajustadas en [0, 85,5 %), como antes;
- después las memorias se reajustan contando en [0, 90 %) y los pesos se mantienen congelados;
- test se evalúa una vez, sin ninguna selección sobre él.

| modelo · datos de entrenamiento [0, 90 %) | test bpc | exactitud top-1 | ¿selección sobre test? |
|---|---|---|---|
| **TRN-LM jerárquica** (memorias [0, 90 %)) | **2,0302** | **58,7 %** | no |
| Transformer GPU, protocolo de nanoGPT | 2,1077 | 57,1 % | sí (lo favorece) |
| nanoGPT publicado (A100) | 2,1203 | — | sí |

**Lectura.**
- El tramo [85,5 %, 90 %) pertenece a las mismas obras y personajes que test. Añadirlo a train mejora al Transformer en 0,37 bpc (2,482 → 2,108) y a la TRN en 0,09 (2,123 → 2,030).
- La TRN dependía menos de él. Una explicación plausible, **no verificada**, es que su caché de inducción, de 4.000 caracteres, ya se adapta a la obra en curso.
- Con datos idénticos, la TRN aventaja al Transformer en GPU por 0,078 bpc, aunque al Transformer se le permitió elegir su checkpoint sobre test.

Logs: `results/LM_gpu.md`, `results/LM_gpu_nanogpt_protocol.md` y `results/lmnano.log`.

### 7.8 Experimento: similitud por resonancia de SDRs (resultado negativo)

**Pregunta.** ¿Ayuda que la TRN generalice entre palabras parecidas? Un n-grama solo usa lo que ha visto literalmente. Si "king" y "queen" tienen SDRs que resuenan, lo aprendido tras una debería transferirse a la otra.

**Método** (`src/sim.rs`), todo por conteo:
1. **Estadística distribucional.** Se cuentan las palabras vecinas en las posiciones ±1 y ±2 y se pondera con PPMI con suavizado de contexto 0,75.
2. **Proyección a SDR.** Se usan L = 256 segmentos de W = 1.024 bits. En cada segmento gana un contexto, por *weighted MinHash* (carrera exponencial). Así, la probabilidad de que dos palabras coincidan en un segmento crece con su similitud ponderada.
3. **Resonancia.** Es el número de segmentos que coinciden.
4. **Cristalización de clases.** Las palabras se asignan por máxima resonancia a C centroides (C ∈ {16, 64, 256, 1.024}). Cada centroide es la moda por segmento y se inicializa por el punto más lejano.
5. **Experto de clases.** Es una cadena nueva de la mezcla: el contexto son las clases de las palabras anteriores.
6. **Control negativo.** Clases **aleatorias** con exactamente los mismos tamaños.

**Diagnóstico de la proyección** (`examples/simdiag.rs`, `results/simdiag.log`). Se mide qué fracción de los 10 vecinos de las 300 palabras más frecuentes coincide con los vecinos por coseno exacto:
- con PPMI y argmax por segmento (la primera versión), solo coincide el 12–24 %; los vecinos de "king" salen basura (contrary, resemblance, hall…);
- con MinHash coincide el 47 %; los vecinos de "king" son father, queen, mother, man y duke.

Vecinos por resonancia (PPMI + MinHash):

```
king:  father queen mother man life      sweet: tender gentle dear brave noble valiant
go:    come stay speak bring hear        my:    thy your his our a
Romeo: Tybalt Angelo stay Juliet Clarence
```

Clases cristalizadas (256 clases; las 8 palabras más frecuentes de cada una):

```
will shall do would hath may must should      of in with for by from
your thy our her their                        be are was am were had made art
GLOUCESTER YORK ROMEO MENENIUS VINCENTIO CORIOLANUS …
```

**Resultados** (`results/lmsim_full.log`, `results/lmsim_frac10.log`). Base = la mejor TRN jerárquica de §7.2. Hay 16 configuraciones: 4 variantes de SDR × 4 valores de C.

| datos de train | configuraciones que mejoran val (reales) | configuraciones que mejoran val (aleatorias) | elegida por val | test base | test + clases | test + clases aleatorias |
|---|---|---|---|---|---|---|
| 100 % | 15 de 16 (−0,002 a −0,006) | 0 de 16 | 256 + 1.024 clases, √c·PPMI | 2,1231 | 2,1282 | 2,1356 |
| 10 % | 1 de 16 | 0 de 16 | 16 clases, √c·PPMI | 2,4625 | 2,4669 | 2,4693 |

**Lectura.**
- La similitud distribucional **contiene señal real**: las clases cristalizadas superan al control aleatorio en las dos evaluaciones de test y en 29 de las 32 comparaciones en val. Las 3 excepciones, todas con 1.024 clases y el 10 % de los datos, difieren en 0,0002.
- Pero **no aportan nada neto** a nivel de carácter, ni con todos los datos ni con el 10 %. La mejora en val (−0,007) no se traslada a test (+0,005), aunque los pesos se congelan igual que en la base.
- La explicación probable es que el experto de caracteres(8) y la inducción ya capturan casi todo lo que aporta la identidad de las palabras anteriores, y la clase es una versión borrosa de esa información.
- Se registra como **resultado negativo**: la generalización por resonancia funciona como representación (vecinos y clases), pero no mejora este modelo de lenguaje.

### 7.9 Memoria: surcos compactos y olvido

**Almacén compacto (sin pérdida).** Hasta v5.2 cada tabla de contextos era un `HashMap<u64, Vec<(símbolo, cuenta)>>`: unos 130 bytes por contexto y 350 MB de RAM. Ahora la memoria de surcos se **congela** tras contar:
- Los contextos se reparten en 2^b cubos según los bits altos de la clave. Por cada contexto se guarda solo un resto de 32 bits, así que la huella efectiva es de b + 32 bits.
- Los pares (símbolo, cuenta) se guardan en arrays planos, con la cuenta en 1 byte. Las cuentas ≥ 255 van en una lista aparte.
- El conteo se hace ordenando eventos nivel a nivel, no con tablas hash. El pico de memoria es solo el de un nivel.

Un test (`frozen_tables_equal_hashmap_reference`) comprueba que todas las cuentas coinciden con la implementación anterior.

| | antes | ahora |
|---|---|---|
| memoria de surcos | ≈ 350 MB | **30,1 MB** (11,4 bytes por contexto) |
| pico de RAM del proceso (`examples/lmmem.rs`) | 350 MB | **60 MB** |
| test bpc | 2,1231 | **2,1231** (idéntico) |

**Olvido (cambio de teoría).** Una memoria de surcos no tiene por qué guardarlo todo. Los surcos débiles, los contextos vistos menos de τ veces, se **olvidan enteros**:
- se aplica a los niveles ≥ L de la cadena de caracteres y a los niveles ≥ 2 de la de palabras;
- una consulta a un contexto olvidado cae al nivel inferior;
- como se borra el contexto entero, KN sigue normalizado sin renormalizar nada.

Los descuentos se calculan antes del olvido.

Curva completa (`examples/lmprune.rs`, `results/lmprune.log`). Se muestran los 13 puntos; el punto elegido se escoge por val.

| L | τ | contextos | memoria (MB) | val bpc | test bpc |
|---|---|---|---|---|---|
| sin olvido | — | 2.650.194 | 30,1 | 2,0861 | 2,1231 |
| **7** | **2** | 863.568 | **12,2** | **2,0830** (mejor val) | **2,1288** |
| 7 | 3 | 664.068 | 10,1 | 2,0870 | 2,1366 |
| 5 | 2 | 623.561 | 9,8 | 2,0873 | 2,1341 |
| 3 | 2 | 600.997 | 9,6 | 2,0913 | 2,1390 |
| 5 | 3 | 360.948 | 7,0 | 2,0987 | 2,1492 |
| 3 | 3 | 328.789 | 6,6 | 2,1080 | 2,1608 |
| 5 | 5 | 219.109 | 5,2 | 2,1179 | 2,1758 |
| 3 | 5 | 178.055 | 4,8 | 2,1341 | 2,1959 |
| 5 | 10 | 144.603 | 4,1 | 2,1582 | 2,2209 |
| 3 | 10 | 95.438 | **3,5** | 2,1781 | **2,2474** |

(Las filas con L = 7 y τ = 5 o 10 están en el log.)

**A igualdad de memoria:**

| modelo | memoria | test bpc |
|---|---|---|
| TRN con olvido (L = 3, τ = 10) | 3,5 MB | **2,2474** |
| Transformer A (816 k parámetros en f32) | 3,3 MB | 2,4404 |
| TRN con olvido (L = 7, τ = 2) | 12,2 MB | **2,1288** |
| Transformer GPU (10,8 M parámetros en f32) | 43 MB | 2,4821 |

Con la misma memoria que el Transformer pequeño, o con una cuarta parte de la del grande, la TRN sigue ganando.

**Lectura.**
- Olvidar el 67 % de los contextos (L = 7, τ = 2) apenas cuesta en test: +0,006 bpc. En val incluso mejora (−0,003), un efecto de regularización.
- Los contextos vistos una vez en los órdenes 7–8 son casi todos ruido.
- La regla de umbral es la más simple posible. Una poda por coste de información (Stolcke, KL relativa) debería dar una curva mejor; está pendiente.

### 7.10 Lectura honesta de §7

- **Qué es la TRN-LM.** Sin eufemismos, es la familia clásica de modelos de n-gramas con suavizado Kneser-Ney, caché y mezcla de contextos, como en PPM, CTW o PAQ: técnicas conocidas desde los años 80 y 90. La aportación TRN es la formulación: claves como SDRs ligados, inducción como unbinding y todo como conteo, sin gradiente. **Demuestra que una TRN sin neuronas es un modelo de lenguaje competitivo a esta escala. No demuestra un mecanismo nuevo.**
- **El Transformer no está limitado por el cómputo, sino por los datos** (corregido en v5.2; v5.1 decía lo contrario).
  - En GPU, con 10,8 M de parámetros, val apenas mejora (2,199 frente a 2,208) y el modelo sobreajusta desde la iteración 1.500.
  - El ≈ 2,120 de nanoGPT, que v5.1 ponía "al nivel" de la TRN, se debe a que entrena también con nuestro tramo de val y elige su checkpoint sobre test. Con esos mismos datos, la TRN obtiene 2,030 sin mirar test (§7.7).
  - 1,1 M de caracteres es poco texto para un Transformer. Los Transformers mejoran con escala. Los modelos de n-gramas se saturan y su memoria crece con los datos, así que **no se afirma superioridad a mayor escala**.
- **Ventajas que tuvo la TRN:**
  - su caché de inducción mira 4.000 caracteres atrás, frente a un contexto de 64 o 128 del Transformer;
  - aprende sus 8×7 pesos de mezcla recorriendo val, mientras que el Transformer solo usa val para elegir instantánea;
  - probó 120 estructuras frente a 2 configuraciones del Transformer.

  En todos los casos la selección se hizo solo por val y test se evaluó una vez.
- **Memoria** (corregido en §7.9). Con el almacén compacto, la TRN jerárquica ocupa 30,1 MB, contando claves, cuentas e índices. Con olvido ocupa 12,2 MB por 2,129 bpc, o 3,5 MB por 2,247. El Transformer A ocupa 3,3 MB (2,440) y el de GPU 43 MB (2,482). Todavía falta la prueba de escala: con más datos la memoria de una TRN crece, y la de un Transformer no.
- **Mediciones de tiempo.** Algunas corridas de la TRN se ejecutaron en paralelo con las del Transformer, con prioridad baja, así que los tiempos son aproximados. Ninguna métrica de calidad depende de ellos.

---

## 8. Escala: enwik8 (100 MB de Wikipedia) — la TRN pierde

**Datos.** `enwik8` (100.000.000 bytes, sha256 `2b49720e…`, vocabulario 205). Split estándar:
- train = primeros 90 MB;
- val = los 5 MB siguientes;
- test = los últimos 5 MB.

**Conteo a escala** (`fit_big`):
- eventos empaquetados en 8 bytes, conteo por ordenación en particiones y 6 hilos;
- olvido durante la construcción (niveles ≥ 5, cuenta < 2);
- da el mismo resultado que `fit` + `prune_min_total` (test `fit_big_equals_fit_then_prune`).

**Cambios de teoría probados aquí, todos sin gradientes:**
- **Inducción de largo alcance** (`LongInd`): un índice de tamaño fijo (2²² posiciones por longitud) que va de la huella de los últimos m símbolos a la última posición donde aparecieron, sobre todo lo leído. La coincidencia se verifica y se alarga hacia atrás, y la confianza por longitud se estima contando aciertos.
- **Calibración secundaria por conteo** (`Sse`, al estilo de la *secondary escape estimation* de PPMII): para el símbolo más probable se cuentan los aciertos por nivel de confianza (33 cubos logit) y por selector, y se corrige con p' = ½·p + ½·frecuencia.
- **Selector con profundidad:** los pesos de la mezcla dependen además de la profundidad del contexto encontrado.

**TRN** (`examples/enwik.rs`, `results/enwik_trn.log`, `results/enwik_trn_v2.log`). Las variantes de mezcla se eligen por val, y test se evalúa una vez, para la base y para la elegida.

| TRN | netras / memoria | ajuste | val bpc | **test bpc** |
|---|---|---|---|---|
| v1: caracteres(8) + palabras + línea, inducción {2,4,6,10} | 29,4 M contextos, 391 MB | 15 min · 6 hilos | 1,6542 | **1,6436** |
| v2 base: caracteres(12) | 51,6 M contextos, 688 MB | 33 min · 6 hilos | 1,6360 | 1,6312 |
| v2 + largo alcance {24, 12} | | | 1,6238 | — |
| v2 + largo alcance + SSE | | | 1,6073 | — |
| **v2 + largo alcance + SSE + profundidad** (elegida por val) | 688 MB + 34 MB de índice | | **1,6049** | **1,5609** |

El pico de RAM fue de 1,8 GB. Con 10 MB de train, una ventana de inducción de 16.000 mejora val solo 0,003 y cuesta 4 veces más tiempo; α = 0,005 empeora.

**Transformer en GPU** ("baby GPT", 10,8 M parámetros, dropout 0, 4 micro-lotes, GTX 1650, `results/enwik_gpu.log`). **La corrida se cortó en la iteración 11.322 de ~12.600** por falta de RAM en el equipo, provocada por otro experimento nuestro, y **no llegó a evaluarse en test**. Su val, medido en los primeros 500 k caracteres de val:

| iteración | 1.258 | 2.516 | 3.774 | 5.032 | 6.290 | 7.548 | 8.806 | 10.064 | 11.322 |
|---|---|---|---|---|---|---|---|---|---|
| val bpc | 1,840 | 1,675 | 1,599 | 1,550 | 1,505 | 1,467 | 1,436 | 1,413 | **1,396** |

**Lectura.**
- No hay cifra de test del Transformer, y su val se mide en un tramo más corto que el de la TRN, así que la comparación exacta queda pendiente. El script ahora guarda checkpoints y puede reanudar.
- Aun así, la tendencia no deja dudas. Con 90 MB, el Transformer (1,40 en val y bajando) **supera a la TRN** (1,56–1,60) **por ~0,15–0,2 bpc**.
- Es la predicción de §7.10: con poco texto el Transformer sobreajusta y la TRN gana; con mucho texto generaliza y la TRN, que solo sabe lo que vio literalmente, pierde.
- Los cambios de teoría de esta sección recortan 0,08 bpc (de 1,6436 a 1,5609), pero no cierran la brecha.

## 9. Olvido por información (Tiny Shakespeare)

La regla de §7.9 olvida lo visto pocas veces. La nueva olvida lo que **no aporta información** (`ChainLm::info_gain`, `prune_info`).

**Cálculo.** Para cada contexto h de nivel j se suma, sobre sus apariciones en train y **dejando uno fuera** (con las cuentas de esa aparición descontadas):

ganancia(h) = Σ log₂ P_j(y) / P_{j−1}(y)

- Un contexto visto una vez vale 0.
- Uno que predice lo mismo que su versión corta vale ≈ 0.
- Se borran los contextos con ganancia < θ bits.

Curva completa (`examples/lminfo.rs`, `results/lminfo.log`), comparada a igual memoria con el olvido por cuenta (`results/lmprune.log`):

| memoria | olvido por cuenta: test bpc | **olvido por información: test bpc** (netras) |
|---|---|---|
| ≈ 4,8 MB | 2,1959 | **2,1642** (577 k) |
| ≈ 4,1 MB | 2,2209 | **2,1755** (488 k) |
| ≈ 3,5 MB | 2,2474 | **2,1934** (396 k) |
| 2,5 MB | — | **2,3178** (176 k) |

- A igual memoria, el olvido por información es mejor por 0,03–0,05 bpc.
- Con 2,5 MB (176 mil netras) la TRN sigue ganando a los dos Transformers de Tiny: 2,440 con 3,3 MB y 2,482 con 43 MB.
- **Fallo:** borrar solo los contextos con ganancia negativa (θ = 0) empeora test (2,1231 → 2,1360). La estimación dejando uno fuera es aproximada en los niveles de continuación.
- **Pendiente:** medir si esta regla reduce el exponente con que la memoria crece con los datos (hoy ≈ 0,81 con el olvido por cuenta).

## 10. Composición: ¿responde la TRN relaciones que nunca almacenó?

**Tarea** (`examples/twohop.rs`). N entidades y 2 relaciones funcionales aleatorias.
- Train: todos los hechos de un paso, más consultas de dos pasos del 70 % de las entidades.
- Val: dos pasos de otro 15 %.
- Test: dos pasos y **tres pasos** del 15 % restante. Su composición nunca se mostró, y nadie vio tres pasos.

**TRN:**
- **Guarda solo los hechos de un paso**, en una memoria distribuida por conteo sobre SDRs de bloques: 64 segmentos, clave A ⊛ r y el valor B contado por segmento.
- **Responde** con unbinding y lectura por resonancia: cada entidad recibe un voto por cada segmento cuyo hueco contiene su valor.
- **Varios pasos** = encadenar consultas sobre la entidad limpiada.

| modelo | N | 1 paso | 2 pasos (test) | 3 pasos (test) | memoria |
|---|---|---|---|---|---|
| TRN, segmentos de 1.024, voto "ganador por segmento" | 1.000 | 99,9 % | 100 % | 99,9 % | 0,9 MB |
| TRN, segmentos de 1.024, voto "ganador por segmento" | 10.000 | 26,7 % | 6,4 % | 1,8 % | 7,7 MB (se satura) |
| TRN, segmentos de 1.024, lectura por resonancia | 10.000 | 100 % | 100 % | 100 % | 7,7 MB |
| **TRN, segmentos de 65.535, lectura por resonancia** | **100.000** | **100 %** | **100 %** | **100 %** | 85 MB |
| Transformer, 2 capas, d = 64 (única configuración completada) | 1.000 | — | val **1,2 %** (83,2 % en las entidades de train) | — | — |

El azar es 1/N. La búsqueda de hiperparámetros del Transformer (6 configuraciones) se cortó por el mismo fallo de RAM; solo terminó una.

**Lectura honesta.**
- La TRN **compone relaciones que nunca guardó**, hasta 3 pasos y 100.000 entidades.
- Pero lo hace **por construcción**: su álgebra de unbinding encadena pasos, y el formato de la consulta le dice qué relación aplicar en cada paso. No descubrió la composición a partir de ejemplos.
- El Transformer aprende a componer para las entidades que vio componer, pero no generaliza a entidades nuevas. Es una limitación conocida de los Transformers en composición fuera de distribución.
- Es una tarea de juguete, con relaciones limpias y etiquetadas.
- La consecuencia para la teoría: **la lectura por resonancia, y no la búsqueda por huella exacta, es lo que permite combinar surcos**. La TRN-LM todavía busca por huella exacta, y llevarle esta lectura es el siguiente paso.

## 11. Reproducibilidad

```bash
cargo test --release                       # 34 tests (gradient-check, invertibilidad, controles negativos…)
cargo run --release --bin audit            # auditoría de la teoría → results/AUDITORIA.md
cargo run --release --bin bench            # benchmark completo → results/BENCH.md, bench_raw.csv
cargo run --release --example quant4       # entrenamiento con contadores de 4 bits
# Tiny Shakespeare (§7): descargar primero los datos
mkdir -p data && curl -L -o data/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
cargo run --release --bin lm -- --budget 4500 --d 128 --layers 4 --ctx 64   # TRN-LM simple vs Transformer A
cargo run --release --example lmmix              # TRN-LM jerárquica: búsqueda de estructura por val (≈ 20 min)
cargo run --release --example lmmix -- 0.1       # con el 10 % de train
cargo run --release --example lmq                # TRN-LM jerárquica con contadores de 4 bits
cargo run --release --example lmtrn              # barrido orden × KN × bits de la TRN-LM simple
cargo run --release --example lmsim              # §7.8: clases por resonancia de SDRs vs control aleatorio (≈ 6 min)
cargo run --release --example simdiag            # §7.8: vecinos por coseno exacto vs resonancia
cargo run --release --example lmnano             # §7.7: TRN con los datos de entrenamiento de nanoGPT
cargo run --release --example lmmem              # §7.9: contextos, bytes y pico de RAM (con /usr/bin/time -v)
cargo run --release --example lmprune            # §7.9: curva memoria-bpc del olvido de surcos
cargo run --release --example lminfo             # §9: olvido por información
cargo run --release --example twohop -- 1000     # §10: composición de dos y tres pasos (TRN vs Transformer)
cargo run --release --example twohop -- 100000 --solo-trn --rapido
# §8 (enwik8): descargar http://mattmahoney.net/dc/enwik8.zip en data/enwik8
cargo run --release --example enwik -- --train-mb 90 --order 12 --threads 6 --variants "base;long=24,12+sse+depth"
python baselines/gpt_torch.py --data enwik8 --budget 10800 --iters 100000 --accum 4 --dropout 0 --val-chars 500000 --ckpt ckpt/enwik.pt
# §7.7: Transformer en GPU (requiere PyTorch con CUDA; no es parte del código Rust)
python baselines/gpt_torch.py --budget 7200 --iters 5000                       # protocolo de este trabajo
python baselines/gpt_torch.py --budget 7200 --iters 5000 --nanogpt-protocol \
       --out results/LM_gpu_nanogpt_protocol.md                                  # control (elige sobre test)
```

Rust puro (solo `std`), PRNG determinista con semillas fijas. La única excepción es la línea base en GPU (`baselines/gpt_torch.py`, Python + PyTorch).

## Referencias

- P. Kanerva. *Hyperdimensional Computing*. Cognitive Computation, 2009.
- T. Plate. *Holographic Reduced Representations*. IEEE TNN, 1995.
- D. Rachkovskij, E. Kussul. *Binding and Normalization of Binary Sparse Distributed Representations by Context-Dependent Thinning*. Neural Computation, 2001.
- M. Laiho, J. Poikonen, P. Kanerva, E. Lehtonen. *High-dimensional computing with sparse vectors*. IEEE BioCAS, 2015.
- E. P. Frady, D. Kleyko, F. T. Sommer. *Variable Binding for Sparse Distributed Representations: Theory and Applications*. IEEE TNNLS, 2023.
- M. Sahlgren. *An Introduction to Random Indexing*. 2005.
- R. Kneser, H. Ney. *Improved backing-off for m-gram language modeling*. ICASSP, 1995.
- S. Chen, J. Goodman. *An Empirical Study of Smoothing Techniques for Language Modeling*. Harvard TR-10-98, 1998.
- R. Kuhn, R. De Mori. *A Cache-Based Natural Language Model for Speech Recognition*. IEEE TPAMI, 1990.
- J. Cleary, I. Witten. *Data Compression Using Adaptive Coding and Partial String Matching*. IEEE Trans. Commun., 1984.
- M. Herbster, M. Warmuth. *Tracking the Best Expert*. Machine Learning, 1998.
- M. Mahoney. *Adaptive Weighing of Context Models for Lossless Data Compression*. Florida Tech TR, 2005.
- A. Karpathy. *char-rnn* (datos Tiny Shakespeare) y *nanoGPT* (referencia externa de §7). GitHub.
- R. Morris. *Counting large numbers of events in small registers*. CACM, 1978.
- G. Cormode, S. Muthukrishnan. *An improved data stream summary: the count-min sketch*. J. Algorithms, 2005.
- C. Olsson et al. *In-context Learning and Induction Heads*. 2022.
- A. Power et al. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. 2022.
- F. Rosenblatt. *The Perceptron*. Psychological Review, 1958.
