# Topological Resonance Networks v5: especificación corregida y validación honesta

**Glize Labs** · diciembre de 2026 · versión 5.1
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

**En texto real** (Tiny Shakespeare, §7), una TRN-LM jerárquica sin neuronas (memorias de contexto + Kneser-Ney + inducción por unbinding + mezcla bayesiana) obtiene **2,123 bpc en test** con 8,6 s de ajuste en 1 hilo, o **2,139 bpc con contadores de 4 bits**. Los Transformers entrenados aquí en CPU, con 1–1,5 h × 16 hilos, se quedan en 2,44 y 2,55 bpc. Es el nivel que reporta nanoGPT con un Transformer de ≈ 10 M de parámetros en GPU (≈ 2,12 bpc en el mismo tramo). La TRN-LM es, sin eufemismos, un modelo de n-gramas con caché y mezcla: competitivo a esta escala, sin evidencia de que escale como un Transformer.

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

**Control de la implementación.** El README de nanoGPT describe una configuración para CPU casi igual a A (d=128, 4 capas, contexto 64, 2.000 iteraciones) y reporta una pérdida de 1,88 (en nats, 2,71 bpc). Nuestro A llega a 2,21 bpc en val y 2,44 en test. Por tanto, nuestro Transformer no está roto; está limitado por el cómputo de una CPU.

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
| *Referencia externa, no ejecutada aquí*: nanoGPT "baby GPT" (6 capas, d=384, contexto 256, dropout 0,2), una GPU A100 | ≈ 2,120 (1,4697 nats) | — | ≈ 3 min de A100 |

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

### 7.7 Lectura honesta de §7

- **Qué es la TRN-LM.** Sin eufemismos, es la familia clásica de modelos de n-gramas con suavizado Kneser-Ney, caché y mezcla de contextos, como en PPM, CTW o PAQ: técnicas conocidas desde los años 80 y 90. La aportación TRN es la formulación: claves como SDRs ligados, inducción como unbinding y todo como conteo, sin gradiente. **Demuestra que una TRN sin neuronas es un modelo de lenguaje competitivo a esta escala. No demuestra un mecanismo nuevo.**
- **El Transformer está limitado por el cómputo de una CPU.** Un Transformer de ≈ 10 M de parámetros en GPU (nanoGPT) llega a ≈ 2,120 bpc en el mismo tramo, al nivel de nuestra TRN jerárquica (2,1231). El número de nanoGPT se eligió sobre ese mismo tramo y se estimó con lotes aleatorios, así que la comparación es aproximada. Los Transformers mejoran con escala. Los modelos de n-gramas se saturan y su memoria crece con los datos, así que **no se afirma superioridad a mayor escala**.
- **Ventajas que tuvo la TRN:**
  - su caché de inducción mira 4.000 caracteres atrás, frente a un contexto de 64 o 128 del Transformer;
  - aprende sus 8×7 pesos de mezcla recorriendo val, mientras que el Transformer solo usa val para elegir instantánea;
  - probó 120 estructuras frente a 2 configuraciones del Transformer.

  En todos los casos la selección se hizo solo por val y test se evaluó una vez.
- **Memoria.** La TRN jerárquica guarda 3,53 M de cuentas: 14,1 MB a 32 bits o 1,8 MB a 4 bits, **más las claves de contexto, que no están contadas**. El Transformer A ocupa 816 k parámetros (3,3 MB en f32). La TRN **no** es más compacta.
- **Mediciones de tiempo.** Algunas corridas de la TRN se ejecutaron en paralelo con las del Transformer, con prioridad baja, así que los tiempos son aproximados. Ninguna métrica de calidad depende de ellos.

---

## 8. Reproducibilidad

```bash
cargo test --release                       # 30 tests (gradient-check, invertibilidad, controles negativos…)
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
```

Rust puro (solo `std`), PRNG determinista con semillas fijas.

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
