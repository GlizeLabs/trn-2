# Auditoría numérica de la teoría TRN

Generado por `cargo run --release --bin audit`. Semilla 2026. Todas las cifras se calculan en esta ejecución.

## A1. Anexo B — solapamiento entre SDRs aleatorios (D=1.000.000, W=20.000)

- Afirmación: μ = W²/D = 400, σ ≈ 20, Hamming ≈ 39.200.
- Medido (1770 pares): μ = 400.1, σ = 19.7 (σ exacta hipergeométrica = 19.60), Hamming medio = 39200.
- Umbral 560 (μ+8σ): P(solapamiento ≥ 560) exacta = 6.92e-15; aproximación normal = 2.01e-16.
  Con N = 10⁹ memorias, falsos positivos esperados (cota de la unión) = 6.92e-6.
  Umbral exacto para P_total < 10⁻⁶ con N = 10⁹: **566** bits.
- Veredicto: la aritmética del Anexo B es CORRECTA (μ, σ, Hamming). La cola exacta es más pesada que la normal, como el propio paper advierte; el umbral correcto es 566 en vez de 560.

## A2. Sección 4 — ¿el binding V⊕P "ocupa una región totalmente distinta" de V?

- |V| = 20000, |P| = 20000, |V⊕P| = 39176 bits (la ley de dispersión exige exactamente W = 20000).
- Solapamiento(V⊕P, V) = 19588 = 97.9% de W.
- Veredicto: FALSO. Con SDRs dispersos, A⊕B = (A∪B) − (A∩B) y A∩B ≈ W²/D es casi vacío, así que V⊕P ≈ V∪P:
  el resultado CONTIENE a V casi entero y duplica la densidad. XOR disperso no 'esconde' la palabra; actúa como un OR.

## A3. Sección 4 — "Juan golpeó a Pedro" vs "Pedro golpeó a Juan" deberían ser casi ortogonales

- Literal (D=100.000, W=2.000, XOR disperso + OR + thinning): solapamiento = 1986 / 2000 (99.3%). Azar = 42.
- Corregido (segmentado, binding modular, bundling por mayoría): solapamiento = 476 / 2000 (23.8%); comparten solo el término central 'golpeó', que está en la misma posición.
- Veredicto: con la especificación literal la afirmación es FALSA (las dos frases dan casi el mismo código). Con la corrección se cumple.

## A4. Anexo A — XOR entre códigos segmentados + "reparación"

- Segmentos con 2 bits tras el XOR: 1962 de 2000 (98.1%) — la "reparación" no es un caso raro, se aplica casi siempre.
- Tras reparar (regla fija: índice menor): el código ligado coincide con V en 47.9% de segmentos (debería ser ≈ 2.0% si fuera una región distinta).
- Unbinding (XOR con P + reparación): recupera V en 49.8% de segmentos.
- Variante de trn3.0 (`(a ^ b) % 50` sobre el índice del segmento): 480 de 2500 pares (a,b) colisionan ⇒ no es biyectiva ⇒ el unbinding es ambiguo.
- Corrección (suma modular por segmento): unbinding exacto en 100/100 casos y conserva 1 bit por segmento por construcción.
- Veredicto: el binding del Anexo A NO es invertible y deja el código ligado parecido a V. La suma modular (códigos de bloque dispersos) arregla ambas cosas.

## A5. Inferencia, Fase 3 — recuperar la palabra de la posición i por unbinding + limpieza

- Frases de 5 palabras distintas (vocabulario 50); se pide la palabra de una posición al azar. Azar = 20%.
- Literal (XOR disperso + OR + thinning, D=20.000, W=400): 24.8% de aciertos.
- Corregido (segmentado W=400, L=50): 100.0% de aciertos.
- Veredicto: con la especificación literal el unbinding apenas supera el azar entre las palabras de la frase (no sabe CUÁL es la de la posición pedida); con binding modular funciona.

## A6. Fases 2–4 — acumulación contextual + fatiga: ¿"gravedad semántica" o colapso?

- SDRs de token (D=10.000, W=200; azar = W²/D = 4). Antes de entrenar: solapamiento medio misma categoría = 3.5, distinta = 4.1.
- Tras 100 ventanas: misma categoría = 76.2, distinta = 20.4 (contraste 3.74×).
- Tras 500 ventanas: misma categoría = 69.0, distinta = 55.5 (contraste 1.24×).
- Tras 2000 ventanas: misma categoría = 80.4, distinta = 63.2 (contraste 1.27×).
- Tras 5000 ventanas: misma categoría = 93.2, distinta = 92.3 (contraste 1.01×).
- Tras 10000 ventanas: misma categoría = 74.8, distinta = 83.2 (contraste 0.90×).
- Veredicto: PARCIAL. La gravedad semántica aparece al principio (contraste 3.74×) pero se erosiona con más datos (contraste 0.90× al final): todos los tokens convergen hacia los mismos bits poco fatigados. Causa: el mismo SDR hace de identidad y de contexto (Random Indexing usa vectores índice FIJOS y vectores de contexto aparte) y el thinning elimina sistemáticamente los bits propios de las palabras frecuentes.

## A7. Sección 5 / Anexo A — ¿el índice invertido reduce la búsqueda a un conjunto pequeño?

- Con densidad 2%, cada lista de posting contiene ≈ 2% de las memorias. Una consulta toca W = 20000 listas ⇒ 400·N entradas leídas.
- Probabilidad de que una memoria aleatoria comparta ≥ 1 bit con la consulta: 1.000000 ⇒ el "conjunto candidato" es prácticamente TODA la memoria.
- Veredicto: el índice invertido sigue siendo O(N) por consulta (solo cambia la constante). No es sublineal a esta densidad.

## A8. Diseño §1/§6 — "AND/POPCOUNT en un ciclo de reloj sobre miles de bits"

- Un vector de D = 10⁶ bits son 15625 palabras de 64 bits. AND+popcount medido: 3801 ns por comparación (popcount = 250333).
- Para N = 10⁹ memorias (escala Wikipedia del paper) sin índice: 3801 s de CPU por token generado.
- Almacenamiento: 10⁹ memorias × 20.000 índices × 4 bytes = 80 TB (o 125 TB como bitsets de 10⁶ bits).
- Veredicto: las operaciones son baratas por palabra, pero NO "un ciclo": el coste escala con D y con N. Además la memoria asociativa son parámetros: crece con los datos.

## A9. Fase 3 — thinning por fatiga con energías iniciales iguales

- Con todas las energías = 1.0, el thinning conserva los índices MÁS BAJOS: máx. índice conservado = 3248 de 10.000.
- Veredicto: al inicio el desempate no es neutral; sesga todo hacia una región fija de D (el paper no define el desempate).

Tiempo total: 3.1s
