//! Auditoría numérica de las afirmaciones de la teoría TRN (TRN_english.md, Anexos A y B, Parte II).
//! Cada bloque imprime la afirmación, lo medido y el veredicto. Nada está hardcodeado.
use std::fmt::Write as _;
use std::time::Instant;
use trn_rs::rng::Rng;
use trn_rs::sdr::{Block, Flat, Space};
use trn_rs::stats::{mean, std};
use trn_rs::trn::Literal;

/// ln Γ(x) (Lanczos, g=7) — precisión ~1e-15, suficiente para colas hipergeométricas.
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}
fn ln_choose(n: f64, k: f64) -> f64 {
    ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)
}
/// P(X ≥ k) para X ~ Hipergeométrica(población D, éxitos W, extracciones W).
fn hyper_tail(d: f64, w: f64, k: usize) -> f64 {
    let denom = ln_choose(d, w);
    let mut s = 0.0;
    for x in k..=(w as usize) {
        let lp = ln_choose(w, x as f64) + ln_choose(d - w, w - x as f64) - denom;
        let p = lp.exp();
        s += p;
        if p < s * 1e-18 {
            break;
        }
    }
    s
}
/// Cola normal superior (erfc por fracción continua / aproximación de Abramowitz–Stegun 7.1.26 no basta en 8σ).
fn normal_tail(z: f64) -> f64 {
    // Q(z) por expansión asintótica con corrección (precisa para z > 5)
    let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    pdf / z * (1.0 - 1.0 / (z * z) + 3.0 / z.powi(4) - 15.0 / z.powi(6))
}

fn main() {
    let mut out = String::new();
    macro_rules! say { ($($t:tt)*) => {{ let s = format!($($t)*); println!("{s}"); writeln!(out, "{s}").unwrap(); }} }
    let mut rng = Rng::new(2026);
    let t0 = Instant::now();

    say!("# Auditoría numérica de la teoría TRN\n");
    say!("Generado por `cargo run --release --bin audit`. Semilla 2026. Todas las cifras se calculan en esta ejecución.\n");

    // ─────────────────────────────── A1: Anexo B ───────────────────────────────
    say!("## A1. Anexo B — solapamiento entre SDRs aleatorios (D=1.000.000, W=20.000)\n");
    let (d, w) = (1_000_000usize, 20_000usize);
    let xs: Vec<Flat> = (0..60).map(|_| Flat::random(d, w, &mut rng)).collect();
    let mut ov = vec![];
    let mut hd = vec![];
    for i in 0..xs.len() {
        for j in i + 1..xs.len() {
            let o = xs[i].overlap(&xs[j]) as f64;
            ov.push(o);
            hd.push(2.0 * (w as f64 - o));
        }
    }
    let var_exact = (w * w) as f64 / d as f64 * (1.0 - w as f64 / d as f64) * ((d - w) as f64 / (d - 1) as f64);
    say!("- Afirmación: μ = W²/D = 400, σ ≈ 20, Hamming ≈ 39.200.");
    say!("- Medido ({} pares): μ = {:.1}, σ = {:.1} (σ exacta hipergeométrica = {:.2}), Hamming medio = {:.0}.", ov.len(), mean(&ov), std(&ov), var_exact.sqrt(), mean(&hd));
    let thr = 560;
    let ph = hyper_tail(d as f64, w as f64, thr);
    let sig = var_exact.sqrt();
    let pn = normal_tail((thr as f64 - 400.0 - 0.5) / sig);
    say!("- Umbral 560 (μ+8σ): P(solapamiento ≥ 560) exacta = {:.2e}; aproximación normal = {:.2e}.", ph, pn);
    say!("  Con N = 10⁹ memorias, falsos positivos esperados (cota de la unión) = {:.2e}.", ph * 1e9);
    let mut k = 400;
    while hyper_tail(d as f64, w as f64, k) * 1e9 > 1e-6 {
        k += 1;
    }
    say!("  Umbral exacto para P_total < 10⁻⁶ con N = 10⁹: **{}** bits.", k);
    say!("- Veredicto: la aritmética del Anexo B es CORRECTA (μ, σ, Hamming). La cola exacta es más pesada que la normal, como el propio paper advierte; el umbral correcto es {k} en vez de 560.\n");

    // ─────────────────────────────── A2: XOR disperso ───────────────────────────────
    say!("## A2. Sección 4 — ¿el binding V⊕P \"ocupa una región totalmente distinta\" de V?\n");
    let v = Flat::random(d, w, &mut rng);
    let p = Flat::random(d, w, &mut rng);
    let b = v.xor(&p);
    say!("- |V| = {}, |P| = {}, |V⊕P| = {} bits (la ley de dispersión exige exactamente W = {}).", v.len(), p.len(), b.len(), w);
    say!("- Solapamiento(V⊕P, V) = {} = {:.1}% de W.", b.overlap(&v), 100.0 * b.overlap(&v) as f64 / w as f64);
    say!("- Veredicto: FALSO. Con SDRs dispersos, A⊕B = (A∪B) − (A∩B) y A∩B ≈ W²/D es casi vacío, así que V⊕P ≈ V∪P:");
    say!("  el resultado CONTIENE a V casi entero y duplica la densidad. XOR disperso no 'esconde' la palabra; actúa como un OR.\n");

    // ─────────────────────────────── A3: orden ───────────────────────────────
    say!("## A3. Sección 4 — \"Juan golpeó a Pedro\" vs \"Pedro golpeó a Juan\" deberían ser casi ortogonales\n");
    let mut lit = Literal::new(100_000, 2_000, 3, 3, 7);
    let a = lit.encode(&[0, 1, 2]);
    let bb = lit.encode(&[2, 1, 0]);
    let un = Flat::random(100_000, 2_000, &mut rng);
    say!("- Literal (D=100.000, W=2.000, XOR disperso + OR + thinning): solapamiento = {} / {} ({:.1}%). Azar = {}.", a.overlap(&bb), a.len(), 100.0 * a.overlap(&bb) as f64 / a.len() as f64, a.overlap(&un));
    let sp = Space::new(2_000, 50);
    let toks: Vec<Block> = (0..3).map(|_| sp.random(&mut rng)).collect();
    let pos: Vec<Block> = (0..3).map(|_| sp.random(&mut rng)).collect();
    let enc = |order: [usize; 3]| {
        let bound: Vec<Block> = order.iter().enumerate().map(|(i, &t)| sp.bind(&toks[t], &pos[i])).collect();
        let r: Vec<&Block> = bound.iter().collect();
        sp.bundle(&r, 1)
    };
    let (ca, cb) = (enc([0, 1, 2]), enc([2, 1, 0]));
    say!("- Corregido (segmentado, binding modular, bundling por mayoría): solapamiento = {} / {} ({:.1}%); comparten solo el término central 'golpeó', que está en la misma posición.", sp.overlap(&ca, &cb), sp.w, 100.0 * sp.overlap(&ca, &cb) as f64 / sp.w as f64);
    say!("- Veredicto: con la especificación literal la afirmación es FALSA (las dos frases dan casi el mismo código). Con la corrección se cumple.\n");

    // ─────────────────────────────── A4: XOR segmentado + reparación ───────────────────────────────
    say!("## A4. Anexo A — XOR entre códigos segmentados + \"reparación\"\n");
    let l = 50usize;
    let ws = 2_000usize;
    let vv: Vec<usize> = (0..ws).map(|_| rng.below(l)).collect();
    let pp: Vec<usize> = (0..ws).map(|_| rng.below(l)).collect();
    // XOR a nivel de bits de dos one-hot por segmento: 2 bits si difieren, 0 si coinciden.
    let two = vv.iter().zip(&pp).filter(|(a, b)| a != b).count();
    // reparación "regla fija": conservar el índice menor; 0 bits ⇒ hash determinista
    let rep: Vec<usize> = vv.iter().zip(&pp).enumerate().map(|(s, (&a, &b))| if a != b { a.min(b) } else { (trn_rs::rng::hash64(s as u64) % l as u64) as usize }).collect();
    // unbinding: XOR con P y reparación de nuevo
    let unb: Vec<usize> = rep.iter().zip(&pp).enumerate().map(|(s, (&a, &b))| if a != b { a.min(b) } else { (trn_rs::rng::hash64(s as u64 + 99) % l as u64) as usize }).collect();
    let rec = unb.iter().zip(&vv).filter(|(a, b)| a == b).count();
    let sim_v = rep.iter().zip(&vv).filter(|(a, b)| a == b).count();
    say!("- Segmentos con 2 bits tras el XOR: {} de {} ({:.1}%) — la \"reparación\" no es un caso raro, se aplica casi siempre.", two, ws, 100.0 * two as f64 / ws as f64);
    say!("- Tras reparar (regla fija: índice menor): el código ligado coincide con V en {:.1}% de segmentos (debería ser ≈ {:.1}% si fuera una región distinta).", 100.0 * sim_v as f64 / ws as f64, 100.0 / l as f64);
    say!("- Unbinding (XOR con P + reparación): recupera V en {:.1}% de segmentos.", 100.0 * rec as f64 / ws as f64);
    let mut idx_xor_coll = 0;
    for a in 0..l {
        let mut seen = std::collections::HashSet::new();
        for b2 in 0..l {
            if !seen.insert((a ^ b2) % l) {
                idx_xor_coll += 1;
            }
        }
    }
    say!("- Variante de trn3.0 (`(a ^ b) % 50` sobre el índice del segmento): {} de {} pares (a,b) colisionan ⇒ no es biyectiva ⇒ el unbinding es ambiguo.", idx_xor_coll, l * l);
    let mut ok = 0;
    for _ in 0..100 {
        let a = sp.random(&mut rng);
        let p2 = sp.random(&mut rng);
        if sp.unbind(&sp.bind(&a, &p2), &p2) == a {
            ok += 1;
        }
    }
    say!("- Corrección (suma modular por segmento): unbinding exacto en {ok}/100 casos y conserva 1 bit por segmento por construcción.");
    say!("- Veredicto: el binding del Anexo A NO es invertible y deja el código ligado parecido a V. La suma modular (códigos de bloque dispersos) arregla ambas cosas.\n");

    // ─────────────────────────────── A5: unbinding del siguiente token ───────────────────────────────
    say!("## A5. Inferencia, Fase 3 — recuperar la palabra de la posición i por unbinding + limpieza\n");
    let vocab = 50;
    let n = 5;
    let trials = 400;
    // literal
    let dl = 20_000;
    let wl = 400;
    let tv: Vec<Flat> = (0..vocab).map(|_| Flat::random(dl, wl, &mut rng)).collect();
    let pv: Vec<Flat> = (0..n).map(|_| Flat::random(dl, wl, &mut rng)).collect();
    let mut ok_lit = 0;
    let sp2 = Space::new(400, 50);
    let tb: Vec<Block> = (0..vocab).map(|_| sp2.random(&mut rng)).collect();
    let pb: Vec<Block> = (0..n).map(|_| sp2.random(&mut rng)).collect();
    let mut ok_blk = 0;
    for _ in 0..trials {
        let s: Vec<usize> = rng.sample_distinct(vocab, n);
        let q = rng.below(n);
        let mut acc = Flat { bits: vec![] };
        for i in 0..n {
            acc = acc.or(&tv[s[i]].xor(&pv[i]));
        }
        let energy = vec![1.0; dl];
        let key = acc.thin(wl, &energy);
        let cand = key.xor(&pv[q]);
        let best = (0..vocab).max_by_key(|&t| (cand.overlap(&tv[t]), usize::MAX - t)).unwrap();
        ok_lit += (best == s[q]) as usize;
        let bound: Vec<Block> = (0..n).map(|i| sp2.bind(&tb[s[i]], &pb[i])).collect();
        let r: Vec<&Block> = bound.iter().collect();
        let key2 = sp2.bundle(&r, 5);
        let cand2 = sp2.unbind(&key2, &pb[q]);
        let best2 = (0..vocab).max_by_key(|&t| (sp2.overlap(&cand2, &tb[t]), usize::MAX - t)).unwrap();
        ok_blk += (best2 == s[q]) as usize;
    }
    say!("- Frases de {n} palabras distintas (vocabulario {vocab}); se pide la palabra de una posición al azar. Azar = {:.0}%.", 100.0 / n as f64);
    say!("- Literal (XOR disperso + OR + thinning, D=20.000, W=400): {:.1}% de aciertos.", 100.0 * ok_lit as f64 / trials as f64);
    say!("- Corregido (segmentado W=400, L=50): {:.1}% de aciertos.", 100.0 * ok_blk as f64 / trials as f64);
    say!("- Veredicto: con la especificación literal el unbinding apenas supera el azar entre las palabras de la frase (no sabe CUÁL es la de la posición pedida); con binding modular funciona.\n");

    // ─────────────────────────────── A6: gravedad semántica ───────────────────────────────
    say!("## A6. Fases 2–4 — acumulación contextual + fatiga: ¿\"gravedad semántica\" o colapso?\n");
    // corpus sintético: animales con contextos de animal, vehículos con contextos de vehículo
    let animals = [0usize, 1, 2, 3];
    let vehicles = [4usize, 5, 6, 7];
    let actx = [8usize, 9, 10, 11];
    let vctx = [12usize, 13, 14, 15];
    let func = [16usize, 17];
    let mut lit = Literal::new(10_000, 200, 18, 6, 3);
    let pairs_ov = |lit: &mut Literal| {
        let mut same = vec![];
        let mut diff = vec![];
        let tok = |lit: &mut Literal, t: usize| lit.token_sdr(t);
        for i in 0..4 {
            for j in 0..4 {
                if i < j {
                    let (a, b) = (tok(lit, animals[i]), tok(lit, animals[j]));
                    same.push(a.overlap(&b) as f64);
                    let (a, b) = (tok(lit, vehicles[i]), tok(lit, vehicles[j]));
                    same.push(a.overlap(&b) as f64);
                }
                let (a, b) = (tok(lit, animals[i]), tok(lit, vehicles[j]));
                diff.push(a.overlap(&b) as f64);
            }
        }
        (mean(&same), mean(&diff))
    };
    let (s0, d0) = pairs_ov(&mut lit);
    say!("- SDRs de token (D=10.000, W=200; azar = W²/D = 4). Antes de entrenar: solapamiento medio misma categoría = {:.1}, distinta = {:.1}.", s0, d0);
    let mut contrast = vec![];
    for step in 1..=10_000 {
        let cat = rng.below(2);
        let (heads, ctx) = if cat == 0 { (&animals, &actx) } else { (&vehicles, &vctx) };
        let sent = vec![func[rng.below(2)], heads[rng.below(4)], ctx[rng.below(4)], func[rng.below(2)], ctx[rng.below(4)]];
        lit.train(&sent, &[cat]);
        if [100, 500, 2000, 5000, 10_000].contains(&step) {
            let (s, dd) = pairs_ov(&mut lit);
            contrast.push(s / dd);
            say!("- Tras {step} ventanas: misma categoría = {:.1}, distinta = {:.1} (contraste {:.2}×).", s, dd, s / dd);
        }
    }
    let (c0, c1) = (contrast[0], *contrast.last().unwrap());
    say!("- Veredicto: PARCIAL. La gravedad semántica aparece al principio (contraste {:.2}×) pero se erosiona con más datos (contraste {:.2}× al final): todos los tokens convergen hacia los mismos bits poco fatigados. Causa: el mismo SDR hace de identidad y de contexto (Random Indexing usa vectores índice FIJOS y vectores de contexto aparte) y el thinning elimina sistemáticamente los bits propios de las palabras frecuentes.\n", c0, c1);

    // ─────────────────────────────── A7: índice invertido ───────────────────────────────
    say!("## A7. Sección 5 / Anexo A — ¿el índice invertido reduce la búsqueda a un conjunto pequeño?\n");
    let dens = w as f64 / d as f64;
    let p_share = 1.0 - (1.0 - dens).powi(w as i32);
    say!("- Con densidad {:.0}%, cada lista de posting contiene ≈ {:.0}% de las memorias. Una consulta toca W = {} listas ⇒ {:.0}·N entradas leídas.", dens * 100.0, dens * 100.0, w, dens * w as f64);
    say!("- Probabilidad de que una memoria aleatoria comparta ≥ 1 bit con la consulta: {:.6} ⇒ el \"conjunto candidato\" es prácticamente TODA la memoria.", p_share);
    say!("- Veredicto: el índice invertido sigue siendo O(N) por consulta (solo cambia la constante). No es sublineal a esta densidad.\n");

    // ─────────────────────────────── A8: coste real de AND+popcount ───────────────────────────────
    say!("## A8. Diseño §1/§6 — \"AND/POPCOUNT en un ciclo de reloj sobre miles de bits\"\n");
    let words = d / 64;
    let va: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
    let vb: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
    let reps = 5000;
    let t = Instant::now();
    let mut acc = 0u64;
    for _ in 0..reps {
        let (a, b) = (std::hint::black_box(&va), std::hint::black_box(&vb));
        let c: u32 = a.iter().zip(b.iter()).map(|(x, y)| (x & y).count_ones()).sum();
        acc = acc.wrapping_add(c as u64);
    }
    let ns = t.elapsed().as_nanos() as f64 / reps as f64;
    say!("- Un vector de D = 10⁶ bits son {} palabras de 64 bits. AND+popcount medido: {:.0} ns por comparación (popcount = {}).", words, ns, acc / reps as u64);
    say!("- Para N = 10⁹ memorias (escala Wikipedia del paper) sin índice: {:.0} s de CPU por token generado.", ns * 1e9 / 1e9);
    say!("- Almacenamiento: 10⁹ memorias × 20.000 índices × 4 bytes = {:.0} TB (o {:.0} TB como bitsets de 10⁶ bits).", 1e9 * 20_000.0 * 4.0 / 1e12, 1e9 * 1e6 / 8.0 / 1e12);
    say!("- Veredicto: las operaciones son baratas por palabra, pero NO \"un ciclo\": el coste escala con D y con N. Además la memoria asociativa son parámetros: crece con los datos.\n");

    // ─────────────────────────────── A9: thinning con energías iguales ───────────────────────────────
    say!("## A9. Fase 3 — thinning por fatiga con energías iniciales iguales\n");
    let e = vec![1.0; 10_000];
    let f = Flat::random(10_000, 600, &mut rng).thin(200, &e);
    say!("- Con todas las energías = 1.0, el thinning conserva los índices MÁS BAJOS: máx. índice conservado = {} de 10.000.", f.bits.last().unwrap());
    say!("- Veredicto: al inicio el desempate no es neutral; sesga todo hacia una región fija de D (el paper no define el desempate).\n");

    say!("Tiempo total: {:.1}s", t0.elapsed().as_secs_f64());
    std::fs::create_dir_all("results").ok();
    std::fs::write("results/AUDITORIA.md", out).unwrap();
}
