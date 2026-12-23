// Experimento 2: ¿la similitud por resonancia de SDRs mejora la TRN-LM jerárquica?
// Base = mejor estructura de lmmix (caracteres(8) + palabras + línea + inducción {2,4,6,10}, ventana 4000, α 0.02).
// Se añade un experto de CLASES (palabras anteriores → su clase cristalizada) y se compara contra el
// control negativo: clases ALEATORIAS con los mismos tamaños. Selección solo por val; test una vez.
use std::sync::Arc;
use std::time::Instant;
use trn_rs::lm2::{Chain, ChainLm, Mixture};
use trn_rs::sim::{self, Proj, SdrCfg, Weight};

fn main() {
    let t_all = Instant::now();
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone();
    alpha.sort_unstable();
    alpha.dedup();
    let mut idx = [0u8; 256];
    for (i, &c) in alpha.iter().enumerate() {
        idx[c as usize] = i as u8;
    }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let v = alpha.len();
    let n = text.len();
    let frac: f64 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let (tr_full, va) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    let tr = (tr_full as f64 * frac) as usize;
    println!("frac={frac} train=[0,{tr}) val=[{tr_full},{va}) test=[{va},{n})");
    let enc = |w: &str| sim::word_hash(&w.bytes().map(|c| idx[c as usize]).collect::<Vec<_>>());
    let dec = |h: u64, ws: &sim::WordSdrs| -> String {
        // recuperar la palabra (solo para mostrar): buscar en el texto de train
        let _ = ws;
        let toks = &text[..tr];
        let mut i = 0;
        while i < toks.len() {
            let isl = |c: u8| (alpha[c as usize] as char).is_ascii_alphabetic() || alpha[c as usize] == b'\'';
            if isl(toks[i]) {
                let s = i;
                while i < toks.len() && isl(toks[i]) {
                    i += 1;
                }
                if sim::word_hash(&toks[s..i]) == h {
                    return toks[s..i].iter().map(|&c| alpha[c as usize] as char).collect();
                }
            } else {
                i += 1;
            }
        }
        "?".into()
    };

    // ── 1. SDRs distribucionales ──
    let mut sdr_sets = vec![];
    let mh = SdrCfg { w: 1024, l: 256, weight: Weight::Ppmi, cds: 0.75, radius: 2, proj: Proj::MinHash };
    let cfgs = [
        ("PPMI+MinHash", 3u32, mh),
        ("PPMI+MinHash", 1, mh),
        ("√c·PPMI+MinHash", 3, SdrCfg { weight: Weight::SqrtPpmi, ..mh }),
        ("√c·PPMI+argmax", 3, SdrCfg { w: 1024, l: 4, weight: Weight::SqrtPpmi, proj: Proj::Argmax, ..mh }),
    ];
    for (name, min_count, cfg) in cfgs {
        let t0 = Instant::now();
        let ws = sim::build_sdrs(&text[..tr], &alpha, min_count, cfg);
        println!("SDRs {name} (cuenta ≥ {min_count}): {} palabras, {:.1}s (W={}, L={})", ws.words.len(), t0.elapsed().as_secs_f64(), cfg.w, cfg.l);
        sdr_sets.push((format!("{name}, cuenta ≥ {min_count}"), ws));
    }
    {
        let ws = &sdr_sets[0].1;
        println!("\nVecinos más resonantes ({}):", sdr_sets[0].0);
        for w in ["king", "love", "thou", "good", "death", "sweet", "Romeo", "go", "my", "blood"] {
            let nb = ws.neighbors(enc(w), 6);
            if nb.is_empty() {
                continue;
            }
            println!("  {w:>6}: {}", nb.iter().map(|(h, r)| format!("{}({r})", dec(*h, ws))).collect::<Vec<_>>().join(" "));
        }
    }

    // ── 2. base ──
    let t0 = Instant::now();
    let base: Vec<ChainLm> = [Chain::Chars(8), Chain::Words, Chain::Line].iter().map(|&c| ChainLm::fit(c, &text[..tr], &alpha, v)).collect();
    println!("\nbase ajustada en {:.1}s", t0.elapsed().as_secs_f64());
    let ind = vec![2usize, 4, 6, 10];
    let (win, a) = (4000usize, 0.02);
    let mut pool = base;
    let run_val = |extra: Vec<ChainLm>, pool: &mut Vec<ChainLm>| -> (f64, Vec<ChainLm>) {
        let k = extra.len();
        let mut ex = std::mem::take(pool);
        ex.extend(extra);
        let mut mx = Mixture::new(ex, ind.clone(), win, a, v);
        let (vb, _) = mx.run(&text, tr_full, va, &alpha, true);
        let mut ex = std::mem::take(&mut mx.experts);
        let extra = ex.split_off(ex.len() - k);
        *pool = ex;
        (vb, extra)
    };
    let (vbase, _) = run_val(vec![], &mut pool);
    println!("val base: {vbase:.4}");

    // ── 3. clases reales vs aleatorias ──
    println!("\n| SDR | clases | val (clases cristalizadas) | val (control aleatorio) | Δ real | Δ aleatorio |");
    println!("|---|---|---|---|---|---|");
    let mut best: (f64, usize, usize) = (vbase, usize::MAX, 0);
    let mut all = vec![];
    for (si, (mc, ws)) in sdr_sets.iter().enumerate() {
        for c in [16usize, 64, 256, 1024] {
            let t0 = Instant::now();
            let real = Arc::new(ws.crystallize(c, 15));
            let rnd = Arc::new(ws.random_like(&real, 7));
            let cr = t0.elapsed().as_secs_f64();
            let (vr, _) = run_val(vec![ChainLm::fit_classes(&text[..tr], &alpha, v, real)], &mut pool);
            let (vn, _) = run_val(vec![ChainLm::fit_classes(&text[..tr], &alpha, v, rnd)], &mut pool);
            println!("| {mc} | {c} | {vr:.4} | {vn:.4} | {:+.4} | {:+.4} |   (cristalización {cr:.1}s)", vr - vbase, vn - vbase);
            all.push((si, c, vr, vn));
            if vr < best.0 {
                best = (vr, si, c);
            }
        }
    }
    // dos granularidades a la vez (gruesa + fina), elegidas por val entre las anteriores
    let mut two = None;
    if best.1 != usize::MAX {
        let ws = &sdr_sets[best.1].1;
        for c2 in [16usize, 64, 256, 1024] {
            if c2 == best.2 {
                continue;
            }
            let (c_lo, c_hi) = (c2.min(best.2), c2.max(best.2));
            let e1 = ChainLm::fit_classes(&text[..tr], &alpha, v, Arc::new(ws.crystallize(c_lo, 15)));
            let e2 = ChainLm::fit_classes(&text[..tr], &alpha, v, Arc::new(ws.crystallize(c_hi, 15)));
            let (vb2, _) = run_val(vec![e1, e2], &mut pool);
            println!("dos granularidades {c_lo}+{c_hi} ({}): val {vb2:.4} ({:+.4})", sdr_sets[best.1].0, vb2 - vbase);
            if vb2 < best.0 && two.map_or(true, |(b, _, _): (f64, usize, usize)| vb2 < b) {
                two = Some((vb2, c_lo, c_hi));
            }
        }
    }

    // ── 4. test (una vez) para: base, mejor por val, y su control aleatorio ──
    let test = |extra: Vec<ChainLm>, pool: &mut Vec<ChainLm>| -> (f64, f64, f64) {
        let k = extra.len();
        let mut ex = std::mem::take(pool);
        ex.extend(extra);
        let mut mx = Mixture::new(ex, ind.clone(), win, a, v);
        let (vb, _) = mx.run(&text, tr_full, va, &alpha, true);
        mx.freeze_average();
        let (tb, ta) = mx.run(&text, va, n, &alpha, false);
        let mut ex = std::mem::take(&mut mx.experts);
        ex.truncate(ex.len() - k);
        *pool = ex;
        (vb, tb, ta)
    };
    println!("\n## TEST (pesos de mezcla congelados)");
    let (vb0, tb0, ta0) = test(vec![], &mut pool);
    println!("base:                                  val {vb0:.4} | TEST {tb0:.4} bpc, exactitud {:.1}%", 100.0 * ta0);
    if best.1 == usize::MAX {
        println!("Ninguna estructura con clases mejora la base en val → no hay nada que llevar a test.");
    } else {
        let ws = &sdr_sets[best.1].1;
        let (extra_r, extra_n, name) = match two {
            Some((_, lo, hi)) => {
                let r1 = Arc::new(ws.crystallize(lo, 15));
                let r2 = Arc::new(ws.crystallize(hi, 15));
                let n1 = Arc::new(ws.random_like(&r1, 7));
                let n2 = Arc::new(ws.random_like(&r2, 7));
                (
                    vec![ChainLm::fit_classes(&text[..tr], &alpha, v, r1), ChainLm::fit_classes(&text[..tr], &alpha, v, r2)],
                    vec![ChainLm::fit_classes(&text[..tr], &alpha, v, n1), ChainLm::fit_classes(&text[..tr], &alpha, v, n2)],
                    format!("clases {lo}+{hi}, {}", sdr_sets[best.1].0),
                )
            }
            None => {
                let r = Arc::new(ws.crystallize(best.2, 15));
                let nn = Arc::new(ws.random_like(&r, 7));
                (
                    vec![ChainLm::fit_classes(&text[..tr], &alpha, v, r)],
                    vec![ChainLm::fit_classes(&text[..tr], &alpha, v, nn)],
                    format!("clases {}, {}", best.2, sdr_sets[best.1].0),
                )
            }
        };
        let (vr, tr_b, tr_a) = test(extra_r, &mut pool);
        let (vn, tn_b, tn_a) = test(extra_n, &mut pool);
        println!("base + {name} (cristalizadas): val {vr:.4} | TEST {tr_b:.4} bpc, exactitud {:.1}%", 100.0 * tr_a);
        println!("base + {name} (ALEATORIAS):    val {vn:.4} | TEST {tn_b:.4} bpc, exactitud {:.1}%", 100.0 * tn_a);
        println!("Δ test cristalizadas vs base: {:+.4} bpc; aleatorias vs base: {:+.4} bpc", tr_b - tb0, tn_b - tb0);
    }
    // ejemplos de clases (las de tamaño medio, para ver qué cristalizó)
    let ws = &sdr_sets[0].1;
    let cl = ws.crystallize(256, 15);
    let mut by: std::collections::HashMap<u32, Vec<usize>> = Default::default();
    for (i, h) in ws.words.iter().enumerate() {
        by.entry(cl[h]).or_default().push(i);
    }
    let mut keys: Vec<u32> = by.keys().copied().collect();
    keys.sort_by_key(|k| std::cmp::Reverse(by[k].iter().map(|&i| ws.count[i]).sum::<u32>()));
    println!("\nEjemplos de clases cristalizadas (256 clases, {}; 8 palabras más frecuentes de cada una):", sdr_sets[0].0);
    for k in keys.iter().take(12) {
        let ws_: Vec<String> = by[k].iter().take(8).map(|&i| dec(ws.words[i], ws)).collect();
        println!("  [{:>4} palabras] {}", by[k].len(), ws_.join(" "));
    }
    let _ = all;
    println!("\ntiempo total: {:.0}s", t_all.elapsed().as_secs_f64());
}
