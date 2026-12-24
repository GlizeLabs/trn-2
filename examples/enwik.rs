// TRN-LM jerárquica en enwik8 (100 MB de Wikipedia; split estándar 90 / 5 / 5 MB).
// Estructura de Tiny Shakespeare (caracteres(k) + palabras + línea + inducción {2,4,6,10}, ventana 4000, α 0.02),
// con olvido durante la construcción. Pesos de la mezcla aprendidos en val; test evaluado una vez.
// Uso: enwik [--train-mb 90] [--order 8] [--prune-from 5] [--tau 2] [--threads 6] [--val-mb 5] [--test-mb 5]
//             [--long 24,12] [--depth] [--sse] [--no-test]   (--long: inducción de largo alcance con esas longitudes mínimas)
use std::time::Instant;
use trn_rs::lm2::{Chain, ChainLm, LongInd, Mixture};
fn arg(a: &[String], k: &str, d: f64) -> f64 {
    a.iter().position(|x| x == k).map(|i| a[i + 1].parse().unwrap()).unwrap_or(d)
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mb = 1_000_000f64;
    let (train, order) = ((arg(&a, "--train-mb", 90.0) * mb) as usize, arg(&a, "--order", 8.0) as usize);
    let (pfrom, tau, th) = (arg(&a, "--prune-from", 5.0) as usize, arg(&a, "--tau", 2.0) as u32, arg(&a, "--threads", 6.0) as usize);
    let (val_n, test_n) = ((arg(&a, "--val-mb", 5.0) * mb) as usize, (arg(&a, "--test-mb", 5.0) * mb) as usize);
    let raw = std::fs::read("data/enwik8").expect("falta data/enwik8");
    assert_eq!(raw.len(), 100_000_000);
    let mut alpha = raw.clone();
    alpha.sort_unstable();
    alpha.dedup();
    let mut idx = [0u8; 256];
    for (i, &c) in alpha.iter().enumerate() {
        idx[c as usize] = i as u8;
    }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    drop(raw);
    let v = alpha.len();
    let (va, te) = (90_000_000usize, 95_000_000usize);
    assert!(train <= va);
    println!("enwik8: vocabulario {v}; train = [0, {train}), val = [{va}, {}), test = [{te}, {})", va + val_n, te + test_n);
    println!("caracteres({order}) + palabras + línea; olvido: niveles ≥ {pfrom} (caracteres) y ≥ 2 (palabras), cuenta < {tau}; {th} hilos");
    let t0 = Instant::now();
    let mut ex = vec![];
    for (c, pf) in [(Chain::Chars(order), pfrom), (Chain::Words, 2), (Chain::Line, usize::MAX)] {
        let t1 = Instant::now();
        let m = ChainLm::fit_big(c, &text[..train], &alpha, v, (pf, tau), th);
        println!("  {c:?}: {} contextos, {} netras, {:.1} MB, {:.0}s", m.n_contexts(), m.n_entries(), m.bytes() as f64 / 1e6, t1.elapsed().as_secs_f64());
        ex.push(m);
    }
    let fit_s = t0.elapsed().as_secs_f64();
    let bytes: usize = ex.iter().map(|e| e.bytes()).sum();
    println!("memoria de surcos: {:.1} MB; ajuste {fit_s:.0}s", bytes as f64 / 1e6);
    // variantes de la mezcla, separadas por ';' (p. ej. "base;long=24,12+sse"); todas sobre los MISMOS expertos.
    let spec = a.iter().position(|x| x == "--variants").map(|i| a[i + 1].clone()).unwrap_or("base".into());
    let no_test = a.iter().any(|x| x == "--no-test");
    let variants: Vec<String> = spec.split(';').map(|x| x.to_string()).collect();
    let build = |name: &str| -> Mixture {
        let (mut alpha_share, mut win) = (0.02, 4000usize);
        let (mut long, mut sse, mut depth) = (None, false, false);
        for tok in name.split('+') {
            if let Some(ms) = tok.strip_prefix("long=") {
                long = Some(ms.split(',').map(|x| x.parse::<usize>().unwrap()).collect::<Vec<_>>());
            } else if let Some(x) = tok.strip_prefix("a=") {
                alpha_share = x.parse().unwrap();
            } else if let Some(x) = tok.strip_prefix("w=") {
                win = x.parse().unwrap();
            } else if tok == "sse" {
                sse = true;
            } else if tok == "depth" {
                depth = true;
            } else {
                assert_eq!(tok, "base", "variante desconocida: {tok}");
            }
        }
        let mut mx = Mixture::new(ex.clone(), vec![2, 4, 6, 10], win, alpha_share, v);
        if let Some(ms) = long {
            mx = mx.with_long(LongInd::new(ms, 22), &text, va);
        }
        if depth {
            mx = mx.with_depth();
        }
        if sse {
            mx = mx.with_sse();
        }
        mx
    };
    // val de todas las variantes en paralelo (1 hilo cada una; los pesos se aprenden secuencialmente en val)
    let t1 = Instant::now();
    let mut done: Vec<(String, f64, Mixture)> = trn_rs::par::par_map(&variants, variants.len(), |name| {
        let mut mx = build(name);
        let (vb, acc) = mx.run(&text, va, va + val_n, &alpha, true);
        println!("[{name}] val {vb:.4} bpc (exactitud {:.1} %)", 100.0 * acc);
        (name.clone(), vb, mx)
    });
    println!("val de {} variantes: {:.0}s", done.len(), t1.elapsed().as_secs_f64());
    if no_test {
        return;
    }
    // test UNA vez: la primera variante (referencia) y la mejor por val
    let best = (0..done.len()).min_by(|&i, &j| done[i].1.partial_cmp(&done[j].1).unwrap()).unwrap();
    println!("elegida por val: [{}] (val {:.4})", done[best].0, done[best].1);
    let mut chosen: Vec<(String, f64, Mixture)> = vec![done.swap_remove(best)];
    if best != 0 {
        chosen.push(done.swap_remove(0));
    }
    drop(done);
    let t1 = Instant::now();
    let res: Vec<(f64, f64)> = std::thread::scope(|sc| {
        let hs: Vec<_> = chosen
            .iter_mut()
            .map(|c| {
                let (text, alpha) = (&text, &alpha);
                let mx = &mut c.2;
                sc.spawn(move || {
                    mx.freeze_average();
                    mx.run(text, te, te + test_n, alpha, false)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let us = t1.elapsed().as_secs_f64() * 1e6 / test_n as f64;
    for (i, (tb, ta)) in res.into_iter().enumerate() {
        println!("[{}] **TEST {tb:.4} bpc, exactitud {:.1} %** (≈ {us:.0} µs/carácter·hilo)", chosen[i].0, 100.0 * ta);
    }
}
