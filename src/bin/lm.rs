//! Duelo en lenguaje real: modelado de caracteres en Tiny Shakespeare.
//! TRN-LM (sin neuronas: memoria de contextos + Kneser-Ney + sonda de inducción) vs Transformer causal.
//!
//! División: 85,5 % train · 4,5 % val (selección de hiperparámetros) · 10 % test (final del texto).
//! Métrica principal: bits por carácter (bpc) en test. Uso:
//!   cargo run --release --bin lm -- [--budget SEGUNDOS] [--d 128] [--layers 4] [--ctx 64]
use std::fmt::Write as _;
use std::time::Instant;
use trn_rs::lm::{self, TrnLm};
use trn_rs::par::n_threads;
use trn_rs::rng::Rng;
use trn_rs::transformer::{self as tf, LmTrain, TfCfg, Transformer};

fn arg(args: &[String], k: &str, d: f64) -> f64 {
    args.iter().position(|a| a == k).map(|i| args[i + 1].parse().unwrap()).unwrap_or(d)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let budget = arg(&args, "--budget", 1800.0);
    let d = arg(&args, "--d", 128.0) as usize;
    let layers = arg(&args, "--layers", 4.0) as usize;
    let ctx = arg(&args, "--ctx", 64.0) as usize;
    let frac = arg(&args, "--frac", 1.0);
    let th = n_threads();
    let raw = std::fs::read("data/tinyshakespeare.txt").expect("falta data/tinyshakespeare.txt (ver README)");
    let mut alpha: Vec<u8> = raw.clone();
    alpha.sort_unstable();
    alpha.dedup();
    let mut idx = [0u8; 256];
    for (i, &c) in alpha.iter().enumerate() {
        idx[c as usize] = i as u8;
    }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let v = alpha.len();
    let n = text.len();
    let (tr_full, va_end) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    // con --frac < 1 se entrena solo con el PRIMER `frac` del tramo de train; val y test no cambian
    let tr_use = (tr_full as f64 * frac) as usize;
    let tr_end = tr_full;
    let decode = |s: &[u8]| -> String { s.iter().map(|&c| alpha[c as usize] as char).collect() };
    let mut md = String::new();
    macro_rules! say { ($($t:tt)*) => {{ let s = format!($($t)*); println!("{s}"); writeln!(md, "{s}").unwrap(); }} }
    say!("# Lenguaje real: Tiny Shakespeare (caracteres)\n");
    say!("Generado por `cargo run --release --bin lm -- --budget {budget} --d {d} --layers {layers} --ctx {ctx} --frac {frac}` con {th} hilos.\n");
    say!("Texto: {n} caracteres, vocabulario {v}. Train usado = [0, {tr_use}) ({:.0} % del tramo de train), val = [{tr_end}, {va_end}), test = [{va_end}, {n}).\n", 100.0 * frac);

    // ───────────────────────── TRN-LM ─────────────────────────
    say!("## TRN-LM (sin neuronas)\n");
    say!("| orden | descuento | entrenamiento (s) | contextos guardados | val bpc (sin sonda) |");
    say!("|---|---|---|---|---|");
    let mut best: Option<(f64, usize, TrnLm, f64)> = None;
    for order in [3usize, 4, 5, 6, 7, 8, 10] {
        for modified in [false, true] {
            let t0 = Instant::now();
            let mut m = TrnLm::new(order, v, 7);
            m.modified = modified;
            m.fit(&text[..tr_use]);
            let fit_s = t0.elapsed().as_secs_f64();
            let (bpc, _) = lm::evaluate(&m, &text, tr_end, va_end, 0.0, 3, 1);
            let entries: usize = (0..=order).map(|k| m.n_contexts(k)).sum();
            say!("| {order} | {} | {:.1} | {} | {:.4} |", if modified { "KN modificado" } else { "KN" }, fit_s, entries, bpc);
            if best.as_ref().map_or(true, |b| bpc < b.0) {
                best = Some((bpc, order, m, fit_s));
            }
        }
    }
    let (_, order, trn, fit_s) = best.unwrap();
    let kn_name = if trn.modified { "KN modificado" } else { "KN" };
    // sonda de inducción: λ, longitud de sufijo y ventana elegidos por val
    let mut bi = (f64::INFINITY, 0.0, 0usize, 0usize);
    for &m_suf in &[3usize, 5, 8] {
        for &win in &[1000usize, 4000] {
            for &lam in &[0.0, 0.03, 0.1, 0.2] {
                let (b, _) = lm::evaluate(&trn, &text, tr_end, va_end, lam, m_suf, win);
                if b < bi.0 {
                    bi = (b, lam, m_suf, win);
                }
            }
        }
    }
    let (_, lam, m_suf, win) = bi;
    say!("\nElegido por val: orden {order} ({kn_name}), sonda de inducción λ={lam}, sufijo {m_suf}, ventana {win} (val bpc {:.4}).", bi.0);
    let t0 = Instant::now();
    let (trn_bpc, trn_acc) = lm::evaluate(&trn, &text, va_end, n, lam, m_suf, win);
    let trn_eval_us = t0.elapsed().as_secs_f64() * 1e6 / (n - va_end) as f64;
    say!("**TRN-LM test: {:.4} bpc, exactitud top-1 {:.1} %**. Entrenamiento {:.1} s (1 hilo), inferencia {:.0} µs/carácter.\n", trn_bpc, 100.0 * trn_acc, fit_s, trn_eval_us);

    // ───────────────────────── Transformer ─────────────────────────
    say!("## Transformer causal\n");
    let cfg = TfCfg { vocab: v, n_out: v, max_len: ctx, d, heads: 4, layers, ff: 4 * d, causal: true, pool: false };
    let mut rng = Rng::new(11);
    let mut model = Transformer::new(cfg.clone(), &mut rng);
    let tt: Vec<usize> = text.iter().map(|&c| c as usize).collect();
    // estimar pasos para el presupuesto (para que el coseno termine a tiempo)
    let mut probe = Transformer::new(cfg.clone(), &mut Rng::new(12));
    let probe_tc = LmTrain { lr: 1e-3, batch: 32, steps: 5, warmup: 1, wd: 0.1, threads: th, time_budget: 0.0 };
    let (_, ps) = tf::train_lm(&mut probe, &tt[..tr_use], &probe_tc, 1, |_, _, _, _| {});
    let steps = ((budget / (ps / 5.0)) as usize).max(50);
    say!("Configuración: d={d}, {layers} capas, 4 cabezas, contexto {ctx}, {} parámetros. AdamW lr 1e-3, batch 32, wd 0.1, warmup 200, coseno. Pasos planificados: {steps} (presupuesto {budget:.0} s).\n", model.n_params());
    say!("| paso | tiempo (s) | loss train (nats) | val bpc |");
    say!("|---|---|---|---|");
    let tc = LmTrain { lr: 1e-3, batch: 32, steps, warmup: 200, wd: 0.1, threads: th, time_budget: budget };
    let eval_every = (steps / 12).max(25);
    let mut best_val = f64::INFINITY;
    let mut best_w = model.p.w.clone();
    let mut ema = 0.0;
    let mut curve: Vec<(usize, f64, f64)> = vec![];
    // Durante el entrenamiento se guardan copias de los pesos cada `eval_every` pasos y se evalúan al final.
    let mut snaps: Vec<(usize, f64, f64, Vec<trn_rs::ag::Mat>)> = vec![];
    let (done, train_s) = tf::train_lm(&mut model, &tt[..tr_use], &tc, 5, |step, loss, el, m| {
        ema = if step == 1 { loss } else { 0.98 * ema + 0.02 * loss };
        if step % eval_every == 0 {
            snaps.push((step, el, ema, m.p.w.clone()));
        }
    });
    let final_w = model.p.w.clone();
    let mut all = snaps;
    if all.last().map_or(true, |x| x.0 != done) {
        all.push((done, train_s, ema, final_w));
    }
    for (step, el, l, w) in all {
        model.p.w = w;
        let (vb, _) = tf::lm_eval(&model, &tt, tr_end, va_end, th);
        say!("| {step} | {el:.0} | {l:.3} | {vb:.4} |");
        curve.push((step, el, vb));
        if vb < best_val {
            best_val = vb;
            best_w = model.p.w.clone();
        }
    }
    model.p.w = best_w;
    let t0 = Instant::now();
    let (tf_bpc, tf_acc) = tf::lm_eval(&model, &tt, va_end, n, th);
    let tf_eval_us = t0.elapsed().as_secs_f64() * 1e6 * th as f64 / (n - va_end) as f64;
    say!("\n**Transformer test: {:.4} bpc, exactitud top-1 {:.1} %**. Entrenamiento {:.0} s con {th} hilos ({} pasos), inferencia ≈ {:.0} µs/carácter·hilo.\n", tf_bpc, 100.0 * tf_acc, train_s, done, tf_eval_us);

    // ───────────────────────── resumen ─────────────────────────
    say!("## Resumen\n");
    say!("| modelo | test bpc | exactitud top-1 | entrenamiento |");
    say!("|---|---|---|---|");
    say!("| TRN-LM (sin neuronas) | {:.4} | {:.1} % | {:.1} s · 1 hilo |", trn_bpc, 100.0 * trn_acc, fit_s);
    say!("| Transformer | {:.4} | {:.1} % | {:.0} s · {th} hilos |", tf_bpc, 100.0 * tf_acc, train_s);
    let cross = curve.iter().find(|c| c.2 < bi.0);
    match cross {
        Some((st, el, vb)) => say!("\nEl Transformer supera en val a la TRN-LM (val {:.4}) en el paso {st}, a los {el:.0} s (val {vb:.4}).", bi.0),
        None => say!("\nEl Transformer NO alcanzó en val a la TRN-LM (val {:.4}) dentro del presupuesto.", bi.0),
    }

    // ───────────────────────── muestras ─────────────────────────
    say!("\n## Muestras (temperatura 0.8, mismo prompt)\n");
    let prompt_txt = "ROMEO:\n";
    let prompt: Vec<u8> = prompt_txt.bytes().map(|c| idx[c as usize]).collect();
    let mut r1 = Rng::new(99);
    let s1 = lm::sample(&trn, &prompt, 400, 0.8, lam, m_suf, win, &mut r1);
    say!("**TRN-LM**\n\n```\n{}\n```\n", decode(&s1));
    let pu: Vec<usize> = prompt.iter().map(|&c| c as usize).collect();
    let mut r2 = Rng::new(99);
    let s2 = tf::lm_sample(&model, &pu, 400, 0.8, &mut r2);
    let s2b: Vec<u8> = s2.iter().map(|&c| c as u8).collect();
    say!("**Transformer**\n\n```\n{}\n```", decode(&s2b));
    std::fs::create_dir_all("results").ok();
    let out = args.iter().position(|a| a == "--out").map(|i| args[i + 1].clone()).unwrap_or("results/LM.md".into());
    std::fs::write(&out, md).unwrap();
}
