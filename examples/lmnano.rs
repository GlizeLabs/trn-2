// TRN jerárquica con el MISMO train que nanoGPT ([0, 90 %)), sin mirar test:
// 1) memorias con [0, 85.5 %) y pesos de mezcla aprendidos en val (como en lmmix);
// 2) se rehacen las memorias con [0, 90 %) (val incluido), se conservan los pesos congelados y se evalúa test UNA vez.
use trn_rs::lm2::{Chain, ChainLm, Mixture};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let (v, n) = (alpha.len(), text.len());
    let (tr, va) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    let chains = [Chain::Chars(8), Chain::Words, Chain::Line];
    let fit = |end: usize| chains.iter().map(|&c| ChainLm::fit(c, &text[..end], &alpha, v)).collect::<Vec<_>>();
    let mut mx = Mixture::new(fit(tr), vec![2, 4, 6, 10], 4000, 0.02, v);
    let (vb, _) = mx.run(&text, tr, va, &alpha, true);
    mx.freeze_average();
    let (t85, a85) = mx.run(&text, va, n, &alpha, false);
    println!("memorias [0,85.5%): val {vb:.4} | TEST {t85:.4} bpc, exactitud {:.1}%", 100.0 * a85);
    mx.experts = fit(va);
    let (t90, a90) = mx.run(&text, va, n, &alpha, false);
    println!("memorias [0,90%) (train de nanoGPT), mismos pesos: TEST {t90:.4} bpc, exactitud {:.1}%", 100.0 * a90);
}
