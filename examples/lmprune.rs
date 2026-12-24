// Olvido de surcos débiles: ¿cuánta memoria se puede quitar a la TRN-LM jerárquica y cuánto cuesta en bpc?
// Base = caracteres(8) + palabras + línea + inducción {2,4,6,10}, ventana 4000, α 0.02 (lmmix).
// Regla: en caracteres, niveles ≥ L, y en palabras, niveles ≥ 2, se borran los contextos vistos < τ veces.
// Para cada (L, τ) se aprenden los pesos de la mezcla en val y se evalúa test una vez (curva completa, sin selección).
use std::time::Instant;
use trn_rs::lm2::{Chain, ChainLm, Mixture};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let (v, n) = (alpha.len(), text.len());
    let (tr, va) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    let base: Vec<ChainLm> = [Chain::Chars(8), Chain::Words, Chain::Line].iter().map(|&c| ChainLm::fit(c, &text[..tr], &alpha, v)).collect();
    let mb = |ex: &[ChainLm]| ex.iter().map(|e| e.bytes()).sum::<usize>() as f64 / 1e6;
    println!("| caracteres: niveles ≥ L | τ (cuenta mínima) | contextos | netras | memoria (MB) | val bpc | test bpc |");
    println!("|---|---|---|---|---|---|---|");
    let mut cfgs = vec![(99usize, 1u32)];
    for l in [3usize, 5, 7] { for t in [2u32, 3, 5, 10] { cfgs.push((l, t)); } }
    for (l, tau) in cfgs {
        let t0 = Instant::now();
        let mut ex = base.clone();
        if l < 99 {
            ex[0].prune_min_total(l, tau);
            ex[1].prune_min_total(2, tau);
        }
        let ctx: usize = ex.iter().map(|e| e.n_contexts()).sum();
        let netras: usize = ex.iter().map(|e| e.n_entries()).sum();
        let m = mb(&ex);
        let mut mx = Mixture::new(ex, vec![2, 4, 6, 10], 4000, 0.02, v);
        let (vb, _) = mx.run(&text, tr, va, &alpha, true);
        mx.freeze_average();
        let (tb, _) = mx.run(&text, va, n, &alpha, false);
        let name = if l == 99 { "sin olvido".to_string() } else { l.to_string() };
        println!("| {name} | {tau} | {ctx} | {netras} | {m:.1} | {vb:.4} | {tb:.4} |   ({:.0}s)", t0.elapsed().as_secs_f64());
    }
}
