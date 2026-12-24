// Olvido por INFORMACIÓN (dejando uno fuera) frente a olvido por umbral de cuenta, en Tiny Shakespeare.
// Para cada θ (bits) se borran los contextos que aportan < θ bits; pesos de la mezcla aprendidos en val;
// test evaluado en cada punto de la curva (curva completa, sin selección sobre test).
use trn_rs::lm2::{Chain, ChainLm, Mixture};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let (v, n) = (alpha.len(), text.len());
    let (tr, va) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    let th = trn_rs::par::n_threads().min(6);
    let base: Vec<ChainLm> = [Chain::Chars(8), Chain::Words, Chain::Line].iter().map(|&c| ChainLm::fit(c, &text[..tr], &alpha, v)).collect();
    let t0 = std::time::Instant::now();
    let gains: Vec<Vec<Vec<f32>>> = base.iter().take(2).map(|e| e.info_gain(&text[..tr], &alpha, th)).collect();
    println!("información dejando uno fuera: {:.1}s", t0.elapsed().as_secs_f64());
    for (k, g) in gains.iter().enumerate() {
        for (j, gl) in g.iter().enumerate().skip(1) {
            let neg = gl.iter().filter(|&&x| x < 0.0).count();
            let zero = gl.iter().filter(|&&x| x == 0.0).count();
            println!("  experto {k} nivel {j}: {} contextos, {neg} con información < 0, {zero} = 0, total {:.0} bits", gl.len(), gl.iter().map(|&x| x as f64).sum::<f64>());
        }
    }
    println!("\n| θ (bits) | contextos | netras | memoria (MB) | val bpc | test bpc |");
    println!("|---|---|---|---|---|---|");
    for theta in [f32::NEG_INFINITY, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0] {
        let mut ex = base.clone();
        if theta > f32::NEG_INFINITY {
            for k in 0..2 { ex[k].prune_info(&gains[k], 1, theta); }
        }
        let ctx: usize = ex.iter().map(|e| e.n_contexts()).sum();
        let netras: usize = ex.iter().map(|e| e.n_entries()).sum();
        let mb = ex.iter().map(|e| e.bytes()).sum::<usize>() as f64 / 1e6;
        let mut mx = Mixture::new(ex, vec![2, 4, 6, 10], 4000, 0.02, v);
        let (vb, _) = mx.run(&text, tr, va, &alpha, true);
        mx.freeze_average();
        let (tb, _) = mx.run(&text, va, n, &alpha, false);
        let name = if theta == f32::NEG_INFINITY { "sin olvido".to_string() } else { format!("{theta}") };
        println!("| {name} | {ctx} | {netras} | {mb:.1} | {vb:.4} | {tb:.4} |");
    }
}
