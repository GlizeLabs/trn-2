// Memoria de la TRN-LM jerárquica (caracteres(8) + palabras + línea) ajustada en [0, 85,5 %):
// número de contextos y de pares (símbolo, cuenta). El pico de RAM del proceso se mide desde fuera (/usr/bin/time -v).
use trn_rs::lm2::{Chain, ChainLm};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let tr = (text.len() as f64 * 0.855) as usize;
    let mut tot = (0, 0, 0);
    for c in [Chain::Chars(8), Chain::Words, Chain::Line] {
        let t0 = std::time::Instant::now();
        let m = ChainLm::fit(c, &text[..tr], &alpha, alpha.len());
        let (k, e, b) = (m.n_contexts(), m.n_entries(), m.bytes());
        println!("{c:?}: {k} contextos, {e} pares (símbolo, cuenta), {:.1} MB, ajuste {:.1}s", b as f64 / 1e6, t0.elapsed().as_secs_f64());
        tot = (tot.0 + k, tot.1 + e, tot.2 + b);
        std::mem::forget(m); // se mantienen vivos los tres, como en la mezcla
    }
    println!("total: {} contextos, {} pares, {:.1} MB ({:.1} bytes/contexto)", tot.0, tot.1, tot.2 as f64 / 1e6, tot.2 as f64 / tot.0 as f64);
}
