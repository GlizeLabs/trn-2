// Inducción de largo alcance en Tiny Shakespeare: base de lmmix ± LongInd (índice de tamaño fijo sobre todo
// lo leído). Las longitudes mínimas se eligen por val; test una vez para la base y para la elegida.
use trn_rs::lm2::{Chain, ChainLm, LongInd, Mixture};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let (v, n) = (alpha.len(), text.len());
    let (tr, va) = ((n as f64 * 0.855) as usize, (n as f64 * 0.9) as usize);
    let base: Vec<ChainLm> = [Chain::Chars(8), Chain::Words, Chain::Line].iter().map(|&c| ChainLm::fit(c, &text[..tr], &alpha, v)).collect();
    let run = |ms: Option<Vec<usize>>, test: bool| -> (f64, f64) {
        let mut mx = Mixture::new(base.clone(), vec![2, 4, 6, 10], 4000, 0.02, v);
        if let Some(ms) = ms { mx = mx.with_long(LongInd::new(ms, 22), &text, tr); }
        let (vb, _) = mx.run(&text, tr, va, &alpha, true);
        if !test { return (vb, f64::NAN); }
        mx.freeze_average();
        (vb, mx.run(&text, va, n, &alpha, false).0)
    };
    let (vb0, _) = run(None, false);
    println!("base: val {vb0:.4}");
    let mut best = (vb0, None);
    for ms in [vec![6], vec![12], vec![24], vec![12, 6], vec![24, 12], vec![32, 16, 8], vec![24, 12, 6]] {
        let (vb, _) = run(Some(ms.clone()), false);
        println!("long {ms:?}: val {vb:.4} ({:+.4})", vb - vb0);
        if vb < best.0 { best = (vb, Some(ms)); }
    }
    let (_, tb0) = run(None, true);
    println!("TEST base: {tb0:.4}");
    if let Some(ms) = best.1.clone() {
        let (vb, tb) = run(Some(ms.clone()), true);
        println!("TEST base + long {ms:?} (elegido por val {vb:.4}): {tb:.4} ({:+.4})", tb - tb0);
    }
}
