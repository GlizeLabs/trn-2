// Diagnóstico de los SDRs distribucionales: vecinos por coseno exacto (referencia) vs por resonancia,
// para varias ponderaciones y tamaños. Métrica: solapamiento top-10 (resonancia vs coseno) en las 300 palabras más frecuentes.
use trn_rs::sim::{self, Proj, SdrCfg, Weight};
fn main() {
    let raw = std::fs::read("data/tinyshakespeare.txt").unwrap();
    let mut alpha = raw.clone(); alpha.sort_unstable(); alpha.dedup();
    let mut idx = [0u8; 256]; for (i, &c) in alpha.iter().enumerate() { idx[c as usize] = i as u8; }
    let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
    let tr = (text.len() as f64 * 0.855) as usize;
    let mut names = std::collections::HashMap::new();
    { let t = &text[..tr]; let mut i = 0; let isl = |c: u8| (alpha[c as usize] as char).is_ascii_alphabetic() || alpha[c as usize] == b'\'';
      while i < t.len() { if isl(t[i]) { let s = i; while i < t.len() && isl(t[i]) { i += 1; }
        names.entry(sim::word_hash(&t[s..i])).or_insert_with(|| t[s..i].iter().map(|&c| alpha[c as usize] as char).collect::<String>()); } else { i += 1; } } }
    let enc = |w: &str| sim::word_hash(&w.bytes().map(|c| idx[c as usize]).collect::<Vec<_>>());
    let probes = ["king", "love", "thou", "good", "death", "Romeo", "go", "my", "blood", "said"];
    for (weight, cds, radius) in [(Weight::Ppmi, 1.0, 2), (Weight::Ppmi, 0.75, 2), (Weight::SqrtPpmi, 0.75, 2), (Weight::CountPpmi, 0.75, 2), (Weight::SqrtPpmi, 0.75, 1)] {
        let base = SdrCfg { w: 256, l: 16, weight, cds, radius, proj: Proj::Argmax };
        let ws = sim::build_sdrs(&text[..tr], &alpha, 3, base);
        println!("\n=== {weight:?} cds={cds} radio={radius} — vecinos por COSENO exacto");
        for w in probes { let nb = ws.neighbors_cos(enc(w), 6); if nb.is_empty() { continue; }
            println!("  {w:>6}: {}", nb.iter().map(|(h, c)| format!("{}({c:.2})", names[h])).collect::<Vec<_>>().join(" ")); }
        for (w_, l_, proj) in [(256usize, 16usize, Proj::Argmax), (1024, 4, Proj::Argmax), (256, 256, Proj::MinHash), (1024, 256, Proj::MinHash)] {
            let ws = sim::build_sdrs(&text[..tr], &alpha, 3, SdrCfg { w: w_, l: l_, proj, ..base });
            let mut hit = 0usize;
            for i in 0..300 {
                let h = ws.words[i];
                let a: std::collections::HashSet<u64> = ws.neighbors(h, 10).into_iter().map(|x| x.0).collect();
                hit += ws.neighbors_cos(h, 10).iter().filter(|x| a.contains(&x.0)).count();
            }
            let nb = ws.neighbors(enc("king"), 6);
            println!("  {proj:?} W={w_:>4} L={l_:>3}: top-10 resonancia∩coseno = {:.1} %   king: {}", hit as f64 / 30.0,
                nb.iter().map(|(h, r)| format!("{}({r})", names[h])).collect::<Vec<_>>().join(" "));
        }
    }
}
