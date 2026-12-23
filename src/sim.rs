//! Similitud sin neuronas: SDRs distribucionales de palabras y clases cristalizadas por resonancia.
//!
//! 1. Cada token vecino (posición relativa p ∈ {−2,−1,+1,+2}) tiene un código segmentado fijo
//!    code(n) ⊛ P_p (W segmentos × L índices), generado por hash.
//! 2. El SDR de una palabra w es la superposición de los códigos de sus vecinos ponderada por
//!    PPMI(w; p, n) — solo cuentas —, reducida a un índice por segmento (argmax = bundling por mayoría
//!    ponderada).
//! 3. Similitud = resonancia = nº de segmentos coincidentes (azar ≈ W/L).
//! 4. Clases: "cristalización" iterativa — asignar cada palabra al centroide más resonante y rehacer
//!    cada centroide por mayoría (moda) por segmento. Sin gradientes ni pesos ajustados por error.
use crate::rng::{hash64, Rng};
use std::collections::HashMap;

/// Configuración del SDR distribucional.
#[derive(Clone, Copy, Debug)]
pub struct SdrCfg {
    /// nº de segmentos
    pub w: usize,
    /// índices por segmento
    pub l: usize,
    /// peso de cada (vecino, posición): ver `Weight`
    pub weight: Weight,
    /// suavizado de la distribución de contextos en PPMI (0.75 = Levy y Goldberg 2015; 1 = sin suavizar)
    pub cds: f64,
    /// radio de la ventana de vecinos (1 → ±1, 2 → ±1, ±2)
    pub radius: i64,
    /// cómo se reduce cada segmento a un índice
    pub proj: Proj,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Proj {
    /// suma ponderada de los códigos de los vecinos y argmax por segmento (bundling por mayoría)
    Argmax,
    /// MinHash ponderado (carrera exponencial): en cada segmento gana el vecino n que minimiza
    /// E_s(n)/peso(n), E ~ Exp(1) fijado por hash, y se guarda su código. P(coincidir en un segmento)
    /// = Jaccard ponderada (probabilística) + 1/L por colisión de códigos.
    MinHash,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weight {
    /// PPMI pura (favorece vecinos raros)
    Ppmi,
    /// cuenta × PPMI (el vecino debe ser a la vez informativo y frecuente)
    CountPpmi,
    /// √cuenta × PPMI
    SqrtPpmi,
}
impl Default for SdrCfg {
    fn default() -> Self {
        SdrCfg { w: 256, l: 256, weight: Weight::Ppmi, cds: 0.75, radius: 2, proj: Proj::MinHash }
    }
}

/// Hash de una palabra (secuencia de símbolos), el mismo que usan las cadenas de contexto.
pub fn word_hash(s: &[u8]) -> u64 {
    hash64(s.iter().fold(11u64, |h, &c| hash64(h ^ c as u64)))
}

fn is_letter(c: u8, alpha: &[u8]) -> bool {
    (alpha[c as usize] as char).is_ascii_alphabetic() || alpha[c as usize] == b'\''
}

/// Tokens: (hash, es_palabra). Palabras = tramos de letras; cada signo no-espacio es su propio token.
pub fn tokenize(text: &[u8], alpha: &[u8]) -> Vec<(u64, bool)> {
    let mut out = vec![];
    let mut i = 0;
    while i < text.len() {
        if is_letter(text[i], alpha) {
            let s = i;
            while i < text.len() && is_letter(text[i], alpha) {
                i += 1;
            }
            out.push((word_hash(&text[s..i]), true));
        } else {
            if alpha[text[i] as usize] != b' ' {
                out.push((0xF00D ^ (text[i] as u64) << 8, false));
            }
            i += 1;
        }
    }
    out
}

pub struct WordSdrs {
    pub cfg: SdrCfg,
    pub words: Vec<u64>,
    pub count: Vec<u32>,
    /// SDR de cada palabra: `cfg.w` índices en [0, cfg.l)
    pub sdr: Vec<Vec<u8>>,
    pub index: HashMap<u64, usize>,
    /// vector ponderado exacto (vecino, posición) → peso, para comparar con el coseno sin proyección
    pub vecs: Vec<HashMap<(i64, u64), f64>>,
}

fn code(n: u64, p: i64, s: usize, l: usize) -> u8 {
    (hash64(n ^ ((p + 8) as u64) << 52 ^ (s as u64) << 40) % l as u64) as u8
}

/// SDRs distribucionales de todas las palabras con cuenta ≥ `min_count` en `text`.
pub fn build_sdrs(text: &[u8], alpha: &[u8], min_count: u32, cfg: SdrCfg) -> WordSdrs {
    let (w_, l_) = (cfg.w, cfg.l);
    let toks = tokenize(text, alpha);
    let mut wc: HashMap<u64, u32> = HashMap::new();
    for &(h, w) in &toks {
        if w {
            *wc.entry(h).or_default() += 1;
        }
    }
    let mut words: Vec<u64> = wc.iter().filter(|(_, &c)| c >= min_count).map(|(&h, _)| h).collect();
    words.sort_by_key(|h| (std::cmp::Reverse(wc[h]), *h));
    let index: HashMap<u64, usize> = words.iter().enumerate().map(|(i, &h)| (h, i)).collect();
    // cuentas conjuntas (palabra, posición, vecino) y marginales
    let mut joint: Vec<HashMap<(i64, u64), u32>> = vec![HashMap::new(); words.len()];
    let mut ctx_c: HashMap<(i64, u64), u32> = HashMap::new();
    let mut total = 0u64;
    for i in 0..toks.len() {
        let Some(&wi) = (toks[i].1).then(|| index.get(&toks[i].0)).flatten() else { continue };
        for p in (-cfg.radius..=cfg.radius).filter(|&p| p != 0) {
            let j = i as i64 + p;
            if j < 0 || j >= toks.len() as i64 {
                continue;
            }
            let key = (p, toks[j as usize].0);
            *joint[wi].entry(key).or_default() += 1;
            *ctx_c.entry(key).or_default() += 1;
            total += 1;
        }
    }
    let _ = total;
    // distribución de contextos suavizada: P_α(c) = #c^α / Σ #c'^α
    let z_ctx: f64 = ctx_c.values().map(|&c| (c as f64).powf(cfg.cds)).sum();
    let mut sdr = vec![vec![0u8; w_]; words.len()];
    let mut vecs = vec![HashMap::new(); words.len()];
    let mut acc = vec![0f64; w_ * l_];
    for (wi, jm) in joint.iter().enumerate() {
        acc.iter_mut().for_each(|x| *x = 0.0);
        let cw: f64 = jm.values().map(|&c| c as f64).sum();
        for (&(p, n), &c) in jm {
            let pc = (ctx_c[&(p, n)] as f64).powf(cfg.cds) / z_ctx;
            let pmi = ((c as f64 / cw) / pc).ln();
            if pmi <= 0.0 {
                continue;
            }
            let wt = match cfg.weight {
                Weight::Ppmi => pmi,
                Weight::CountPpmi => c as f64 * pmi,
                Weight::SqrtPpmi => (c as f64).sqrt() * pmi,
            };
            vecs[wi].insert((p, n), wt);
            if cfg.proj == Proj::Argmax {
                for s in 0..w_ {
                    acc[s * l_ + code(n, p, s, l_) as usize] += wt;
                }
            }
        }
        if cfg.proj == Proj::MinHash {
            let mut best = vec![(f64::INFINITY, 0u8); w_];
            for (&(p, n), &wt) in &vecs[wi] {
                for s in 0..w_ {
                    // E ~ Exp(1) determinista a partir del hash de (vecino, posición, segmento)
                    let h = hash64(n ^ ((p + 8) as u64) << 52 ^ (s as u64) << 40 ^ 0x5EED);
                    let u = ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                    let x = -u.ln() / wt;
                    if x < best[s].0 {
                        best[s] = (x, code(n, p, s, l_));
                    }
                }
            }
            for s in 0..w_ {
                sdr[wi][s] = best[s].1;
            }
            continue;
        }
        for s in 0..w_ {
            let row = &acc[s * l_..(s + 1) * l_];
            let mut best = 0;
            for j in 1..l_ {
                if row[j] > row[best] {
                    best = j;
                }
            }
            sdr[wi][s] = best as u8;
        }
    }
    let count = words.iter().map(|h| wc[h]).collect();
    WordSdrs { cfg, words, count, sdr, index, vecs }
}

#[inline]
pub fn resonance(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as u32
}

impl WordSdrs {
    /// Coseno exacto entre los vectores ponderados (referencia sin proyección a SDR).
    pub fn cosine(&self, i: usize, j: usize) -> f64 {
        let (a, b) = (&self.vecs[i], &self.vecs[j]);
        let (a, b) = if a.len() < b.len() { (a, b) } else { (b, a) };
        let dot: f64 = a.iter().filter_map(|(k, x)| b.get(k).map(|y| x * y)).sum();
        let na: f64 = a.values().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.values().map(|x| x * x).sum::<f64>().sqrt();
        if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
    }
    /// Las k palabras más cercanas por coseno exacto.
    pub fn neighbors_cos(&self, w: u64, k: usize) -> Vec<(u64, f64)> {
        let Some(&i) = self.index.get(&w) else { return vec![] };
        let mut v: Vec<(u64, f64)> = (0..self.words.len()).filter(|&j| j != i).map(|j| (self.words[j], self.cosine(i, j))).collect();
        v.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
        v.truncate(k);
        v
    }
    /// Las k palabras más resonantes con `w` (excluida ella misma).
    pub fn neighbors(&self, w: u64, k: usize) -> Vec<(u64, u32)> {
        let Some(&i) = self.index.get(&w) else { return vec![] };
        let mut v: Vec<(u64, u32)> =
            (0..self.words.len()).filter(|&j| j != i).map(|j| (self.words[j], resonance(&self.sdr[i], &self.sdr[j]))).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        v.truncate(k);
        v
    }

    /// Cristaliza `c` clases por resonancia. Devuelve palabra → clase.
    pub fn crystallize(&self, c: usize, iters: usize) -> HashMap<u64, u32> {
        let n = self.words.len();
        let c = c.min(n);
        // inicialización por punto más lejano entre las palabras más frecuentes
        let pool = (20 * c).min(n);
        let (w_, l_) = (self.cfg.w, self.cfg.l);
        let mut cent: Vec<Vec<u8>> = vec![self.sdr[0].clone()];
        let mut maxres: Vec<u32> = (0..pool).map(|j| resonance(&self.sdr[0], &self.sdr[j])).collect();
        while cent.len() < c {
            let j = (0..pool).min_by_key(|&j| (maxres[j], j)).unwrap();
            cent.push(self.sdr[j].clone());
            for q in 0..pool {
                maxres[q] = maxres[q].max(resonance(&self.sdr[j], &self.sdr[q]));
            }
            maxres[j] = u32::MAX;
        }
        let mut asg = vec![0u32; n];
        for _ in 0..iters {
            let mut changed = 0;
            for i in 0..n {
                let mut best = (0u32, 0u32);
                for (k, ce) in cent.iter().enumerate() {
                    let r = resonance(&self.sdr[i], ce);
                    if r > best.0 {
                        best = (r, k as u32);
                    }
                }
                if asg[i] != best.1 {
                    changed += 1;
                }
                asg[i] = best.1;
            }
            // centroide = moda por segmento de sus miembros (buffer de L cuentas reutilizado)
            let mut members: Vec<Vec<usize>> = vec![vec![]; c];
            for i in 0..n {
                members[asg[i] as usize].push(i);
            }
            let mut cnt = vec![0u32; l_];
            for k in 0..c {
                if members[k].is_empty() {
                    continue;
                }
                for s in 0..w_ {
                    for &i in &members[k] {
                        cnt[self.sdr[i][s] as usize] += 1;
                    }
                    let mut b = 0;
                    for j in 1..l_ {
                        if cnt[j] > cnt[b] {
                            b = j;
                        }
                    }
                    for &i in &members[k] {
                        cnt[self.sdr[i][s] as usize] = 0;
                    }
                    cent[k][s] = b as u8;
                }
            }
            if changed == 0 {
                break;
            }
        }
        self.words.iter().zip(&asg).map(|(&h, &k)| (h, k)).collect()
    }

    /// Control negativo: clases aleatorias con los MISMOS tamaños que `real`.
    pub fn random_like(&self, real: &HashMap<u64, u32>, seed: u64) -> HashMap<u64, u32> {
        let mut labels: Vec<u32> = self.words.iter().map(|h| real[h]).collect();
        let mut rng = Rng::new(seed);
        for i in (1..labels.len()).rev() {
            let j = rng.below(i + 1);
            labels.swap(i, j);
        }
        self.words.iter().zip(labels).map(|(&h, k)| (h, k)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributional_sdrs_group_substitutable_words() {
        // "cat"/"dog" aparecen en los mismos contextos; "ran"/"sat" en otros
        let mut s = String::new();
        let mut r = Rng::new(3);
        for _ in 0..400 {
            let a = ["cat", "dog"][r.below(2)];
            let v = ["ran", "sat"][r.below(2)];
            let o = ["home", "there"][r.below(2)];
            s.push_str(&format!("the {a} {v} {o} .\n"));
        }
        let raw = s.into_bytes();
        let mut alpha = raw.clone();
        alpha.sort_unstable();
        alpha.dedup();
        let mut idx = [0u8; 256];
        for (i, &c) in alpha.iter().enumerate() {
            idx[c as usize] = i as u8;
        }
        let text: Vec<u8> = raw.iter().map(|&c| idx[c as usize]).collect();
        let enc = |w: &str| word_hash(&w.bytes().map(|c| idx[c as usize]).collect::<Vec<_>>());
        let ws = build_sdrs(&text, &alpha, 1, SdrCfg::default());
        let g = |a: &str, b: &str| resonance(&ws.sdr[ws.index[&enc(a)]], &ws.sdr[ws.index[&enc(b)]]);
        assert!(g("cat", "dog") > 3 * g("cat", "ran"), "cat~dog {} vs cat~ran {}", g("cat", "dog"), g("cat", "ran"));
        assert!(g("ran", "sat") > 3 * g("ran", "home"));
        let cls = ws.crystallize(4, 20);
        assert_eq!(cls[&enc("cat")], cls[&enc("dog")]);
        assert_eq!(cls[&enc("ran")], cls[&enc("sat")]);
        assert_ne!(cls[&enc("cat")], cls[&enc("ran")]);
        // el control aleatorio conserva tamaños
        let rnd = ws.random_like(&cls, 1);
        let mut a: Vec<u32> = cls.values().copied().collect();
        let mut b: Vec<u32> = rnd.values().copied().collect();
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }
}
