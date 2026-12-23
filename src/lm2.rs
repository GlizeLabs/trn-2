//! TRN-LM jerárquica ("estructura superior", sin neuronas).
//!
//! Varias memorias de contexto (expertos), cada una una CADENA de contextos anidados
//! (del más general al más específico) con suavizado Kneser-Ney interpolado:
//!   * caracteres: sufijos de longitud 0..=k
//!   * palabras:   prefijo de la palabra actual → + palabra anterior → + las dos anteriores
//!   * línea:      columna (agrupada) → + último carácter → + dos últimos
//!   * salto:      c_{t-2} → c_{t-3}c_{t-2} → c_{t-4}c_{t-3}c_{t-2}  (ignora c_{t-1})
//!   * clases:     prefijo → + clase(palabra anterior) → + clase de las dos anteriores, con clases
//!                 cristalizadas por resonancia de SDRs distribucionales (ver `sim.rs`)
//!   * inducción:  qué siguió al sufijo actual (m = 2, 4, 6, 10) en el texto reciente
//! Las claves de contexto son SDRs segmentados ligados (⊛) y permutados (ρ), direccionados por hash.
//! Mezcla: bayesiana con "fixed share" (w_i ← w_i·p_i(x), luego (1−α)w + α/N), con un juego de pesos
//! por SELECTOR de contexto (clase del último carácter × si el contexto largo de caracteres se vio).
//! Sin gradientes: los pesos son probabilidades posteriores.
use crate::rng::hash64;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Palabra (hash) → clase.
pub type ClassMap = Arc<HashMap<u64, u32>>;

#[derive(Clone, Default, Debug)]
struct Counts {
    next: Vec<(u8, u32)>,
    total: u32,
}
impl Counts {
    fn add(&mut self, c: u8) {
        self.total += 1;
        for e in self.next.iter_mut() {
            if e.0 == c {
                e.1 += 1;
                return;
            }
        }
        self.next.push((c, 1));
    }
}

/// Tipo de cadena de contextos.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Chain {
    Chars(usize),
    Words,
    Line,
    Skip,
    /// palabras anteriores sustituidas por su clase (requiere `ClassMap`)
    Classes,
}

/// Clave de un contexto: hash de los segmentos de un SDR ligado (equivalente a hashear la tupla).
fn key_of(tag: u64, parts: &[u64]) -> u64 {
    // SDR segmentado de 16 segmentos × 1024: cada parte se liga con una rotación distinta.
    const W: usize = 16;
    const L: u64 = 1024;
    let mut seg = [0u64; W];
    for s in 0..W {
        seg[s] = hash64(tag ^ (s as u64).wrapping_mul(0x9E37)) % L;
    }
    for (r, &p) in parts.iter().enumerate() {
        for s in 0..W {
            // binding modular con el símbolo p permutado r posiciones
            let sp = (s + r) % W;
            seg[s] = (seg[s] + hash64(p ^ (sp as u64) << 40) % L) % L;
        }
    }
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for v in seg {
        h = hash64(h ^ v);
    }
    h
}

fn is_letter(c: u8, alpha: &[u8]) -> bool {
    (alpha[c as usize] as char).is_ascii_alphabetic() || alpha[c as usize] == b'\''
}

/// Contextos (de general a específico) de la cadena `ch` para predecir text[t] a partir de text[..t].
/// Nivel 0 es siempre el contexto vacío de la cadena.
pub fn contexts(ch: Chain, text: &[u8], t: usize, alpha: &[u8], cls: Option<&HashMap<u64, u32>>) -> Vec<u64> {
    let tag = match ch {
        Chain::Chars(_) => 1,
        Chain::Words => 2,
        Chain::Line => 3,
        Chain::Skip => 4,
        Chain::Classes => 5,
    } << 56;
    let mut out = vec![key_of(tag, &[])];
    match ch {
        Chain::Chars(k) => {
            for n in 1..=k.min(t) {
                let parts: Vec<u64> = text[t - n..t].iter().rev().map(|&c| c as u64).collect();
                out.push(key_of(tag | n as u64, &parts));
            }
        }
        Chain::Words | Chain::Classes => {
            // prefijo de la palabra actual (posible vacío)
            let mut i = t;
            while i > 0 && is_letter(text[i - 1], alpha) {
                i -= 1;
            }
            let pre = hash64(text[i..t].iter().fold(7u64, |h, &c| hash64(h ^ c as u64)));
            // separador inmediatamente anterior al prefijo (espacio, salto, puntuación)
            let sep = if i > 0 { text[i - 1] as u64 } else { 999 };
            out.push(key_of(tag | 1, &[pre, sep]));
            // palabras anteriores
            let mut words = vec![];
            let mut j = i;
            while words.len() < 2 && j > 0 {
                while j > 0 && !is_letter(text[j - 1], alpha) {
                    j -= 1;
                }
                let e = j;
                while j > 0 && is_letter(text[j - 1], alpha) {
                    j -= 1;
                }
                if e > j {
                    let h = crate::sim::word_hash(&text[j..e]);
                    words.push(match (ch, cls) {
                        // palabra desconocida para el mapa de clases → clase especial
                        (Chain::Classes, Some(m)) => m.get(&h).map_or(u64::MAX, |&k| k as u64),
                        _ => h,
                    });
                } else {
                    break;
                }
            }
            if !words.is_empty() {
                out.push(key_of(tag | 2, &[pre, sep, words[0]]));
            }
            if words.len() >= 2 {
                out.push(key_of(tag | 3, &[pre, sep, words[0], words[1]]));
            }
        }
        Chain::Line => {
            let mut col = 0;
            while col < t && alpha[text[t - 1 - col] as usize] != b'\n' {
                col += 1;
            }
            let bucket = match col {
                0 => 0,
                1 => 1,
                2 => 2,
                3..=5 => 3,
                6..=10 => 4,
                11..=20 => 5,
                21..=35 => 6,
                _ => 7,
            };
            out.push(key_of(tag | 1, &[bucket]));
            if t >= 1 {
                out.push(key_of(tag | 2, &[bucket, text[t - 1] as u64]));
            }
            if t >= 2 {
                out.push(key_of(tag | 3, &[bucket, text[t - 1] as u64, text[t - 2] as u64]));
            }
        }
        Chain::Skip => {
            for n in 1..=3usize {
                if t >= n + 1 {
                    let parts: Vec<u64> = text[t - 1 - n..t - 1].iter().rev().map(|&c| c as u64).collect();
                    out.push(key_of(tag | n as u64, &parts));
                }
            }
        }
    }
    out
}

/// Memoria de una cadena con KN modificado interpolado.
pub struct ChainLm {
    pub ch: Chain,
    pub vocab: usize,
    pub classes: Option<ClassMap>,
    tables: Vec<HashMap<u64, Counts>>,
    disc3: Vec<[f64; 3]>,
}

impl ChainLm {
    pub fn levels(&self) -> usize {
        self.tables.len()
    }
    /// nº de pares (contexto, símbolo) almacenados
    pub fn n_entries(&self) -> usize {
        self.tables.iter().map(|t| t.values().map(|c| c.next.len()).sum::<usize>()).sum()
    }
    pub fn fit(ch: Chain, text: &[u8], alpha: &[u8], vocab: usize) -> Self {
        Self::fit_q(ch, text, alpha, vocab, crate::trn::Quant::Exact)
    }
    /// Igual que `fit`, con cuentas almacenadas en un contador de pocos bits (simulado evento a evento).
    pub fn fit_q(ch: Chain, text: &[u8], alpha: &[u8], vocab: usize, q: crate::trn::Quant) -> Self {
        Self::fit_full(ch, text, alpha, vocab, q, None)
    }
    /// Cadena de clases: contextos con las palabras anteriores sustituidas por su clase.
    pub fn fit_classes(text: &[u8], alpha: &[u8], vocab: usize, classes: ClassMap) -> Self {
        Self::fit_full(Chain::Classes, text, alpha, vocab, crate::trn::Quant::Exact, Some(classes))
    }
    pub fn fit_full(ch: Chain, text: &[u8], alpha: &[u8], vocab: usize, q: crate::trn::Quant, classes: Option<ClassMap>) -> Self {
        assert_eq!(ch == Chain::Classes, classes.is_some(), "Chain::Classes necesita un mapa de clases");
        let levels = match ch {
            Chain::Chars(k) => k + 1,
            Chain::Words | Chain::Line | Chain::Classes => 4,
            Chain::Skip => 4,
        };
        let top = levels - 1;
        let mut tables: Vec<HashMap<u64, Counts>> = (0..levels).map(|_| HashMap::new()).collect();
        let mut seen: HashSet<(u64, u8)> = HashSet::new();
        for t in 0..text.len() {
            let c = text[t];
            let ks = contexts(ch, text, t, alpha, classes.as_deref());
            // nivel superior disponible: cuentas crudas solo si es el nivel máximo de la cadena
            let last = ks.len() - 1;
            if last == top {
                tables[top].entry(ks[top]).or_default().add(c);
            }
            // niveles inferiores: cuentas de continuación (nº de contextos distintos del nivel superior)
            for j in 0..last.min(top) {
                if seen.insert((ks[j + 1], c)) {
                    tables[j].entry(ks[j]).or_default().add(c);
                }
            }
        }
        if q != crate::trn::Quant::Exact {
            let mut rng = crate::rng::Rng::new(0xB17);
            for t in tables.iter_mut() {
                for cnt in t.values_mut() {
                    let mut tot = 0;
                    for e in cnt.next.iter_mut() {
                        e.1 = crate::lm::quantize_count(e.1, q, &mut rng).max(1);
                        tot += e.1;
                    }
                    cnt.total = tot;
                }
            }
        }
        let mut disc3 = vec![[0.5, 1.0, 1.5]; levels];
        for (j, t) in tables.iter().enumerate() {
            let mut nn = [0f64; 5];
            for cnt in t.values() {
                for &(_, v) in &cnt.next {
                    if (v as usize) < 5 {
                        nn[v as usize] += 1.0;
                    }
                }
            }
            if nn[1] > 0.0 && nn[2] > 0.0 {
                let y = nn[1] / (nn[1] + 2.0 * nn[2]);
                let d1 = 1.0 - 2.0 * y * nn[2] / nn[1];
                let d2 = 2.0 - 3.0 * y * nn[3] / nn[2];
                let d3 = if nn[3] > 0.0 { 3.0 - 4.0 * y * nn[4] / nn[3] } else { 1.5 };
                disc3[j] = [d1.clamp(0.05, 0.99), d2.clamp(0.05, 1.99), d3.clamp(0.05, 2.99)];
            }
        }
        ChainLm { ch, vocab, classes, tables, disc3 }
    }

    /// P(· | contexto) y si el nivel más específico se encontró. Suma 1.
    pub fn dist(&self, text: &[u8], t: usize, alpha: &[u8]) -> (Vec<f64>, bool) {
        let v = self.vocab;
        let mut p = vec![1.0 / v as f64; v];
        let ks = contexts(self.ch, text, t, alpha, self.classes.as_deref());
        let mut top_hit = false;
        for (j, k) in ks.iter().enumerate().take(self.tables.len()) {
            let Some(cnt) = self.tables[j].get(k) else { continue };
            if cnt.total == 0 {
                continue;
            }
            if j + 1 == ks.len() && j >= 2 {
                top_hit = true;
            }
            let tot = cnt.total as f64;
            let d = &self.disc3[j];
            let df = |kk: u32| d[(kk.min(3) - 1) as usize].min(kk as f64);
            let gamma: f64 = cnt.next.iter().map(|&(_, kk)| df(kk)).sum::<f64>() / tot;
            let mut q: Vec<f64> = p.iter().map(|x| gamma * x).collect();
            for &(c, kk) in &cnt.next {
                q[c as usize] += (kk as f64 - df(kk)) / tot;
            }
            p = q;
        }
        (p, top_hit)
    }
}

/// Inducción: qué siguió al sufijo de longitud m en las últimas `win` posiciones (None si no aparece).
pub fn induction(text: &[u8], t: usize, vocab: usize, m: usize, win: usize) -> Option<Vec<f64>> {
    if t <= m {
        return None;
    }
    let suf = &text[t - m..t];
    let start = t.saturating_sub(win);
    let mut cnt = vec![0f64; vocab];
    let mut tot = 0.0;
    for i in start..t - m {
        if &text[i..i + m] == suf {
            cnt[text[i + m] as usize] += 1.0;
            tot += 1.0;
        }
    }
    if tot == 0.0 {
        return None;
    }
    // suavizado mínimo para no dar probabilidad 0
    Some(cnt.into_iter().map(|c| (c + 0.01) / (tot + 0.01 * vocab as f64)).collect())
}

pub struct Mixture {
    pub experts: Vec<ChainLm>,
    pub ind_m: Vec<usize>,
    pub win: usize,
    pub alpha_share: f64,
    /// pesos por selector: [selector][experto]
    pub w: Vec<Vec<f64>>,
    /// suma de pesos a lo largo del aprendizaje (para congelar el PROMEDIO, no una instantánea)
    pub w_sum: Vec<Vec<f64>>,
    pub vocab: usize,
}

fn selector(text: &[u8], t: usize, alpha: &[u8], top_hit: bool) -> usize {
    let cls = if t == 0 {
        0
    } else {
        let c = alpha[text[t - 1] as usize];
        if c == b'\n' {
            0
        } else if c == b' ' {
            1
        } else if (c as char).is_ascii_alphabetic() {
            2
        } else {
            3
        }
    };
    cls * 2 + top_hit as usize
}

impl Mixture {
    pub fn n_experts(&self) -> usize {
        self.experts.len() + self.ind_m.len()
    }
    pub fn new(experts: Vec<ChainLm>, ind_m: Vec<usize>, win: usize, alpha_share: f64, vocab: usize) -> Self {
        let n = experts.len() + ind_m.len();
        Mixture { experts, ind_m, win, alpha_share, w: vec![vec![1.0 / n as f64; n]; 8], w_sum: vec![vec![0.0; n]; 8], vocab }
    }

    /// Distribución mezclada para predecir text[t]; devuelve también las predicciones de cada experto.
    fn predict(&self, text: &[u8], t: usize, alpha: &[u8]) -> (Vec<f64>, Vec<Option<Vec<f64>>>, usize) {
        let mut preds: Vec<Option<Vec<f64>>> = vec![];
        let mut top_hit = false;
        for (i, e) in self.experts.iter().enumerate() {
            let (p, hit) = e.dist(text, t, alpha);
            if i == 0 {
                top_hit = hit;
            }
            preds.push(Some(p));
        }
        for &m in &self.ind_m {
            preds.push(induction(text, t, self.vocab, m, self.win));
        }
        let s = selector(text, t, alpha, top_hit);
        let w = &self.w[s];
        let mut mix = vec![0.0; self.vocab];
        let mut z = 0.0;
        for (i, p) in preds.iter().enumerate() {
            if let Some(p) = p {
                z += w[i];
                for (a, b) in mix.iter_mut().zip(p) {
                    *a += w[i] * b;
                }
            }
        }
        for a in mix.iter_mut() {
            *a /= z;
        }
        (mix, preds, s)
    }

    /// Actualización bayesiana con fixed share de los pesos del selector usado.
    /// Expertos "dormidos" (sin predicción): se actualizan con la probabilidad de la MEZCLA, de modo que
    /// su peso relativo frente a los despiertos no cambia por el mero hecho de no opinar.
    fn update(&mut self, preds: &[Option<Vec<f64>>], s: usize, y: u8, p_mix: f64) {
        let n = preds.len();
        let w = &mut self.w[s];
        let mut z = 0.0;
        for i in 0..n {
            let py = match &preds[i] {
                Some(p) => p[y as usize],
                None => p_mix,
            };
            w[i] *= py.max(1e-12);
            z += w[i];
        }
        for x in w.iter_mut() {
            *x = (1.0 - self.alpha_share) * (*x / z) + self.alpha_share / n as f64;
        }
        for (a, b) in self.w_sum[s].iter_mut().zip(w.iter()) {
            *a += b;
        }
    }

    /// Congela los pesos en su PROMEDIO temporal (selectores nunca vistos: uniformes).
    pub fn freeze_average(&mut self) {
        for (w, ws) in self.w.iter_mut().zip(&self.w_sum) {
            let z: f64 = ws.iter().sum();
            if z > 0.0 {
                for (a, b) in w.iter_mut().zip(ws) {
                    *a = b / z;
                }
            }
        }
    }

    /// Recorre text[from..to]: devuelve (bpc, exactitud). Si `learn`, actualiza los pesos tras cada predicción
    /// (secuencial: primero predice, luego aprende).
    pub fn run(&mut self, text: &[u8], from: usize, to: usize, alpha: &[u8], learn: bool) -> (f64, f64) {
        let (mut bits, mut ok) = (0.0, 0usize);
        for t in from..to {
            let (p, preds, s) = self.predict(text, t, alpha);
            let y = text[t];
            bits -= p[y as usize].max(1e-300).log2();
            let am = (0..p.len()).max_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap()).unwrap();
            ok += (am == y as usize) as usize;
            if learn {
                self.update(&preds, s, y, p[y as usize]);
            }
        }
        let n = (to - from) as f64;
        (bits / n, ok as f64 / n)
    }

    pub fn sample(&self, prompt: &[u8], n: usize, temp: f64, alpha: &[u8], rng: &mut crate::rng::Rng) -> Vec<u8> {
        let mut out = prompt.to_vec();
        for _ in 0..n {
            let t = out.len();
            let (p, _, _) = self.predict(&out, t, alpha);
            let w: Vec<f64> = p.iter().map(|x| x.max(1e-300).powf(1.0 / temp)).collect();
            let z: f64 = w.iter().sum();
            let mut u = rng.unit() * z;
            let mut c = w.len() - 1;
            for (i, x) in w.iter().enumerate() {
                u -= x;
                if u <= 0.0 {
                    c = i;
                    break;
                }
            }
            out.push(c as u8);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixture_is_normalized_and_learns() {
        let s = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n".repeat(30);
        let mut alpha: Vec<u8> = s.bytes().collect();
        alpha.sort_unstable();
        alpha.dedup();
        let mut idx = [0u8; 256];
        for (i, &c) in alpha.iter().enumerate() {
            idx[c as usize] = i as u8;
        }
        let text: Vec<u8> = s.bytes().map(|c| idx[c as usize]).collect();
        let v = alpha.len();
        let half = text.len() / 2;
        let ex: Vec<ChainLm> =
            [Chain::Chars(5), Chain::Words, Chain::Line, Chain::Skip].iter().map(|&c| ChainLm::fit(c, &text[..half], &alpha, v)).collect();
        for e in &ex {
            for t in [0, 1, 5, 40, half + 7] {
                let (p, _) = e.dist(&text, t, &alpha);
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{:?}", e.ch);
            }
        }
        let mut mx = Mixture::new(ex, vec![2, 4], 500, 0.01, v);
        for t in [3, 50, half + 3] {
            let (p, _, _) = mx.predict(&text, t, &alpha);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
        let (bpc, acc) = mx.run(&text, half, text.len(), &alpha, true);
        assert!(bpc < 0.5 && acc > 0.9, "bpc {bpc} acc {acc}");
    }
}
