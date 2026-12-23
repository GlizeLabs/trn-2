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
use std::collections::HashMap;
use std::sync::Arc;

/// Palabra (hash) → clase.
pub type ClassMap = Arc<HashMap<u64, u32>>;

/// Tabla de surcos CONGELADA y compacta (solo lectura tras el conteo).
/// Los contextos se agrupan en 2^b cubos por los b bits altos de la clave; dentro de cada cubo se guarda
/// solo el resto de 32 bits (huella efectiva de b+32 bits: una colisión espuria es ≈ n/2^(b+32) por consulta).
/// Los pares (símbolo, cuenta) van en arrays planos; la cuenta ocupa 1 byte, y las ≥ 255 van a una
/// lista aparte (sin pérdida).
#[derive(Clone, Default, Debug)]
struct Frozen {
    b: u32,
    bucket: Vec<u32>,
    fp: Vec<u32>,
    off: Vec<u32>,
    sym: Vec<u8>,
    cnt: Vec<u8>,
    big: Vec<(u32, u32)>,
}

impl Frozen {
    fn bucket_of(&self, key: u64) -> usize {
        if self.b == 0 { 0 } else { (key >> (64 - self.b)) as usize }
    }
    /// `pairs` = (clave, símbolo, cuenta) ordenado por (clave, símbolo) y sin duplicados.
    fn build(pairs: &[(u64, u8, u32)]) -> Self {
        let n_ctx = pairs.iter().enumerate().filter(|&(i, p)| i == 0 || pairs[i - 1].0 != p.0).count();
        // ≈ 4 contextos por cubo
        let b = if n_ctx < 16 { 0 } else { (63 - (n_ctx as u64).leading_zeros()).saturating_sub(2).min(32) };
        let mut f = Frozen { b, ..Default::default() };
        let nb = 1usize << b;
        let mut per = vec![0u32; nb];
        f.fp.reserve(n_ctx);
        f.off.reserve(n_ctx + 1);
        f.sym.reserve(pairs.len());
        f.cnt.reserve(pairs.len());
        for (i, &(k, c, v)) in pairs.iter().enumerate() {
            if i == 0 || pairs[i - 1].0 != k {
                f.fp.push(k as u32);
                f.off.push(f.sym.len() as u32);
                per[f.bucket_of(k)] += 1;
            }
            if v >= 255 {
                f.big.push((f.sym.len() as u32, v));
            }
            f.sym.push(c);
            f.cnt.push(v.min(255) as u8);
        }
        f.off.push(f.sym.len() as u32);
        f.bucket = Vec::with_capacity(nb + 1);
        let mut acc = 0u32;
        for x in per {
            f.bucket.push(acc);
            acc += x;
        }
        f.bucket.push(acc);
        f
    }
    /// Rango de pares del contexto `key`, si está guardado.
    fn get(&self, key: u64) -> Option<std::ops::Range<usize>> {
        let bi = self.bucket_of(key);
        let lo = *self.bucket.get(bi)? as usize;
        let hi = self.bucket[bi + 1] as usize;
        let r = key as u32;
        (lo..hi).find(|&i| self.fp[i] == r).map(|i| self.off[i] as usize..self.off[i + 1] as usize)
    }
    fn count(&self, i: usize) -> u32 {
        let c = self.cnt[i];
        if c < 255 { c as u32 } else { self.big[self.big.binary_search_by_key(&(i as u32), |x| x.0).unwrap()].1 }
    }
    fn n_contexts(&self) -> usize {
        self.fp.len()
    }
    /// Olvido: conserva solo los contextos `i` con `keep(i, total)`; las consultas a los olvidados
    /// caen al nivel inferior de la cadena (borrar un contexto ENTERO mantiene KN normalizado).
    fn retain(&mut self, mut keep: impl FnMut(usize, u32) -> bool) {
        let mut out = Frozen { b: self.b, ..Default::default() };
        let nb = self.bucket.len() - 1;
        for bi in 0..nb {
            out.bucket.push(out.fp.len() as u32);
            for i in self.bucket[bi] as usize..self.bucket[bi + 1] as usize {
                let (lo, hi) = (self.off[i] as usize, self.off[i + 1] as usize);
                let tot: u32 = (lo..hi).map(|x| self.count(x)).sum();
                if !keep(i, tot) {
                    continue;
                }
                out.fp.push(self.fp[i]);
                out.off.push(out.sym.len() as u32);
                for x in lo..hi {
                    let v = self.count(x);
                    if v >= 255 {
                        out.big.push((out.sym.len() as u32, v));
                    }
                    out.sym.push(self.sym[x]);
                    out.cnt.push(self.cnt[x]);
                }
            }
        }
        out.bucket.push(out.fp.len() as u32);
        out.off.push(out.sym.len() as u32);
        *self = out;
    }
    fn bytes(&self) -> usize {
        4 * (self.bucket.len() + self.fp.len() + self.off.len()) + self.sym.len() + self.cnt.len() + 8 * self.big.len()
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
#[derive(Clone)]
pub struct ChainLm {
    pub ch: Chain,
    pub vocab: usize,
    pub classes: Option<ClassMap>,
    tables: Vec<Frozen>,
    disc3: Vec<[f64; 3]>,
}

impl ChainLm {
    pub fn levels(&self) -> usize {
        self.tables.len()
    }
    /// nº de pares (contexto, símbolo) almacenados
    pub fn n_entries(&self) -> usize {
        self.tables.iter().map(|t| t.sym.len()).sum()
    }
    /// nº de contextos distintos almacenados (claves)
    pub fn n_contexts(&self) -> usize {
        self.tables.iter().map(|t| t.n_contexts()).sum()
    }
    /// Olvido por umbral: en los niveles ≥ `from_level`, borra los contextos vistos menos de `min_total` veces.
    pub fn prune_min_total(&mut self, from_level: usize, min_total: u32) {
        for t in self.tables.iter_mut().skip(from_level) {
            t.retain(|_, tot| tot >= min_total);
        }
    }
    /// Bytes que ocupa la memoria de surcos (estructuras compactas, sin contar el texto).
    pub fn bytes(&self) -> usize {
        self.tables.iter().map(|t| t.bytes()).sum()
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
        let cls = classes.as_deref();
        // Conteo por ordenación, un nivel cada vez (pico de memoria ≈ los eventos de un solo nivel).
        //  · nivel superior: cuentas crudas de (contexto, símbolo);
        //  · niveles inferiores: cuentas de continuación = nº de contextos distintos del nivel j+1
        //    seguidos de ese símbolo (los contextos son anidados: el nivel j es función del j+1).
        let mut rng = crate::rng::Rng::new(0xB17);
        let mut tables = Vec::with_capacity(levels);
        let mut disc3 = vec![[0.5, 1.0, 1.5]; levels];
        for j in 0..levels {
            let mut ev: Vec<(u64, u8)> = Vec::new();
            if j == top {
                for t in 0..text.len() {
                    let ks = contexts(ch, text, t, alpha, cls);
                    if ks.len() - 1 == top {
                        ev.push((ks[top], text[t]));
                    }
                }
            } else {
                let mut tri: Vec<(u64, u8, u64)> = Vec::new();
                for t in 0..text.len() {
                    let ks = contexts(ch, text, t, alpha, cls);
                    if j < (ks.len() - 1).min(top) {
                        tri.push((ks[j + 1], text[t], ks[j]));
                    }
                }
                tri.sort_unstable();
                tri.dedup_by_key(|x| (x.0, x.1));
                ev = tri.into_iter().map(|x| (x.2, x.1)).collect();
            }
            ev.sort_unstable();
            let mut pairs: Vec<(u64, u8, u32)> = Vec::new();
            for (k, c) in ev {
                match pairs.last_mut() {
                    Some(l) if l.0 == k && l.1 == c => l.2 += 1,
                    _ => pairs.push((k, c, 1)),
                }
            }
            if q != crate::trn::Quant::Exact {
                for p in pairs.iter_mut() {
                    p.2 = crate::lm::quantize_count(p.2, q, &mut rng).max(1);
                }
            }
            let mut nn = [0f64; 5];
            for p in &pairs {
                if (p.2 as usize) < 5 {
                    nn[p.2 as usize] += 1.0;
                }
            }
            if nn[1] > 0.0 && nn[2] > 0.0 {
                let y = nn[1] / (nn[1] + 2.0 * nn[2]);
                let d1 = 1.0 - 2.0 * y * nn[2] / nn[1];
                let d2 = 2.0 - 3.0 * y * nn[3] / nn[2];
                let d3 = if nn[3] > 0.0 { 3.0 - 4.0 * y * nn[4] / nn[3] } else { 1.5 };
                disc3[j] = [d1.clamp(0.05, 0.99), d2.clamp(0.05, 1.99), d3.clamp(0.05, 2.99)];
            }
            tables.push(Frozen::build(&pairs));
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
            let tb = &self.tables[j];
            let Some(r) = tb.get(*k) else { continue };
            let tot: u32 = r.clone().map(|i| tb.count(i)).sum();
            if tot == 0 {
                continue;
            }
            if j + 1 == ks.len() && j >= 2 {
                top_hit = true;
            }
            let tot = tot as f64;
            let d = &self.disc3[j];
            let df = |kk: u32| d[(kk.min(3) - 1) as usize].min(kk as f64);
            let gamma: f64 = r.clone().map(|i| df(tb.count(i))).sum::<f64>() / tot;
            let mut q: Vec<f64> = p.iter().map(|x| gamma * x).collect();
            for i in r {
                let kk = tb.count(i);
                q[tb.sym[i] as usize] += (kk as f64 - df(kk)) / tot;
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
    use std::collections::HashSet;

    /// Conteo de referencia (la implementación original con HashMap): nivel → contexto → símbolo → cuenta.
    fn reference(ch: Chain, text: &[u8], alpha: &[u8], levels: usize) -> Vec<HashMap<u64, HashMap<u8, u32>>> {
        let top = levels - 1;
        let mut tables: Vec<HashMap<u64, HashMap<u8, u32>>> = (0..levels).map(|_| HashMap::new()).collect();
        let mut seen: HashSet<(u64, u8)> = HashSet::new();
        for t in 0..text.len() {
            let c = text[t];
            let ks = contexts(ch, text, t, alpha, None);
            let last = ks.len() - 1;
            if last == top {
                *tables[top].entry(ks[top]).or_default().entry(c).or_default() += 1;
            }
            for j in 0..last.min(top) {
                if seen.insert((ks[j + 1], c)) {
                    *tables[j].entry(ks[j]).or_default().entry(c).or_default() += 1;
                }
            }
        }
        tables
    }

    #[test]
    fn frozen_tables_equal_hashmap_reference() {
        // texto con repeticiones (cuentas grandes, > 255) y partes aleatorias (muchos contextos únicos)
        let mut rng = crate::rng::Rng::new(5);
        let mut s = "the king and the queen, the king's men.\n".repeat(400);
        for _ in 0..20000 {
            s.push(b"abcdefgh ij\n,."[(rng.next_u64() % 14) as usize] as char);
        }
        let mut alpha: Vec<u8> = s.bytes().collect();
        alpha.sort_unstable();
        alpha.dedup();
        let mut idx = [0u8; 256];
        for (i, &c) in alpha.iter().enumerate() {
            idx[c as usize] = i as u8;
        }
        let text: Vec<u8> = s.bytes().map(|c| idx[c as usize]).collect();
        for ch in [Chain::Chars(6), Chain::Words, Chain::Line, Chain::Skip] {
            let m = ChainLm::fit(ch, &text, &alpha, alpha.len());
            let r = reference(ch, &text, &alpha, m.levels());
            let mut big = 0;
            for (j, rt) in r.iter().enumerate() {
                let tb = &m.tables[j];
                assert_eq!(tb.n_contexts(), rt.len(), "{ch:?} nivel {j}");
                for (&k, cs) in rt {
                    let rg = tb.get(k).expect("contexto perdido");
                    let got: HashMap<u8, u32> = rg.map(|i| (tb.sym[i], tb.count(i))).collect();
                    assert_eq!(&got, cs, "{ch:?} nivel {j}");
                    big += cs.values().filter(|&&v| v >= 255).count();
                }
            }
            if ch == Chain::Chars(6) {
                assert!(big > 0, "el test debe cubrir cuentas ≥ 255");
            }
        }
    }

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
