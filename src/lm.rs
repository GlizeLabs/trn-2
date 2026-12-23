//! TRN-LM: modelo de lenguaje de caracteres sin neuronas.
//!
//! * Memoria asociativa de contextos: la clave de cada contexto es el SDR segmentado del n-grama
//!   anclado al final (c_{t-n+1} ⊛ ρc_{t-n+2} ⊛ … ⊛ ρ^{n-1}c_t ⊛ R_n), direccionado por hash de sus
//!   segmentos. Como el SDR es una función inyectiva (salvo probabilidad despreciable) del n-grama,
//!   esto equivale EXACTAMENTE a una tabla de n-gramas: lo decimos sin rodeos.
//! * Probabilidades: Kneser-Ney interpolado (descuento absoluto por orden, cuentas de continuación
//!   en órdenes bajos). Entrenar = contar en una pasada.
//! * Sonda de inducción / caché: distribución de lo que siguió al sufijo actual dentro de la ventana
//!   reciente del propio texto (el unbinding de la Fase 3 aplicado al contexto), mezclada con λ.
use crate::rng::{hash64, Rng};
use crate::sdr::{Block, Space};
use std::collections::HashMap;

/// Conteos dispersos del siguiente símbolo para un contexto.
#[derive(Clone, Default, Debug)]
pub struct Counts {
    pub next: Vec<(u8, u32)>,
    pub total: u32,
}

impl Counts {
    fn add(&mut self, c: u8, k: u32) {
        self.total += k;
        for e in self.next.iter_mut() {
            if e.0 == c {
                e.1 += k;
                return;
            }
        }
        self.next.push((c, k));
    }
    #[allow(dead_code)]
    fn get(&self, c: u8) -> u32 {
        self.next.iter().find(|e| e.0 == c).map_or(0, |e| e.1)
    }
}

pub struct TrnLm {
    pub order: usize,
    pub vocab: usize,
    sp: Space,
    sym: Vec<Block>,
    role: Vec<Block>,
    /// tablas por orden n = 0..=order (n = longitud del contexto)
    tables: Vec<HashMap<u64, Counts>>,
    /// descuento por orden (KN simple)
    pub disc: Vec<f64>,
    /// descuentos de KN modificado por orden: (D1, D2, D3+) para cuentas 1, 2 y ≥3
    pub disc3: Vec<[f64; 3]>,
    /// usar KN modificado (Chen y Goodman, 1998)
    pub modified: bool,
    /// precisión de las cuentas (exacta, saturante o híbrida de pocos bits)
    pub quant: crate::trn::Quant,
    /// clave → n-grama (solo para detectar colisiones de clave en los tests)
    #[cfg(test)]
    pub check: HashMap<u64, Vec<u8>>,
}

impl TrnLm {
    pub fn new(order: usize, vocab: usize, seed: u64) -> Self {
        let sp = Space::new(16, 1024);
        assert!(order < sp.w, "la rotación de segmentos tiene periodo W: orden debe ser < W");
        let sym = (0..vocab).map(|c| sp.hashed(hash64(seed ^ 0x5EED) ^ c as u64)).collect();
        let role = (0..=order + 1).map(|n| sp.hashed(hash64(seed ^ 0x401E) ^ ((n as u64) << 32))).collect();
        TrnLm {
            order,
            vocab,
            sp,
            sym,
            role,
            tables: (0..=order).map(|_| HashMap::new()).collect(),
            disc: vec![0.75; order + 1],
            disc3: vec![[0.5, 1.0, 1.5]; order + 1],
            modified: false,
            quant: crate::trn::Quant::Exact,
            #[cfg(test)]
            check: HashMap::new(),
        }
    }

    /// Clave del contexto `ctx` (los últimos n símbolos): hash de los segmentos de su SDR.
    fn key(&self, ctx: &[u8]) -> u64 {
        let n = ctx.len();
        let sp = &self.sp;
        let mut b = self.role[n].clone();
        for (i, &c) in ctx.iter().enumerate() {
            // distancia al final = n-1-i
            b = sp.bind(&b, &sp.permute(&self.sym[c as usize], n - 1 - i));
        }
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &s in &b.0 {
            h = hash64(h ^ s as u64);
        }
        h
    }

    /// Entrenar = contar en una sola pasada. Orden máximo con cuentas crudas; órdenes inferiores
    /// con cuentas de continuación (nº de símbolos distintos que preceden al n-grama), como en KN.
    pub fn fit(&mut self, text: &[u8]) {
        let k = self.order;
        // cuentas crudas de orden máximo y de todos los órdenes (para continuaciones)
        let mut raw: Vec<HashMap<u64, Counts>> = (0..=k).map(|_| HashMap::new()).collect();
        // conjunto de (n-grama de longitud n+1) vistos, para contar continuaciones del orden n-1
        for t in 0..text.len() {
            let c = text[t];
            for n in 0..=k.min(t) {
                let ctx = &text[t - n..t];
                let key = self.key(ctx);
                #[cfg(test)]
                {
                    let prev = self.check.insert(key ^ (n as u64), ctx.to_vec());
                    if let Some(p) = prev {
                        assert_eq!(p, ctx, "colisión de clave SDR");
                    }
                }
                raw[n].entry(key).or_default().add(c, 1);
            }
        }
        // continuaciones: para n < k, N1+(· ctx c) = nº de contextos distintos de orden n+1 que terminan en ctx
        // y continúan con c. Se obtienen recorriendo las entradas de orden n+1 una vez.
        let mut cont: Vec<HashMap<u64, Counts>> = (0..=k).map(|_| HashMap::new()).collect();
        let mut seen: std::collections::HashSet<(usize, u64, u8)> = std::collections::HashSet::new();
        for t in 0..text.len() {
            let c = text[t];
            for n in 0..k.min(t) {
                // contexto de orden n+1 = text[t-n-1..t]; su sufijo de orden n = text[t-n..t]
                let long = self.key(&text[t - n - 1..t]);
                if seen.insert((n + 1, long, c)) {
                    let short = self.key(&text[t - n..t]);
                    cont[n].entry(short).or_default().add(c, 1);
                }
            }
        }
        for n in 0..k {
            self.tables[n] = std::mem::take(&mut cont[n]);
        }
        self.tables[k] = std::mem::take(&mut raw[k]);
        // cuentas de pocos bits: se cuantizan las cuentas finales con el contador elegido
        // (equivale a haber contado con ese contador: mismo estado final en distribución para el saturante;
        //  para el híbrido se simula el conteo aleatorio evento a evento)
        if self.quant != crate::trn::Quant::Exact {
            let mut rng = crate::rng::Rng::new(0xC0FFEE);
            for t in self.tables.iter_mut() {
                for cnt in t.values_mut() {
                    let mut tot = 0;
                    for e in cnt.next.iter_mut() {
                        e.1 = quantize_count(e.1, self.quant, &mut rng).max(1);
                        tot += e.1;
                    }
                    cnt.total = tot;
                }
            }
        }
        // descuento D_n = n1 / (n1 + 2 n2) (Ney et al.) y descuentos modificados D1, D2, D3+ (Chen y Goodman)
        for n in 0..=k {
            let mut nn = [0f64; 5];
            for cnt in self.tables[n].values() {
                for &(_, v) in &cnt.next {
                    if (v as usize) < 5 {
                        nn[v as usize] += 1.0;
                    }
                }
            }
            let (n1, n2, n3, n4) = (nn[1], nn[2], nn[3], nn[4]);
            self.disc[n] = if n1 + n2 > 0.0 { (n1 / (n1 + 2.0 * n2)).clamp(0.05, 0.95) } else { 0.75 };
            let y = self.disc[n];
            let d1 = if n1 > 0.0 { 1.0 - 2.0 * y * n2 / n1 } else { 0.5 };
            let d2 = if n2 > 0.0 { 2.0 - 3.0 * y * n3 / n2 } else { 1.0 };
            let d3 = if n3 > 0.0 { 3.0 - 4.0 * y * n4 / n3 } else { 1.5 };
            self.disc3[n] = [d1.clamp(0.05, 0.99), d2.clamp(0.05, 1.99), d3.clamp(0.05, 2.99)];
        }
    }

    pub fn n_contexts(&self, n: usize) -> usize {
        self.tables[n].len()
    }

    /// Distribución P(· | historia) por Kneser-Ney interpolado. Suma 1.
    pub fn dist(&self, hist: &[u8]) -> Vec<f64> {
        let v = self.vocab;
        let mut p = vec![1.0 / v as f64; v]; // orden −1: uniforme
        for n in 0..=self.order.min(hist.len()) {
            let ctx = &hist[hist.len() - n..];
            let Some(cnt) = self.tables[n].get(&self.key(ctx)) else {
                continue; // contexto no visto: se mantiene la distribución de orden inferior
            };
            if cnt.total == 0 {
                continue;
            }
            let tot = cnt.total as f64;
            let dfor = |k: u32| -> f64 {
                if self.modified {
                    self.disc3[n][(k.min(3) - 1) as usize]
                } else {
                    self.disc[n]
                }
            };
            // gamma = masa descontada (todos los descuentos son ≤ cuenta ⇒ distribución normalizada)
            let gamma: f64 = cnt.next.iter().map(|&(_, k)| dfor(k).min(k as f64)).sum::<f64>() / tot;
            let mut q: Vec<f64> = p.iter().map(|x| gamma * x).collect();
            for &(c, k) in &cnt.next {
                q[c as usize] += (k as f64 - dfor(k)).max(0.0) / tot;
            }
            p = q;
        }
        p
    }
}

/// Cuenta exacta `k` → cuenta representable con el contador elegido (simulando sus incrementos).
pub fn quantize_count(k: u32, q: crate::trn::Quant, rng: &mut Rng) -> u32 {
    use crate::trn::Quant;
    match q {
        Quant::Exact => k,
        Quant::Saturating(b) => k.min((1 << b) - 1),
        Quant::Morris(b) => {
            let mut e = 0u32;
            for _ in 0..k {
                if e < (1 << b) - 1 && (rng.next_u64() >> 32) < (1u64 << 32) >> e {
                    e += 1;
                }
            }
            (1u32 << e) - 1
        }
        Quant::Hybrid { bits, lin, shift } => {
            let mut st = 0u32;
            for _ in 0..k {
                if st < (1 << bits) - 1 {
                    if st < lin || (rng.next_u64() >> 32) < (1u64 << 32) >> (shift * (st - lin)) {
                        st += 1;
                    }
                }
            }
            if st <= lin {
                st
            } else {
                lin + ((1u32 << (shift * (st - lin))) - 1) / ((1u32 << shift) - 1)
            }
        }
    }
}

/// Sonda de inducción (caché): qué siguió al sufijo actual (longitud m) en las últimas `win` posiciones.
pub fn induction_dist(hist: &[u8], vocab: usize, m: usize, win: usize) -> Option<Vec<f64>> {
    if hist.len() <= m {
        return None;
    }
    let suf = &hist[hist.len() - m..];
    let start = hist.len().saturating_sub(win);
    let mut cnt = vec![0f64; vocab];
    let mut tot = 0.0;
    for i in start..hist.len() - m {
        if &hist[i..i + m] == suf {
            cnt[hist[i + m] as usize] += 1.0;
            tot += 1.0;
        }
    }
    if tot == 0.0 {
        return None;
    }
    Some(cnt.into_iter().map(|c| c / tot).collect())
}

/// P final = (1−λ)·KN + λ·inducción (si la sonda encuentra el sufijo; si no, solo KN).
pub fn mixed_dist(lm: &TrnLm, hist: &[u8], lambda: f64, m: usize, win: usize) -> Vec<f64> {
    let p = lm.dist(hist);
    if lambda <= 0.0 {
        return p;
    }
    match induction_dist(hist, lm.vocab, m, win) {
        Some(q) => p.iter().zip(&q).map(|(a, b)| (1.0 - lambda) * a + lambda * b).collect(),
        None => p,
    }
}

/// Bits por carácter y exactitud top-1 sobre `text[from..]`, usando como historia todo lo anterior.
pub fn evaluate(lm: &TrnLm, text: &[u8], from: usize, to: usize, lambda: f64, m: usize, win: usize) -> (f64, f64) {
    let mut bits = 0.0;
    let mut ok = 0usize;
    for t in from..to {
        let h0 = t.saturating_sub(win.max(lm.order));
        let p = mixed_dist(lm, &text[h0..t], lambda, m, win);
        bits -= p[text[t] as usize].max(1e-300).log2();
        let am = (0..p.len()).max_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap()).unwrap();
        ok += (am == text[t] as usize) as usize;
    }
    let n = (to - from) as f64;
    (bits / n, ok as f64 / n)
}

pub fn sample(lm: &TrnLm, prompt: &[u8], n: usize, temp: f64, lambda: f64, m: usize, win: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = prompt.to_vec();
    for _ in 0..n {
        let h0 = out.len().saturating_sub(win.max(lm.order));
        let p = mixed_dist(lm, &out[h0..], lambda, m, win);
        let w: Vec<f64> = p.iter().map(|x| x.max(1e-300).powf(1.0 / temp)).collect();
        let s: f64 = w.iter().sum();
        let mut u = rng.unit() * s;
        let mut c = 0;
        for (i, x) in w.iter().enumerate() {
            u -= x;
            if u <= 0.0 {
                c = i;
                break;
            }
            c = i;
        }
        out.push(c as u8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Vec<u8> {
        let s = "the cat sat on the mat. the dog sat on the log. a cat and a dog. ";
        s.repeat(20).bytes().map(|b| (b % 32) as u8).collect()
    }

    #[test]
    fn kn_distributions_sum_to_one() {
        let text = toy();
        let mut lm = TrnLm::new(5, 32, 1);
        lm.fit(&text);
        let mut r = Rng::new(3);
        for _ in 0..200 {
            let len = r.below(8);
            let h: Vec<u8> = (0..len).map(|_| r.below(32) as u8).collect();
            let p = lm.dist(&h);
            let s: f64 = p.iter().sum();
            assert!((s - 1.0).abs() < 1e-9, "suma {s}");
            assert!(p.iter().all(|&x| x > 0.0));
        }
        for t in 10..60 {
            let s: f64 = mixed_dist(&lm, &text[..t], 0.3, 3, 50).iter().sum();
            assert!((s - 1.0).abs() < 1e-9);
        }
        // KN modificado y cuentas de 4 bits también normalizan
        for (modified, q) in [(true, crate::trn::Quant::Exact), (true, crate::trn::Quant::Saturating(4)), (false, crate::trn::Quant::Hybrid { bits: 4, lin: 5, shift: 1 })] {
            let mut lm2 = TrnLm::new(5, 32, 1);
            lm2.modified = modified;
            lm2.quant = q;
            lm2.fit(&text);
            for _ in 0..100 {
                let len = r.below(8);
                let h: Vec<u8> = (0..len).map(|_| r.below(32) as u8).collect();
                let s: f64 = lm2.dist(&h).iter().sum();
                assert!((s - 1.0).abs() < 1e-9, "suma {s} ({modified}, {q:?})");
            }
        }
    }

    #[test]
    fn learns_the_toy_text() {
        let text = toy();
        let mut lm = TrnLm::new(5, 32, 1);
        lm.fit(&text[..text.len() / 2]);
        let (bpc, acc) = evaluate(&lm, &text, text.len() / 2, text.len(), 0.0, 3, 100);
        assert!(bpc < 0.5 && acc > 0.9, "bpc {bpc} acc {acc}");
    }
}
