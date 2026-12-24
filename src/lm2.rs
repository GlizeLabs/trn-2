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
/// Las claves se guardan con 56 bits (los 8 restantes de un evento empaquetado son el símbolo).
const M56: u64 = (1 << 56) - 1;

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
    fn bucket_of(&self, ck: u64) -> usize {
        if self.b == 0 { 0 } else { (ck >> (56 - self.b)) as usize }
    }
    /// Construye la tabla a partir de eventos empaquetados `(clave56 << 8) | símbolo`, ORDENADOS.
    /// Los contextos con cuenta total < `min_total` se olvidan (los descuentos se estiman con todos).
    /// Devuelve también el histograma n_1..n_4 de cuentas para los descuentos KN modificados.
    fn build_sorted(ev: &[u64], q: crate::trn::Quant, rng: &mut crate::rng::Rng, min_total: u32) -> (Self, [f64; 5]) {
        let groups = |f: &mut dyn FnMut(u64, &[u64])| {
            let mut i = 0;
            while i < ev.len() {
                let ck = ev[i] >> 8;
                let mut e = i + 1;
                while e < ev.len() && ev[e] >> 8 == ck {
                    e += 1;
                }
                f(ck, &ev[i..e]);
                i = e;
            }
        };
        let mut n_keep = 0usize;
        groups(&mut |_, g| n_keep += (g.len() as u64 >= min_total as u64) as usize);
        // ≈ 4 contextos por cubo
        let b = if n_keep < 16 { 0 } else { (63 - (n_keep as u64).leading_zeros()).saturating_sub(2).min(24) };
        let mut f = Frozen { b, ..Default::default() };
        let mut per = vec![0u32; 1usize << b];
        f.fp.reserve(n_keep);
        f.off.reserve(n_keep + 1);
        let mut nn = [0f64; 5];
        groups(&mut |ck, g| {
            let keep = g.len() as u64 >= min_total as u64;
            if keep {
                f.fp.push(ck as u32);
                f.off.push(f.sym.len() as u32);
                per[f.bucket_of(ck)] += 1;
            }
            let mut i = 0;
            while i < g.len() {
                let c = (g[i] & 0xFF) as u8;
                let mut e = i + 1;
                while e < g.len() && g[e] == g[i] {
                    e += 1;
                }
                let mut v = (e - i) as u32;
                if q != crate::trn::Quant::Exact {
                    v = crate::lm::quantize_count(v, q, rng).max(1);
                }
                if (v as usize) < 5 {
                    nn[v as usize] += 1.0;
                }
                if keep {
                    if v >= 255 {
                        f.big.push((f.sym.len() as u32, v));
                    }
                    f.sym.push(c);
                    f.cnt.push(v.min(255) as u8);
                }
                i = e;
            }
        });
        f.off.push(f.sym.len() as u32);
        f.bucket = Vec::with_capacity(per.len() + 1);
        let mut acc = 0u32;
        for x in per {
            f.bucket.push(acc);
            acc += x;
        }
        f.bucket.push(acc);
        f.sym.shrink_to_fit();
        f.cnt.shrink_to_fit();
        (f, nn)
    }
    /// Rango de pares del contexto `key`, si está guardado.
    fn get(&self, key: u64) -> Option<std::ops::Range<usize>> {
        self.index_of(key).map(|i| self.off[i] as usize..self.off[i + 1] as usize)
    }
    /// Índice del contexto `key` (para asociarle valores, p. ej. su información).
    fn index_of(&self, key: u64) -> Option<usize> {
        let key = key & M56;
        let bi = self.bucket_of(key);
        let lo = *self.bucket.get(bi)? as usize;
        let hi = self.bucket[bi + 1] as usize;
        let r = key as u32;
        (lo..hi).find(|&i| self.fp[i] == r)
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
    /// compartidas: clonar un experto es barato (útil para evaluar variantes de mezcla en paralelo)
    tables: Arc<Vec<Frozen>>,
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
        for t in Arc::make_mut(&mut self.tables).iter_mut().skip(from_level) {
            t.retain(|_, tot| tot >= min_total);
        }
    }
    /// INFORMACIÓN de cada contexto guardado, en bits, estimada DEJANDO UNO FUERA sobre el propio texto de
    /// entrenamiento: para cada aparición t de un contexto h (nivel j), con las cuentas de esa aparición
    /// descontadas,  ganancia(h) += log2( P_j(y_t) / P_{j−1}(y_t) ),  donde P_j es la predicción KN
    /// interpolada hasta el nivel j y P_{j−1} la que quedaría si h no existiera (cae al nivel inferior).
    /// Un contexto visto una sola vez vale 0 (solo se "predice" a sí mismo); uno que predice lo mismo que su
    /// versión corta vale ≈ 0; uno que perjudica fuera de muestra vale < 0.
    /// Devuelve, por nivel, un valor por contexto (mismo orden interno que las tablas).
    pub fn info_gain(&self, text: &[u8], alpha: &[u8], threads: usize) -> Vec<Vec<f32>> {
        use std::sync::atomic::{AtomicU32, Ordering};
        let levels = self.tables.len();
        let top = levels - 1;
        let gains: Vec<Vec<AtomicU32>> =
            self.tables.iter().map(|t| (0..t.n_contexts()).map(|_| AtomicU32::new(0f32.to_bits())).collect()).collect();
        let n = text.len();
        let chunk = n.div_ceil(threads.max(1) * 8).max(1);
        let starts: Vec<usize> = (0..n).step_by(chunk).collect();
        let v = self.vocab as f64;
        crate::par::par_map(&starts, threads, |&a| {
            // (índice, total, Σ D(c), c_y) por nivel
            let mut st: Vec<Option<(usize, f64, f64, u32)>> = vec![None; levels];
            let mut local: Vec<(usize, usize, f32)> = Vec::new();
            for t in a..(a + chunk).min(n) {
                let y = text[t];
                let ks = contexts(self.ch, text, t, alpha, self.classes.as_deref());
                let last = (ks.len() - 1).min(top);
                for j in 0..=last {
                    let tb = &self.tables[j];
                    st[j] = tb.index_of(ks[j]).map(|i| {
                        let (lo, hi) = (tb.off[i] as usize, tb.off[i + 1] as usize);
                        let d = &self.disc3[j];
                        let (mut tot, mut sd, mut cy) = (0f64, 0f64, 0u32);
                        for x in lo..hi {
                            let c = tb.count(x);
                            tot += c as f64;
                            sd += d[(c.min(3) - 1) as usize].min(c as f64);
                            if tb.sym[x] == y {
                                cy = c;
                            }
                        }
                        (i, tot, sd, cy)
                    });
                }
                // ¿esta aparición es la ÚNICA que aporta la cuenta del nivel j? (cadena de cuentas = 1 hasta arriba)
                let mut uniq = vec![false; last + 2];
                uniq[last + 1] = true;
                for i in (1..=last).rev() {
                    let c = st[i].map_or(0, |x| x.3);
                    uniq[i] = c == 1 && (i == last || uniq[i + 1]);
                }
                let mut p_prev = 1.0 / v;
                for j in 0..=last {
                    let Some((i, tot, sd, cy)) = st[j] else { continue };
                    let dec: u32 = if j == top {
                        (last == top) as u32
                    } else if j < last {
                        uniq[j + 1] as u32
                    } else {
                        0
                    };
                    let d = &self.disc3[j];
                    let df = |c: u32| if c == 0 { 0.0 } else { d[(c.min(3) - 1) as usize].min(c as f64) };
                    let (cy2, tot2) = (cy.saturating_sub(dec), tot - dec as f64);
                    let p_j = if tot2 <= 0.0 {
                        p_prev
                    } else {
                        let sd2 = sd - df(cy) + df(cy2);
                        (cy2 as f64 - df(cy2)).max(0.0) / tot2 + sd2 / tot2 * p_prev
                    };
                    if j >= 1 {
                        local.push((j, i, (p_j / p_prev).log2() as f32));
                    }
                    p_prev = p_j;
                }
                if local.len() > 1 << 16 {
                    for (j, i, g) in local.drain(..) {
                        let _ = gains[j][i].try_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some((f32::from_bits(b) + g).to_bits()));
                    }
                }
            }
            for (j, i, g) in local {
                let _ = gains[j][i].try_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some((f32::from_bits(b) + g).to_bits()));
            }
        });
        gains.into_iter().map(|g| g.into_iter().map(|x| f32::from_bits(x.into_inner())).collect()).collect()
    }
    /// Olvido por INFORMACIÓN: en los niveles ≥ `from_level`, borra los contextos que aportan < `theta` bits
    /// (según `info_gain`, calculado sobre esta misma memoria antes de podar).
    pub fn prune_info(&mut self, gains: &[Vec<f32>], from_level: usize, theta: f32) {
        for (j, t) in Arc::make_mut(&mut self.tables).iter_mut().enumerate().skip(from_level) {
            let g = &gains[j];
            assert_eq!(g.len(), t.n_contexts(), "ganancias de otra memoria");
            t.retain(|i, _| g[i] >= theta);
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
        Self::fit_impl(ch, text, alpha, vocab, q, classes, (usize::MAX, 1), 1, 24 << 20)
    }
    /// Ajuste para textos grandes: olvido durante la construcción (niveles ≥ `prune.0`, contextos con
    /// cuenta < `prune.1`) y `threads` hilos para generar los eventos. Mismo resultado que
    /// `fit` + `prune_min_total`.
    pub fn fit_big(ch: Chain, text: &[u8], alpha: &[u8], vocab: usize, prune: (usize, u32), threads: usize) -> Self {
        Self::fit_impl(ch, text, alpha, vocab, crate::trn::Quant::Exact, None, prune, threads, 24 << 20)
    }
    #[allow(clippy::too_many_arguments)]
    fn fit_impl(
        ch: Chain,
        text: &[u8],
        alpha: &[u8],
        vocab: usize,
        q: crate::trn::Quant,
        classes: Option<ClassMap>,
        prune: (usize, u32),
        threads: usize,
        part: usize,
    ) -> Self {
        assert_eq!(ch == Chain::Classes, classes.is_some(), "Chain::Classes necesita un mapa de clases");
        let levels = match ch {
            Chain::Chars(k) => k + 1,
            Chain::Words | Chain::Line | Chain::Classes => 4,
            Chain::Skip => 4,
        };
        let top = levels - 1;
        let cls = classes.as_deref();
        // Conteo por ordenación, un nivel cada vez y en particiones de ≤ `part` posiciones, con eventos
        // empaquetados (clave56 << 8 | símbolo) en un u64:
        //  · nivel superior: cuentas crudas de (contexto, símbolo);
        //  · niveles inferiores: cuentas de continuación = nº de contextos distintos del nivel j+1
        //    seguidos de ese símbolo (los contextos son anidados: el nivel j es función del j+1).
        let n = text.len();
        let parts = n.div_ceil(part).max(1);
        let pack = |k: u64, c: u8| ((k & M56) << 8) | c as u64;
        // partición por los 8 bits altos de la clave56: cada partición es un rango contiguo del orden
        let part_of = |k: u64| (((k & M56) >> 48) as usize * parts) >> 8;
        let par_collect = |f: &(dyn Fn(usize, &mut Vec<(u64, u64)>) + Sync)| -> Vec<(u64, u64)> {
            let chunk = n.div_ceil(threads * 8).max(1);
            let starts: Vec<usize> = (0..n).step_by(chunk).collect();
            let outs = crate::par::par_map(&starts, threads, |&a| {
                let mut v = Vec::new();
                for t in a..(a + chunk).min(n) {
                    f(t, &mut v);
                }
                v
            });
            let mut all = Vec::with_capacity(outs.iter().map(|v| v.len()).sum());
            for v in outs {
                all.extend(v);
            }
            all
        };
        let mut rng = crate::rng::Rng::new(0xB17);
        let mut tables = Vec::with_capacity(levels);
        let mut disc3 = vec![[0.5, 1.0, 1.5]; levels];
        for j in 0..levels {
            let mut ev: Vec<u64> = Vec::new();
            for p in 0..parts {
                if j == top {
                    let mut e: Vec<u64> = par_collect(&|t, v| {
                        let ks = contexts(ch, text, t, alpha, cls);
                        if ks.len() - 1 == top && part_of(ks[top]) == p {
                            v.push((pack(ks[top], text[t]), 0));
                        }
                    })
                    .into_iter()
                    .map(|x| x.0)
                    .collect();
                    e.sort_unstable();
                    ev.extend(e); // particiones en orden → `ev` queda ordenado
                } else {
                    let mut tri = par_collect(&|t, v| {
                        let ks = contexts(ch, text, t, alpha, cls);
                        if j < (ks.len() - 1).min(top) && part_of(ks[j + 1]) == p {
                            v.push((pack(ks[j + 1], text[t]), ks[j]));
                        }
                    });
                    tri.sort_unstable();
                    tri.dedup_by_key(|x| x.0);
                    ev.extend(tri.iter().map(|x| pack(x.1, (x.0 & 0xFF) as u8)));
                }
            }
            if j != top {
                ev.sort_unstable();
            }
            let min_total = if j >= prune.0 { prune.1 } else { 1 };
            let (tb, nn) = Frozen::build_sorted(&ev, q, &mut rng, min_total);
            drop(ev);
            if nn[1] > 0.0 && nn[2] > 0.0 {
                let y = nn[1] / (nn[1] + 2.0 * nn[2]);
                let d1 = 1.0 - 2.0 * y * nn[2] / nn[1];
                let d2 = 2.0 - 3.0 * y * nn[3] / nn[2];
                let d3 = if nn[3] > 0.0 { 3.0 - 4.0 * y * nn[4] / nn[3] } else { 1.5 };
                disc3[j] = [d1.clamp(0.05, 0.99), d2.clamp(0.05, 1.99), d3.clamp(0.05, 2.99)];
            }
            tables.push(tb);
        }
        ChainLm { ch, vocab, classes, tables: Arc::new(tables), disc3 }
    }

    /// P(· | contexto) y si el nivel más específico se encontró. Suma 1.
    pub fn dist(&self, text: &[u8], t: usize, alpha: &[u8]) -> (Vec<f64>, bool) {
        let (p, hit, _) = self.dist_depth(text, t, alpha);
        (p, hit)
    }
    /// Como `dist`, y además la profundidad (nivel más específico encontrado en la memoria).
    pub fn dist_depth(&self, text: &[u8], t: usize, alpha: &[u8]) -> (Vec<f64>, bool, usize) {
        let v = self.vocab;
        let mut depth = 0;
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
            depth = j;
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
        (p, top_hit, depth)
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

/// Inducción de LARGO alcance ("resonancia con todo el pasado"): índice de tamaño FIJO
/// huella(últimos m símbolos) → última posición, sobre todo el texto ya leído (train incluido).
/// Para predecir text[t] se busca, de la m más larga a la más corta, la última aparición VERIFICADA del
/// sufijo; se mide cuánto se alarga la coincidencia hacia atrás y se predice el símbolo que la siguió.
/// La confianza por longitud de coincidencia se estima contando aciertos (sin gradiente).
#[derive(Clone)]
pub struct LongInd {
    pub ms: Vec<usize>,
    bits: u32,
    tables: Vec<Vec<u32>>,
    indexed: usize,
    /// solo se indexan posiciones < `index_until` (usize::MAX = todo lo leído, también test)
    pub index_until: usize,
    /// por cubo de longitud: [aciertos, intentos]
    pub conf: Vec<[f64; 2]>,
}

impl LongInd {
    const MAXLEN: usize = 400;
    pub fn new(ms: Vec<usize>, bits: u32) -> Self {
        let mut ms = ms;
        ms.sort_unstable_by(|a, b| b.cmp(a));
        let tables = ms.iter().map(|_| vec![u32::MAX; 1 << bits]).collect();
        LongInd { ms, bits, tables, indexed: 0, index_until: usize::MAX, conf: vec![[0.0; 2]; 16] }
    }
    fn slot(&self, text: &[u8], i: usize, m: usize) -> usize {
        let h = text[i - m..i].iter().fold(0x51ED_u64 ^ m as u64, |h, &c| hash64(h ^ c as u64));
        (h >> (64 - self.bits)) as usize
    }
    /// Indexa las posiciones [indexed, upto) (posición i = "el sufijo que termina en i fue seguido por text[i]").
    pub fn index(&mut self, text: &[u8], upto: usize) {
        let upto = upto.min(self.index_until);
        for i in self.indexed..upto {
            for k in 0..self.ms.len() {
                let m = self.ms[k];
                if i >= m {
                    let s = self.slot(text, i, m);
                    self.tables[k][s] = i as u32;
                }
            }
        }
        self.indexed = self.indexed.max(upto);
    }
    /// (símbolo predicho, longitud de la coincidencia) para predecir text[t].
    pub fn lookup(&self, text: &[u8], t: usize) -> Option<(u8, usize)> {
        for (k, &m) in self.ms.iter().enumerate() {
            if t < m {
                continue;
            }
            let p = self.tables[k][self.slot(text, t, m)];
            if p == u32::MAX || p as usize >= t {
                continue;
            }
            let p = p as usize;
            if p < m || text[p - m..p] != text[t - m..t] {
                continue; // colisión de huella
            }
            let mut len = m;
            while len < Self::MAXLEN && len < p && text[p - 1 - len] == text[t - 1 - len] {
                len += 1;
            }
            return Some((text[p], len));
        }
        None
    }
    fn bucket(len: usize) -> usize {
        if len < 32 { len / 4 } else { (8 + (len - 32) / 32).min(15) }
    }
    fn dist(&self, hit: Option<(u8, usize)>, vocab: usize) -> Option<Vec<f64>> {
        let (c, len) = hit?;
        let [h, n] = self.conf[Self::bucket(len)];
        let pc = (h + 1.0) / (n + 2.0);
        let mut p = vec![(1.0 - pc) / (vocab - 1) as f64; vocab];
        p[c as usize] = pc;
        Some(p)
    }
    fn learn(&mut self, hit: Option<(u8, usize)>, y: u8) {
        if let Some((c, len)) = hit {
            let b = &mut self.conf[Self::bucket(len)];
            b[0] += (c == y) as u8 as f64;
            b[1] += 1.0;
        }
    }
    /// estado de resonancia para el selector: 0 sin coincidencia, 1 corta (<16), 2 media (<32), 3 larga
    fn state(hit: Option<(u8, usize)>) -> usize {
        match hit {
            None => 0,
            Some((_, l)) if l < 16 => 1,
            Some((_, l)) if l < 32 => 2,
            _ => 3,
        }
    }
    pub fn bytes(&self) -> usize {
        self.tables.len() * 4 << self.bits
    }
}

/// Calibración secundaria POR CONTEO (SSE, al estilo de la "secondary escape estimation" de PPMII):
/// para el símbolo más probable de la mezcla, se cuenta cuántas veces acierta en cada nivel de confianza
/// (33 cubos en escala logit, con interpolación entre los dos vecinos) y en cada selector, y la probabilidad
/// se corrige con esa frecuencia: p' = ½·p + ½·frecuencia. Sin gradiente: solo cuentas.
#[derive(Clone)]
pub struct Sse {
    tab: Vec<[f64; 2]>,
}

impl Sse {
    const NB: usize = 33;
    const PRIOR: f64 = 2.0;
    pub fn new(n_sel: usize) -> Self {
        Sse { tab: vec![[0.0; 2]; n_sel * Self::NB] }
    }
    fn pos(pa: f64) -> (usize, f64) {
        let pa = pa.clamp(1e-6, 1.0 - 1e-6);
        let x = ((pa / (1.0 - pa)).ln().clamp(-8.0, 8.0) + 8.0) * 2.0;
        let lo = (x.floor() as usize).min(Self::NB - 2);
        (lo, x - lo as f64)
    }
    fn rate(&self, s: usize, b: usize) -> f64 {
        let center = 1.0 / (1.0 + (-(b as f64 / 2.0 - 8.0)).exp());
        let [h, n] = self.tab[s * Self::NB + b];
        (h + Self::PRIOR * center) / (n + Self::PRIOR)
    }
    /// Corrige `p` en el sitio; devuelve (símbolo más probable, cubo, fracción) para aprender después.
    fn apply(&self, p: &mut [f64], s: usize) -> (usize, usize, f64) {
        let a = (0..p.len()).max_by(|x, y| p[*x].partial_cmp(&p[*y]).unwrap()).unwrap();
        let pa = p[a];
        let (lo, f) = Self::pos(pa);
        let r = (1.0 - f) * self.rate(s, lo) + f * self.rate(s, lo + 1);
        let pn = (0.5 * pa + 0.5 * r).clamp(1e-6, 1.0 - 1e-6);
        let k = if pa < 1.0 { (1.0 - pn) / (1.0 - pa) } else { 0.0 };
        for (i, x) in p.iter_mut().enumerate() {
            *x = if i == a { pn } else { *x * k };
        }
        (a, lo, f)
    }
    fn learn(&mut self, s: usize, (a, lo, f): (usize, usize, f64), y: u8) {
        let hit = (a == y as usize) as u8 as f64;
        let t = &mut self.tab[s * Self::NB + lo];
        t[0] += (1.0 - f) * hit;
        t[1] += 1.0 - f;
        let t = &mut self.tab[s * Self::NB + lo + 1];
        t[0] += f * hit;
        t[1] += f;
    }
}

pub struct Mixture {
    /// calibración secundaria por conteo (opcional)
    pub sse: Option<Sse>,
    /// si es true, el selector incluye la profundidad encontrada por el primer experto (4 cubos, ×4 selectores)
    pub depth_sel: bool,
    /// inducción de largo alcance (opcional; si está, es el último experto y el selector se multiplica ×4)
    pub long: Option<LongInd>,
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
        self.experts.len() + self.ind_m.len() + self.long.is_some() as usize
    }
    pub fn new(experts: Vec<ChainLm>, ind_m: Vec<usize>, win: usize, alpha_share: f64, vocab: usize) -> Self {
        let n = experts.len() + ind_m.len();
        Mixture { sse: None, depth_sel: false, long: None, experts, ind_m, win, alpha_share, w: vec![vec![1.0 / n as f64; n]; 8], w_sum: vec![vec![0.0; n]; 8], vocab }
    }
    /// Añade la inducción de largo alcance e indexa text[..upto] (memoria leída antes de val).
    pub fn with_long(mut self, mut l: LongInd, text: &[u8], upto: usize) -> Self {
        l.index(text, upto);
        self.long = Some(l);
        self.reset_weights();
        self
    }
    /// Selector consciente de la profundidad del contexto encontrado (cuánto "resonó" la memoria).
    pub fn with_depth(mut self) -> Self {
        self.depth_sel = true;
        self.reset_weights();
        self
    }
    /// Añade la calibración secundaria por conteo (llamar después de `with_long`/`with_depth`).
    pub fn with_sse(mut self) -> Self {
        self.sse = Some(Sse::new(self.n_sel()));
        self
    }
    fn n_sel(&self) -> usize {
        8 * if self.long.is_some() { 4 } else { 1 } * if self.depth_sel { 4 } else { 1 }
    }
    fn reset_weights(&mut self) {
        let (n, ns) = (self.n_experts(), self.n_sel());
        self.w = vec![vec![1.0 / n as f64; n]; ns];
        self.w_sum = vec![vec![0.0; n]; ns];
    }

    /// Distribución mezclada para predecir text[t]; devuelve también las predicciones de cada experto.
    fn predict(&self, text: &[u8], t: usize, alpha: &[u8]) -> (Vec<f64>, Vec<Option<Vec<f64>>>, usize) {
        let mut preds: Vec<Option<Vec<f64>>> = vec![];
        let (mut top_hit, mut depth) = (false, 0);
        for (i, e) in self.experts.iter().enumerate() {
            let (p, hit, d) = e.dist_depth(text, t, alpha);
            if i == 0 {
                top_hit = hit;
                depth = d;
            }
            preds.push(Some(p));
        }
        for &m in &self.ind_m {
            preds.push(induction(text, t, self.vocab, m, self.win));
        }
        let mut s = selector(text, t, alpha, top_hit);
        if let Some(l) = &self.long {
            let hit = l.lookup(text, t);
            preds.push(l.dist(hit, self.vocab));
            s += 8 * LongInd::state(hit);
        }
        if self.depth_sel {
            // cubos de profundidad: 0–2, 3–4, 5–6, ≥ 7
            let db = match depth { 0..=2 => 0, 3..=4 => 1, 5..=6 => 2, _ => 3 };
            s += db * 8 * if self.long.is_some() { 4 } else { 1 };
        }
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
            if let Some(l) = &mut self.long {
                l.index(text, t);
            }
            let (mut p, preds, s) = self.predict(text, t, alpha);
            let p_mix_raw = p.clone();
            let sse_state = self.sse.as_ref().map(|q| q.apply(&mut p, s));
            let y = text[t];
            bits -= p[y as usize].max(1e-300).log2();
            let am = (0..p.len()).max_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap()).unwrap();
            ok += (am == y as usize) as usize;
            if learn {
                // los pesos de la mezcla se actualizan con la probabilidad de la mezcla SIN calibrar
                self.update(&preds, s, y, p_mix_raw[y as usize]);
                if let (Some(q), Some(st)) = (&mut self.sse, sse_state) {
                    q.learn(s, st, y);
                }
                if let Some(l) = &mut self.long {
                    let hit = l.lookup(text, t);
                    l.learn(hit, y);
                }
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
    fn long_induction_finds_verified_matches() {
        let text: Vec<u8> = b"abcdefghij0123456789 the quick brown fox jumps; abcdefghij0123456789 the quick brown fox jumps".iter().map(|c| c % 50).collect();
        let mut l = LongInd::new(vec![8, 16], 10);
        let half = text.len() / 2 + 3;
        l.index(&text, half);
        // a mitad de la segunda copia, el sufijo ya apareció en la primera: predice el símbolo siguiente
        let t = half + 20;
        l.index(&text, t);
        let (c, len) = l.lookup(&text, t).expect("debe encontrar la coincidencia");
        assert_eq!(c, text[t]);
        assert!(len >= 16, "len {len}");
        // texto sin repeticiones: no hay coincidencia
        let mut rng = crate::rng::Rng::new(3);
        let fresh: Vec<u8> = (0..200).map(|_| (rng.next_u64() % 256) as u8).collect();
        let mut l2 = LongInd::new(vec![8], 10);
        l2.index(&fresh, 150);
        assert!(l2.lookup(&fresh, 150).is_none());
    }

    #[test]
    fn fit_big_equals_fit_then_prune() {
        let mut rng = crate::rng::Rng::new(9);
        let s: String = (0..30000).map(|_| b"ab cd\nefab"[(rng.next_u64() % 10) as usize] as char).collect();
        let mut alpha: Vec<u8> = s.bytes().collect();
        alpha.sort_unstable();
        alpha.dedup();
        let mut idx = [0u8; 256];
        for (i, &c) in alpha.iter().enumerate() {
            idx[c as usize] = i as u8;
        }
        let text: Vec<u8> = s.bytes().map(|c| idx[c as usize]).collect();
        for ch in [Chain::Chars(6), Chain::Words] {
            let mut a = ChainLm::fit(ch, &text, &alpha, alpha.len());
            a.prune_min_total(2, 3);
            // 5 particiones y 3 hilos
            let b = ChainLm::fit_impl(ch, &text, &alpha, alpha.len(), crate::trn::Quant::Exact, None, (2, 3), 3, 7000);
            assert_eq!(a.n_contexts(), b.n_contexts());
            assert_eq!(a.n_entries(), b.n_entries());
            for t in [0, 5, 77, 1234, 29999] {
                assert_eq!(a.dist(&text, t, &alpha).0, b.dist(&text, t, &alpha).0);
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
