//! Dos sabores de SDR:
//!
//! * [`Flat`]: SDR plano tal como lo describe el paper (conjunto de W índices en [0, D)),
//!   con XOR/OR/AND literales. Se usa para AUDITAR la teoría original.
//! * [`Block`]: código disperso segmentado (Anexo A) — W segmentos de tamaño L, exactamente
//!   un bit activo por segmento. Corrección clave: el binding es SUMA MODULAR del índice dentro
//!   del segmento (biyectiva ⇒ unbinding exacto y conserva "1 bit por segmento"), en lugar del
//!   XOR + "reparación" del Anexo A, que no es invertible.
use crate::rng::{hash64, Rng};

// ───────────────────────────── SDR plano (paper literal) ─────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flat {
    /// índices activos, ordenados y sin repetir
    pub bits: Vec<u32>,
}

impl Flat {
    pub fn random(d: usize, w: usize, rng: &mut Rng) -> Self {
        let mut b: Vec<u32> = rng.sample_distinct(d, w).into_iter().map(|x| x as u32).collect();
        b.sort_unstable();
        Flat { bits: b }
    }
    pub fn len(&self) -> usize {
        self.bits.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }
    fn merge(a: &[u32], b: &[u32], keep_a: bool, keep_b: bool, keep_both: bool) -> Vec<u32> {
        let (mut i, mut j) = (0, 0);
        let mut out = Vec::with_capacity(a.len() + b.len());
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                if keep_a {
                    out.push(a[i]);
                }
                i += 1;
            } else if a[i] > b[j] {
                if keep_b {
                    out.push(b[j]);
                }
                j += 1;
            } else {
                if keep_both {
                    out.push(a[i]);
                }
                i += 1;
                j += 1;
            }
        }
        if keep_a {
            out.extend_from_slice(&a[i..]);
        }
        if keep_b {
            out.extend_from_slice(&b[j..]);
        }
        out
    }
    pub fn or(&self, o: &Flat) -> Flat {
        Flat { bits: Self::merge(&self.bits, &o.bits, true, true, true) }
    }
    pub fn xor(&self, o: &Flat) -> Flat {
        Flat { bits: Self::merge(&self.bits, &o.bits, true, true, false) }
    }
    pub fn and(&self, o: &Flat) -> Flat {
        Flat { bits: Self::merge(&self.bits, &o.bits, false, false, true) }
    }
    pub fn overlap(&self, o: &Flat) -> usize {
        let (mut i, mut j, mut c) = (0, 0, 0);
        while i < self.bits.len() && j < o.bits.len() {
            if self.bits[i] < o.bits[j] {
                i += 1;
            } else if self.bits[i] > o.bits[j] {
                j += 1;
            } else {
                c += 1;
                i += 1;
                j += 1;
            }
        }
        c
    }
    /// Thinning por fatiga (Fase 3): conserva los `w` bits con MAYOR energía (menos fatigados).
    /// Desempate determinista por índice.
    pub fn thin(&self, w: usize, energy: &[f64]) -> Flat {
        if self.bits.len() <= w {
            return self.clone();
        }
        let mut v: Vec<u32> = self.bits.clone();
        v.sort_by(|a, b| energy[*b as usize].partial_cmp(&energy[*a as usize]).unwrap().then(a.cmp(b)));
        v.truncate(w);
        v.sort_unstable();
        Flat { bits: v }
    }
}

// ───────────────────────────── SDR segmentado (Anexo A corregido) ─────────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct Space {
    /// número de segmentos (= bits activos)
    pub w: usize,
    /// tamaño de cada segmento (D = w·l)
    pub l: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block(pub Vec<u16>);

impl Space {
    pub fn new(w: usize, l: usize) -> Self {
        assert!(l >= 2 && l <= u16::MAX as usize);
        Space { w, l }
    }
    pub fn d(&self) -> usize {
        self.w * self.l
    }
    pub fn random(&self, rng: &mut Rng) -> Block {
        Block((0..self.w).map(|_| rng.below(self.l) as u16).collect())
    }
    /// SDR pseudoaleatorio determinista a partir de una clave (no necesita guardar el codebook).
    pub fn hashed(&self, key: u64) -> Block {
        Block((0..self.w).map(|s| (hash64(key ^ hash64(s as u64 + 0x51ED)) % self.l as u64) as u16).collect())
    }
    /// Binding: suma modular por segmento. Biyectiva: unbind(bind(a,b),b) == a.
    pub fn bind(&self, a: &Block, b: &Block) -> Block {
        let l = self.l as u32;
        Block(a.0.iter().zip(&b.0).map(|(x, y)| ((*x as u32 + *y as u32) % l) as u16).collect())
    }
    pub fn unbind(&self, a: &Block, b: &Block) -> Block {
        let l = self.l as u32;
        Block(a.0.iter().zip(&b.0).map(|(x, y)| ((*x as u32 + l - *y as u32) % l) as u16).collect())
    }
    /// Permutación de segmentos (rotación cíclica en k): rol "siguiente" / orden.
    pub fn permute(&self, a: &Block, k: usize) -> Block {
        let w = self.w;
        Block((0..w).map(|i| a.0[(i + w - (k % w)) % w]).collect())
    }
    /// Resonancia = popcount(AND) = nº de segmentos coincidentes.
    pub fn overlap(&self, a: &Block, b: &Block) -> usize {
        a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count()
    }
    /// Bundling: superposición con resolución de conflictos POR SEGMENTO por mayoría de votos
    /// (el Anexo A usa "energía local", que con energías iniciales iguales favorece siempre al
    /// primer operando). Desempate determinista por hash(semilla, segmento).
    pub fn bundle(&self, items: &[&Block], tie_seed: u64) -> Block {
        let mut out = Vec::with_capacity(self.w);
        let mut counts = vec![0u32; self.l];
        for s in 0..self.w {
            counts.iter_mut().for_each(|c| *c = 0);
            for it in items {
                counts[it.0[s] as usize] += 1;
            }
            let mx = *counts.iter().max().unwrap();
            let cands: Vec<usize> = (0..self.l).filter(|&i| counts[i] == mx).collect();
            let pick = cands[(hash64(tie_seed ^ (s as u64).wrapping_mul(0x9E37)) % cands.len() as u64) as usize];
            out.push(pick as u16);
        }
        Block(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_bind_is_invertible_and_dissimilar() {
        let sp = Space::new(512, 64);
        let mut r = Rng::new(1);
        for _ in 0..50 {
            let a = sp.random(&mut r);
            let b = sp.random(&mut r);
            let c = sp.bind(&a, &b);
            assert_eq!(sp.unbind(&c, &b), a);
            // el resultado del binding NO se parece a los operandos (~W/L coincidencias por azar)
            assert!(sp.overlap(&c, &a) < 30, "{}", sp.overlap(&c, &a));
        }
    }

    #[test]
    fn block_bundle_keeps_members_similar() {
        let sp = Space::new(1024, 32);
        let mut r = Rng::new(2);
        let xs: Vec<Block> = (0..3).map(|_| sp.random(&mut r)).collect();
        let refs: Vec<&Block> = xs.iter().collect();
        let b = sp.bundle(&refs, 7);
        let other = sp.random(&mut r);
        for x in &xs {
            assert!(sp.overlap(&b, x) > 250, "{}", sp.overlap(&b, x));
        }
        assert!(sp.overlap(&b, &other) < 60);
    }

    #[test]
    fn flat_ops() {
        let a = Flat { bits: vec![1, 5, 9] };
        let b = Flat { bits: vec![5, 9, 12] };
        assert_eq!(a.or(&b).bits, vec![1, 5, 9, 12]);
        assert_eq!(a.xor(&b).bits, vec![1, 12]);
        assert_eq!(a.and(&b).bits, vec![5, 9]);
        assert_eq!(a.overlap(&b), 2);
        let e = vec![0.0, 0.9, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.7];
        assert_eq!(a.or(&b).thin(2, &e).bits, vec![1, 12]);
    }

    #[test]
    fn permute_roundtrip() {
        let sp = Space::new(10, 8);
        let mut r = Rng::new(3);
        let a = sp.random(&mut r);
        assert_eq!(sp.permute(&sp.permute(&a, 3), 7), a);
    }
}
