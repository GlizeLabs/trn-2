//! Tres TRN:
//!
//! * [`Literal`]  — la especificación tal cual (SDR plano, XOR disperso, OR, thinning por fatiga,
//!   tokens mutables por acumulación contextual, memoria asociativa 1-NN por popcount(AND)).
//! * [`Mem`]      — v3 corregida: códigos segmentados, binding modular, bundling por mayoría
//!   por segmento, memoria asociativa k-NN por resonancia.
//! * [`Proto`]    — v4: mismos códigos, pero la memoria asociativa es una tabla de contadores
//!   enteros por (segmento, índice, clase) — "surcos" de la sección de almacenamiento —
//!   entrenada por sedimentación + refuerzo por error (sin gradientes, sin floats).
use crate::rng::{hash64, Rng};
use crate::sdr::{Block, Flat, Space};

// ═════════════════════════════════ Codificador de secuencias ═════════════════════════════════

/// Qué rasgos topológicos se extraen de una secuencia (todos son SDRs segmentados).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Enc {
    /// token ⊛ P_i  (binding posicional de la Sección 4)
    pub pos: bool,
    /// token ⊛ R_k, con k = distancia al FINAL de la secuencia
    pub rpos: bool,
    /// token sin posición (bolsa de palabras)
    pub bag: bool,
    /// n-gramas encadenados sin posición: t_i ⊛ ρ(t_{i+1}) ⊛ ρ²(t_{i+2})…, para n = 2..=ngram
    pub ngram: usize,
    /// además, n-gramas anclados a su distancia al final (n-grama ⊛ R_k)
    pub ngram_anchor: bool,
    /// pares (t_i ⊛ P_i) ⊛ ρ(t_j ⊛ P_j), i < j  (conjunciones de orden 2 ⇒ no linealidad)
    pub pairs: bool,
    /// sonda de inducción (Fase 3 del paper, genérica): para cada bigrama previo t_i ⊛ ρ t_{i+1},
    /// rasgo = ρ⁻¹((t_i ⊛ ρ t_{i+1}) ⊘ t_último). Si t_i = t_último el rasgo es EXACTAMENTE t_{i+1}
    /// ("qué siguió antes al último token"); si no, es ruido pseudoaleatorio.
    pub induct: bool,
}

impl Enc {
    pub const fn new() -> Self {
        Enc { pos: false, rpos: false, bag: false, ngram: 0, ngram_anchor: false, pairs: false, induct: false }
    }
}

impl Enc {
    pub fn name(&self) -> String {
        let mut s = vec![];
        if self.pos {
            s.push("pos".to_string());
        }
        if self.rpos {
            s.push("rpos".to_string());
        }
        if self.bag {
            s.push("bag".to_string());
        }
        if self.ngram >= 2 {
            s.push(format!("{}gram{}", self.ngram, if self.ngram_anchor { "@fin" } else { "" }));
        }
        if self.pairs {
            s.push("pairs".to_string());
        }
        if self.induct {
            s.push("induct".to_string());
        }
        s.join("+")
    }
}

pub struct Codebook {
    pub sp: Space,
    seed: u64,
}

impl Codebook {
    pub fn new(sp: Space, seed: u64) -> Self {
        Codebook { sp, seed }
    }
    pub fn tok(&self, t: usize) -> Block {
        self.sp.hashed(hash64(self.seed ^ 0xA11CE) ^ (t as u64))
    }
    pub fn pos(&self, i: usize) -> Block {
        self.sp.hashed(hash64(self.seed ^ 0xB0B) ^ ((i as u64) << 20))
    }
    pub fn role(&self, r: usize) -> Block {
        self.sp.hashed(hash64(self.seed ^ 0xC0DE) ^ ((r as u64) << 24))
    }

    pub fn features(&self, x: &[usize], e: &Enc) -> Vec<Block> {
        let sp = &self.sp;
        let toks: Vec<Block> = x.iter().map(|&t| self.tok(t)).collect();
        let mut f = vec![];
        let tp: Vec<Block> = toks.iter().enumerate().map(|(i, t)| sp.bind(t, &self.pos(i))).collect();
        if e.pos {
            f.extend(tp.iter().cloned());
        }
        let n_x = x.len();
        if e.rpos {
            for (i, t) in toks.iter().enumerate() {
                f.push(sp.bind(t, &self.role(200 + (n_x - 1 - i))));
            }
        }
        if e.bag {
            f.extend(toks.iter().cloned());
        }
        for n in 2..=e.ngram {
            for i in 0..x.len().saturating_sub(n - 1) {
                let mut g = toks[i].clone();
                for k in 1..n {
                    g = sp.bind(&g, &sp.permute(&toks[i + k], k));
                }
                // marca el orden n para que distintos n no colisionen estructuralmente
                g = sp.bind(&g, &self.role(100 + n));
                if e.ngram_anchor {
                    f.push(sp.bind(&g, &self.role(300 + (n_x - (i + n)))));
                }
                f.push(g);
            }
        }
        if e.pairs {
            for i in 0..x.len() {
                for j in i + 1..x.len() {
                    f.push(sp.bind(&tp[i], &sp.permute(&tp[j], 1)));
                }
            }
        }
        if e.induct && x.len() >= 3 {
            // superposición como multiconjunto (la memoria v4 es lineal: sumar rasgos = bundling sin pérdida)
            let q = &toks[x.len() - 1];
            for i in 0..x.len() - 2 {
                let big = sp.bind(&toks[i], &sp.permute(&toks[i + 1], 1));
                let probe = sp.permute(&sp.unbind(&big, q), sp.w - 1);
                f.push(sp.bind(&probe, &self.role(400)));
            }
        }
        f
    }
}

// ═════════════════════════════════ TRN v4: memoria de prototipos ═════════════════════════════════

/// Tabla de contadores [segmento][índice][clase] con promedio perezoso (perceptrón promediado).
#[derive(Clone)]
pub struct ProtoMem {
    pub sp: Space,
    pub c: usize,
    w: Vec<i32>,
    /// acumulador para el promedio: u += t·Δ
    u: Vec<i64>,
    t: i64,
}

impl ProtoMem {
    pub fn new(sp: Space, c: usize) -> Self {
        let n = sp.w * sp.l * c;
        ProtoMem { sp, c, w: vec![0; n], u: vec![0; n], t: 1 }
    }
    #[inline]
    fn cell(&self, s: usize, idx: u16) -> usize {
        (s * self.sp.l + idx as usize) * self.c
    }
    /// Resonancia de cada clase: Σ_rasgos Σ_segmentos contador[seg][idx][clase].
    pub fn scores(&self, feats: &[Block], averaged: bool) -> Vec<f64> {
        let mut sc = vec![0i64; self.c];
        let mut su = vec![0i64; self.c];
        for f in feats {
            for (s, &idx) in f.0.iter().enumerate() {
                let b = self.cell(s, idx);
                for k in 0..self.c {
                    sc[k] += self.w[b + k] as i64;
                }
                if averaged {
                    for k in 0..self.c {
                        su[k] += self.u[b + k];
                    }
                }
            }
        }
        if averaged {
            (0..self.c).map(|k| sc[k] as f64 - su[k] as f64 / self.t as f64).collect()
        } else {
            sc.iter().map(|&v| v as f64).collect()
        }
    }
    pub fn predict(&self, feats: &[Block], averaged: bool) -> usize {
        argmax(&self.scores(feats, averaged))
    }
    pub fn update(&mut self, feats: &[Block], class: usize, delta: i32) {
        let t = self.t;
        for f in feats {
            for (s, &idx) in f.0.iter().enumerate() {
                let b = self.cell(s, idx) + class;
                self.w[b] += delta;
                self.u[b] += t * delta as i64;
            }
        }
    }
    pub fn tick(&mut self) {
        self.t += 1;
    }
    pub fn n_cells(&self) -> usize {
        self.w.len()
    }
    pub fn nnz(&self) -> usize {
        self.w.iter().filter(|&&v| v != 0).count()
    }
}

pub fn argmax(v: &[f64]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// TRN v4 para salidas por posición (o una sola salida): una memoria por posición de salida.
pub struct Proto {
    pub cb: Codebook,
    pub enc: Enc,
    pub mems: Vec<ProtoMem>,
}

#[derive(Clone, Debug)]
pub struct ProtoCfg {
    pub w: usize,
    pub l: usize,
    pub enc: Enc,
    pub max_epochs: usize,
    pub patience: usize,
    /// margen de resonancia exigido, en unidades de (nº rasgos × W)
    pub margin: f64,
    /// pasada inicial de sedimentación (conteo puro) antes del refuerzo
    pub sediment: bool,
    /// usar el promedio temporal de los contadores en inferencia
    pub averaged: bool,
}

impl Proto {
    pub fn new(sp: Space, enc: Enc, n_out_pos: usize, classes: usize, seed: u64) -> Self {
        Proto { cb: Codebook::new(sp, seed), enc, mems: (0..n_out_pos).map(|_| ProtoMem::new(sp, classes)).collect() }
    }
    pub fn predict_feats(&self, f: &[Block], averaged: bool) -> Vec<usize> {
        self.mems.iter().map(|m| m.predict(f, averaged)).collect()
    }
    pub fn n_cells(&self) -> usize {
        self.mems.iter().map(|m| m.n_cells()).sum()
    }
    /// contadores distintos de cero (la información realmente almacenada)
    pub fn nnz(&self) -> usize {
        self.mems.iter().map(|m| m.nnz()).sum()
    }
}

/// Entrena TRN v4. Opcionalmente 1) sedimentación (cada ejemplo deja su surco en la clase correcta);
/// 2) épocas de refuerzo por error con margen: si la resonancia de la clase correcta no supera a la
/// rival más fuerte por `margin·(nº rasgos·W)`, se refuerza la correcta (+1) y se erosiona la rival (−1).
/// Early stopping por exactitud de validación; se restaura el mejor estado.
pub fn train_proto(
    cfg: &ProtoCfg,
    n_out_pos: usize,
    classes: usize,
    train: &[crate::transformer::Ex],
    val: &[crate::transformer::Ex],
    seed: u64,
) -> (Proto, f64, usize) {
    let sp = Space::new(cfg.w, cfg.l);
    let mut m = Proto::new(sp, cfg.enc, n_out_pos, classes, seed);
    let tf: Vec<Vec<Block>> = train.iter().map(|e| m.cb.features(&e.x, &cfg.enc)).collect();
    let vf: Vec<Vec<Block>> = val.iter().map(|e| m.cb.features(&e.x, &cfg.enc)).collect();
    let ign = crate::ag::IGNORE;
    if cfg.sediment {
        for (f, e) in tf.iter().zip(train) {
            for (j, &y) in e.y.iter().enumerate() {
                if y != ign {
                    m.mems[j].update(f, y, 1);
                }
            }
            for mm in &mut m.mems {
                mm.tick();
            }
        }
    }
    let avg = cfg.averaged;
    let eval = |m: &Proto| -> f64 {
        let (mut ok, mut n) = (0, 0);
        for (f, e) in vf.iter().zip(val) {
            let p = m.predict_feats(f, avg);
            for (a, b) in p.iter().zip(&e.y) {
                if *b != ign {
                    n += 1;
                    ok += (a == b) as usize;
                }
            }
        }
        ok as f64 / n.max(1) as f64
    };
    let mut best = if cfg.sediment { eval(&m) } else { -1.0 };
    let mut best_m = m.mems.clone();
    let mut best_ep = 0;
    let mut bad = 0;
    let mut rng = Rng::new(seed ^ 0xFEED);
    let mut order: Vec<usize> = (0..train.len()).collect();
    for ep in 1..=cfg.max_epochs {
        rng.shuffle(&mut order);
        let mut updates = 0;
        for &i in &order {
            let f = &tf[i];
            let need = cfg.margin * (f.len() * sp.w) as f64;
            for (j, &y) in train[i].y.iter().enumerate() {
                if y == ign {
                    continue;
                }
                let s = m.mems[j].scores(f, false);
                let mut rival = usize::MAX;
                for c in 0..s.len() {
                    if c != y && (rival == usize::MAX || s[c] > s[rival]) {
                        rival = c;
                    }
                }
                if s[y] - s[rival] <= need {
                    updates += 1;
                    m.mems[j].update(f, y, 1);
                    m.mems[j].update(f, rival, -1);
                }
            }
            for mm in &mut m.mems {
                mm.tick();
            }
        }
        let v = eval(&m);
        if v > best {
            best = v;
            best_m = m.mems.clone();
            best_ep = ep;
            bad = 0;
        } else {
            bad += 1;
        }
        if updates == 0 || best >= 1.0 || bad >= cfg.patience {
            break;
        }
    }
    m.mems = best_m;
    (m, best, best_ep)
}

/// Predicción con el modo (promediado o no) con el que se entrenó/seleccionó.
pub fn proto_predict(m: &Proto, x: &[usize], averaged: bool) -> Vec<usize> {
    let f = m.cb.features(x, &m.enc);
    m.predict_feats(&f, averaged)
}

// ═════════════════════════════════ TRN v3 corregida: memoria k-NN ═════════════════════════════════

pub struct Mem {
    pub cb: Codebook,
    pub enc: Enc,
    keys: Vec<Block>,
    vals: Vec<Vec<usize>>,
    pub k: usize,
    classes: usize,
}

impl Mem {
    pub fn new(sp: Space, enc: Enc, classes: usize, k: usize, seed: u64) -> Self {
        Mem { cb: Codebook::new(sp, seed), enc, keys: vec![], vals: vec![], k, classes }
    }
    fn key(&self, x: &[usize]) -> Block {
        let f = self.cb.features(x, &self.enc);
        let r: Vec<&Block> = f.iter().collect();
        self.cb.sp.bundle(&r, 0xD1CE)
    }
    pub fn store(&mut self, x: &[usize], y: &[usize]) {
        let k = self.key(x);
        self.keys.push(k);
        self.vals.push(y.to_vec());
    }
    /// Resonancia: los k recuerdos con mayor popcount(AND) votan (peso = solapamiento).
    pub fn predict(&self, x: &[usize]) -> Vec<usize> {
        let q = self.key(x);
        let mut sc: Vec<(usize, usize)> = self.keys.iter().enumerate().map(|(i, k)| (self.cb.sp.overlap(&q, k), i)).collect();
        sc.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let n_out = self.vals[0].len();
        (0..n_out)
            .map(|j| {
                let mut votes = vec![0.0; self.classes];
                for &(ov, i) in sc.iter().take(self.k) {
                    let y = self.vals[i][j];
                    if y != crate::ag::IGNORE {
                        votes[y] += ov as f64;
                    }
                }
                argmax(&votes)
            })
            .collect()
    }
    pub fn n_stored_bits(&self) -> usize {
        self.keys.len() * self.cb.sp.w
    }
}

// ═════════════════════════════════ TRN literal (paper) ═════════════════════════════════

pub struct Literal {
    pub d: usize,
    pub w: usize,
    tokens: Vec<Option<Flat>>,
    positions: Vec<Flat>,
    energy: Vec<f64>,
    keys: Vec<Flat>,
    vals: Vec<Vec<usize>>,
    rng: Rng,
    /// Acumulación contextual (Sección 3): deformar los SDR de los tokens durante el entrenamiento.
    pub contextual: bool,
    pub fatigue: f64,
    pub recovery: f64,
}

impl Literal {
    pub fn new(d: usize, w: usize, vocab: usize, max_len: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let positions = (0..max_len).map(|_| Flat::random(d, w, &mut rng)).collect();
        Literal {
            d,
            w,
            tokens: vec![None; vocab],
            positions,
            energy: vec![1.0; d],
            keys: vec![],
            vals: vec![],
            rng,
            contextual: true,
            fatigue: 0.99,
            recovery: 0.001,
        }
    }
    /// SDR actual (mutable) del token t.
    pub fn token_sdr(&mut self, t: usize) -> Flat {
        self.tok(t)
    }
    fn tok(&mut self, t: usize) -> Flat {
        if self.tokens[t].is_none() {
            let (d, w) = (self.d, self.w);
            self.tokens[t] = Some(Flat::random(d, w, &mut self.rng));
        }
        self.tokens[t].clone().unwrap()
    }
    /// Sección 4 + Fase 1 de inferencia: (V_t ⊕ P_i) ∪ … , luego thinning a W bits.
    pub fn encode(&mut self, x: &[usize]) -> Flat {
        let mut acc = Flat { bits: vec![] };
        for (i, &t) in x.iter().enumerate() {
            let b = self.tok(t).xor(&self.positions[i]);
            acc = acc.or(&b);
        }
        acc.thin(self.w, &self.energy)
    }
    fn fatigue_step(&mut self, s: &Flat) {
        let mut on = vec![false; self.d];
        for &b in &s.bits {
            on[b as usize] = true;
        }
        for (i, e) in self.energy.iter_mut().enumerate() {
            if on[i] {
                *e *= self.fatigue;
            } else {
                *e += (1.0 - *e) * self.recovery;
            }
        }
    }
    pub fn train(&mut self, x: &[usize], y: &[usize]) {
        let key = self.encode(x);
        self.keys.push(key.clone());
        self.vals.push(y.to_vec());
        self.fatigue_step(&key);
        if self.contextual {
            // Fase 2: cada token se fusiona (OR) con el contexto y se adelgaza por fatiga.
            for i in 0..x.len() {
                let mut ctx = Flat { bits: vec![] };
                for j in 0..x.len() {
                    if j != i {
                        ctx = ctx.or(&self.tok(x[j]));
                    }
                }
                let fused = self.tok(x[i]).or(&ctx);
                let thinned = fused.thin(self.w, &self.energy);
                self.fatigue_step(&thinned);
                self.tokens[x[i]] = Some(thinned);
            }
        }
    }
    pub fn predict(&mut self, x: &[usize]) -> Vec<usize> {
        let q = self.encode(x);
        let mut best = 0;
        let mut bo = 0;
        for (i, k) in self.keys.iter().enumerate() {
            let o = q.overlap(k);
            if o > bo {
                bo = o;
                best = i;
            }
        }
        self.vals[best].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::Ex;

    #[test]
    fn proto_learns_copy_from_few_examples() {
        let mut r = Rng::new(9);
        let mk = |r: &mut Rng| {
            let x: Vec<usize> = (0..6).map(|_| r.below(8)).collect();
            Ex { y: x.clone(), x }
        };
        let tr: Vec<Ex> = (0..60).map(|_| mk(&mut r)).collect();
        let va: Vec<Ex> = (0..200).map(|_| mk(&mut r)).collect();
        let cfg = ProtoCfg { w: 128, l: 64, enc: Enc { pos: true, ..Enc::new() }, max_epochs: 50, patience: 10, margin: 4.0, sediment: false, averaged: false };
        let (m, v, _) = train_proto(&cfg, 6, 8, &tr, &va, 1);
        assert!(v > 0.99, "val {v}");
        let p = proto_predict(&m, &va[0].x, false);
        assert_eq!(p, va[0].y);
    }

    #[test]
    fn proto_solves_xor_with_pairs() {
        let data: Vec<Ex> =
            [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)].iter().map(|&(a, b, y)| Ex { x: vec![a, b], y: vec![y] }).collect();
        let cfg = ProtoCfg { w: 64, l: 32, enc: Enc { pos: true, pairs: true, ..Enc::new() }, max_epochs: 50, patience: 50, margin: 1.0, sediment: false, averaged: false };
        let (m, v, _) = train_proto(&cfg, 1, 2, &data, &data, 3);
        assert_eq!(v, 1.0);
        for e in &data {
            assert_eq!(proto_predict(&m, &e.x, false), e.y);
        }
    }

    #[test]
    fn literal_order_is_not_captured_by_sparse_xor() {
        // "juan golpeó pedro" vs "pedro golpeó juan": con XOR disperso los códigos son casi iguales.
        let mut t = Literal::new(10_000, 200, 3, 3, 1);
        let a = t.encode(&[0, 1, 2]);
        let b = t.encode(&[2, 1, 0]);
        assert!(a.overlap(&b) as f64 > 0.9 * a.len() as f64, "{} / {}", a.overlap(&b), a.len());
    }
}

// ═════════════════════════════ TRN v5: surcos + fatiga (sin neuronas) ═════════════════════════════
//
// Ni pesos, ni corrección de error, ni gradientes. Entrenar = guardar: cada ejemplo incrementa UNA vez
// el contador de las celdas (segmento, índice) que activan sus rasgos, en la fila de su clase
// ("surcos", Sección 5 del paper). Inferir = resonancia ponderada por FATIGA INFORMACIONAL:
// una celda que todas las clases activan por igual está "fatigada" (no distingue nada) y pesa 0;
// una celda que solo activa una clase pesa 1. Es el efecto IDF que la Fase 3 buscaba, aplicado
// como estadística de la celda en vez de como thinning destructivo.

/// Precisión de los contadores de surco durante el entrenamiento.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quant {
    /// contador exacto (32 bits)
    Exact,
    /// contador saturante de `bits` bits (0..2^bits−1)
    Saturating(u8),
    /// contador de Morris de `bits` bits: guarda e, incrementa con prob. 2^-e, estima 2^e − 1
    Morris(u8),
    /// "mini-float" de `bits` bits: estados 0..=lin exactos; por encima, Morris en base 2^shift
    /// (valor = lin + (b^t − 1)/(b − 1), t = estado − lin; incremento con prob. b^-t ⇒ insesgado)
    Hybrid { bits: u8, lin: u32, shift: u32 },
}

#[derive(Clone)]
pub struct Groove {
    pub sp: Space,
    pub c: usize,
    cnt: Vec<u32>,
    ncls: Vec<u32>,
    pub quant: Quant,
    rng: Rng,
}

impl Groove {
    pub fn new(sp: Space, c: usize) -> Self {
        // los contadores se reservan al primer `store` (las posiciones sin etiqueta no ocupan memoria)
        Groove { sp, c, cnt: vec![], ncls: vec![0; c], quant: Quant::Exact, rng: Rng::new(0x4B17) }
    }
    pub fn store(&mut self, feats: &[Block], y: usize) {
        if self.cnt.is_empty() {
            self.cnt = vec![0; self.sp.w * self.sp.l * self.c];
        }
        self.ncls[y] += 1;
        for f in feats {
            for (s, &i) in f.0.iter().enumerate() {
                let k = (s * self.sp.l + i as usize) * self.c + y;
                match self.quant {
                    Quant::Exact => self.cnt[k] += 1,
                    Quant::Saturating(b) => self.cnt[k] = (self.cnt[k] + 1).min((1u32 << b) - 1),
                    Quant::Morris(b) => {
                        let e = self.cnt[k];
                        if e < (1u32 << b) - 1 && self.rng.next_u64() >> (64 - 32) < (1u64 << 32) >> e {
                            self.cnt[k] = e + 1;
                        }
                    }
                    Quant::Hybrid { bits, lin, shift } => {
                        let st = self.cnt[k];
                        if st < (1u32 << bits) - 1 {
                            if st < lin {
                                self.cnt[k] = st + 1;
                            } else if self.rng.next_u64() >> 32 < (1u64 << 32) >> (shift * (st - lin)) {
                                self.cnt[k] = st + 1;
                            }
                        }
                    }
                }
            }
        }
    }
    /// Valor de conteo estimado de la celda k (decodifica el estado almacenado).
    #[inline]
    fn val(&self, k: usize) -> u32 {
        match self.quant {
            Quant::Morris(_) => (1u32 << self.cnt[k]) - 1,
            Quant::Hybrid { lin, shift, .. } => {
                let st = self.cnt[k];
                if st <= lin {
                    st
                } else {
                    lin + ((1u32 << (shift * (st - lin))) - 1) / ((1u32 << shift) - 1)
                }
            }
            _ => self.cnt[k],
        }
    }
    /// Resonancia de cada clase. `alpha` = pseudo-cuentas del suavizado bayesiano por clase
    /// (una celda vista una sola vez no debe parecer "100 % específica").
    pub fn scores(&self, feats: &[Block], alpha: f64) -> Vec<f64> {
        self.scores_g(feats, alpha, 1.0)
    }
    /// Igual que `scores` pero con el peso de pureza elevado a `gamma` (fatiga "afilada").
    pub fn scores_g(&self, feats: &[Block], alpha: f64, gamma: f64) -> Vec<f64> {
        let c = self.c;
        if self.cnt.is_empty() {
            return vec![0.0; c];
        }
        let lnc = (c as f64).ln();
        let mut sc = vec![0.0; c];
        let mut q = vec![0.0; c];
        for f in feats {
            for (s, &i) in f.0.iter().enumerate() {
                let base = (s * self.sp.l + i as usize) * c;
                let raw: u32 = (0..c).map(|k| self.cnt[base + k]).sum();
                if raw == 0 {
                    continue;
                }
                // tasa de activación por clase (corrige el sesgo de frecuencia de clase), suavizada
                let mut tot = 0.0;
                for k in 0..c {
                    q[k] = (self.val(base + k) as f64 + alpha) / (self.ncls[k] as f64 + alpha * self.sp.l as f64);
                    tot += q[k];
                }
                let mut h = 0.0;
                for qk in q.iter_mut() {
                    *qk /= tot;
                    if *qk > 0.0 {
                        h -= *qk * qk.ln();
                    }
                }
                let w = (1.0 - h / lnc).max(0.0).powf(gamma); // 0 = fatigada (uniforme), 1 = exclusiva de una clase
                for k in 0..c {
                    sc[k] += w * (q[k] - 1.0 / c as f64);
                }
            }
        }
        sc
    }
    pub fn nnz(&self) -> usize {
        self.cnt.iter().filter(|&&v| v != 0).count()
    }
    /// Cuenta estimada de un rasgo COMPLETO por clase: mínimo sobre sus W celdas (count-min sketch).
    pub fn count_min(&self, f: &Block) -> Vec<u32> {
        let c = self.c;
        if self.cnt.is_empty() {
            return vec![0; c];
        }
        let mut m = vec![u32::MAX; c];
        for (s, &i) in f.0.iter().enumerate() {
            let base = (s * self.sp.l + i as usize) * c;
            for k in 0..c {
                m[k] = m[k].min(self.val(base + k));
            }
        }
        m
    }
    /// "El surco más profundo y puro decide" (backoff, como en n-gramas): para cada rasgo se estima
    /// su distribución de clases por count-min, corregida por frecuencia de clase; decide el rasgo cuya
    /// clase dominante tiene la mayor cota inferior de Wilson (nivel z). Devuelve su distribución.
    pub fn backoff(&self, feats: &[Block], z: f64) -> Vec<f64> {
        let c = self.c;
        let mut best_lb = -1.0;
        let mut best = vec![0.0; c];
        for f in feats {
            let m = self.count_min(f);
            let n: u32 = m.iter().sum();
            if n == 0 {
                continue;
            }
            let r: Vec<f64> = (0..c).map(|k| m[k] as f64 / self.ncls[k].max(1) as f64).collect();
            let rt: f64 = r.iter().sum();
            let p = r.iter().cloned().fold(0.0, f64::max) / rt;
            let nn = n as f64;
            let lb = (p + z * z / (2.0 * nn) - z * ((p * (1.0 - p) + z * z / (4.0 * nn)) / nn).sqrt()) / (1.0 + z * z / nn);
            if lb > best_lb {
                best_lb = lb;
                best = r.iter().map(|v| v / rt).collect();
            }
        }
        best
    }
}

/// Cómo se lee la memoria de surcos en inferencia (se elige por validación).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Read {
    Fatigue { alpha: f64, gamma: f64 },
    Backoff { z: f64 },
}

impl Read {
    pub fn name(&self) -> String {
        match self {
            Read::Fatigue { alpha, gamma } => format!("fatiga a={alpha} γ={gamma}"),
            Read::Backoff { z } => format!("backoff z={z}"),
        }
    }
    pub fn all() -> Vec<Read> {
        vec![
            Read::Fatigue { alpha: 1.0, gamma: 1.0 },
            Read::Fatigue { alpha: 1.0, gamma: 2.0 },
            Read::Fatigue { alpha: 1.0, gamma: 4.0 },
            Read::Fatigue { alpha: 0.1, gamma: 2.0 },
            Read::Backoff { z: 1.0 },
            Read::Backoff { z: 2.0 },
        ]
    }
}

pub struct GrooveModel {
    pub cb: Codebook,
    pub enc: Enc,
    pub mems: Vec<Groove>,
    pub alpha: f64,
}

impl GrooveModel {
    /// Entrenamiento = una sola pasada de almacenamiento. Nada se corrige.
    pub fn fit(sp: Space, enc: Enc, n_out_pos: usize, classes: usize, alpha: f64, train: &[crate::transformer::Ex], seed: u64) -> Self {
        Self::fit_q(sp, enc, n_out_pos, classes, alpha, train, seed, Quant::Exact)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn fit_q(sp: Space, enc: Enc, n_out_pos: usize, classes: usize, alpha: f64, train: &[crate::transformer::Ex], seed: u64, q: Quant) -> Self {
        let cb = Codebook::new(sp, seed);
        let mut mems: Vec<Groove> = (0..n_out_pos)
            .map(|_| {
                let mut g = Groove::new(sp, classes);
                g.quant = q;
                g
            })
            .collect();
        for e in train {
            let f = cb.features(&e.x, &enc);
            for (j, &y) in e.y.iter().enumerate() {
                if y != crate::ag::IGNORE {
                    mems[j].store(&f, y);
                }
            }
        }
        GrooveModel { cb, enc, mems, alpha }
    }
    pub fn predict(&self, x: &[usize]) -> Vec<usize> {
        self.predict_read(x, Read::Fatigue { alpha: self.alpha, gamma: 1.0 })
    }
    pub fn predict_read(&self, x: &[usize], r: Read) -> Vec<usize> {
        let f = self.cb.features(x, &self.enc);
        self.mems
            .iter()
            .map(|m| {
                if m.ncls.iter().all(|&n| n == 0) {
                    return 0;
                }
                match r {
                    Read::Fatigue { alpha, gamma } => argmax(&m.scores_g(&f, alpha, gamma)),
                    Read::Backoff { z } => argmax(&m.backoff(&f, z)),
                }
            })
            .collect()
    }
    pub fn nnz(&self) -> usize {
        self.mems.iter().map(|m| m.nnz()).sum()
    }
}

#[cfg(test)]
mod groove_tests {
    use super::*;
    use crate::transformer::Ex;

    #[test]
    fn groove_is_single_pass_and_learns_copy() {
        let mut r = Rng::new(4);
        let mk = |r: &mut Rng| {
            let x: Vec<usize> = (0..6).map(|_| r.below(8)).collect();
            Ex { y: x.clone(), x }
        };
        let tr: Vec<Ex> = (0..100).map(|_| mk(&mut r)).collect();
        let te: Vec<Ex> = (0..200).map(|_| mk(&mut r)).collect();
        let m = GrooveModel::fit(Space::new(64, 64), Enc { pos: true, ..Enc::new() }, 6, 8, 1.0, &tr, 1);
        let ok: usize = te.iter().map(|e| m.predict(&e.x).iter().zip(&e.y).filter(|(a, b)| a == b).count()).sum();
        assert!(ok as f64 / 1200.0 > 0.97, "{}", ok as f64 / 1200.0);
    }

    #[test]
    fn quantized_counters_stay_in_range() {
        let sp = Space::new(2, 4);
        for q in [Quant::Saturating(4), Quant::Morris(4), Quant::Hybrid { bits: 4, lin: 7, shift: 2 }] {
            let mut g = Groove::new(sp, 2);
            g.quant = q;
            let f = Block(vec![1, 2]);
            for _ in 0..100_000 {
                g.store(&[f.clone()], 0);
            }
            assert!(g.cnt.iter().all(|&v| v <= 15), "{q:?}");
            let est = g.count_min(&f)[0];
            match q {
                Quant::Saturating(_) => assert_eq!(est, 15),
                Quant::Morris(_) => assert!(est > 20_000 && est < 300_000, "morris estima {est}"),
                _ => assert_eq!(est, 7 + (65_536 - 1) / 3, "híbrido saturado"),
            }
        }
    }

    #[test]
    fn hybrid_counter_is_exact_below_lin_and_unbiased_above() {
        let sp = Space::new(1, 2);
        let q = Quant::Hybrid { bits: 4, lin: 7, shift: 2 };
        for n in 0..=7u32 {
            let mut g = Groove::new(sp, 1);
            g.quant = q;
            for _ in 0..n {
                g.store(&[Block(vec![0])], 0);
            }
            assert_eq!(g.count_min(&Block(vec![0]))[0], n);
        }
        // media del estimador tras 500 eventos ≈ 500
        let mut tot = 0.0;
        let reps = 4000;
        for r in 0..reps {
            let mut g = Groove::new(sp, 1);
            g.quant = q;
            g.rng = Rng::new(r);
            for _ in 0..500 {
                g.store(&[Block(vec![0])], 0);
            }
            tot += g.count_min(&Block(vec![0]))[0] as f64;
        }
        let m = tot / reps as f64;
        assert!((m - 500.0).abs() < 25.0, "media {m}");
    }

    #[test]
    fn fatigued_cell_has_zero_weight() {
        // una celda activada igual por ambas clases no debe aportar nada
        let sp = Space::new(4, 8);
        let mut g = Groove::new(sp, 2);
        let common = Block(vec![0, 0, 0, 0]);
        g.store(&[common.clone()], 0);
        g.store(&[common.clone()], 1);
        let s = g.scores(&[common], 1.0);
        assert!(s[0].abs() < 1e-12 && s[1].abs() < 1e-12, "{s:?}");
    }
}
