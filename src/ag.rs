//! Autograd mínimo de modo reverso sobre matrices 2D (f64), suficiente para un Transformer.
//! Cada operación está verificada contra diferencias finitas en los tests (gradient check).

pub type F = f64;

#[derive(Clone, Debug)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub v: Vec<F>,
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Mat { r, c, v: vec![0.0; r * c] }
    }
    pub fn from(r: usize, c: usize, v: Vec<F>) -> Self {
        assert_eq!(v.len(), r * c);
        Mat { r, c, v }
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> F {
        self.v[i * self.c + j]
    }
}

/// C = A(r×k) · B(k×c)
fn matmul(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.r, "matmul dims");
    let mut out = Mat::zeros(a.r, b.c);
    for i in 0..a.r {
        let orow = &mut out.v[i * b.c..(i + 1) * b.c];
        for k in 0..a.c {
            let aik = a.v[i * a.c + k];
            if aik == 0.0 {
                continue;
            }
            let brow = &b.v[k * b.c..(k + 1) * b.c];
            for j in 0..b.c {
                orow[j] += aik * brow[j];
            }
        }
    }
    out
}

/// C = A(r×k) · B(c×k)ᵀ
fn matmul_bt(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.c, "matmul_bt dims");
    let mut out = Mat::zeros(a.r, b.r);
    for i in 0..a.r {
        let arow = &a.v[i * a.c..(i + 1) * a.c];
        for j in 0..b.r {
            let brow = &b.v[j * b.c..(j + 1) * b.c];
            let mut s = 0.0;
            for k in 0..a.c {
                s += arow[k] * brow[k];
            }
            out.v[i * b.r + j] = s;
        }
    }
    out
}

/// C = A(k×r)ᵀ · B(k×c)
fn matmul_at(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.r, b.r, "matmul_at dims");
    let mut out = Mat::zeros(a.c, b.c);
    for k in 0..a.r {
        let brow = &b.v[k * b.c..(k + 1) * b.c];
        for i in 0..a.c {
            let aki = a.v[k * a.c + i];
            if aki == 0.0 {
                continue;
            }
            let orow = &mut out.v[i * b.c..(i + 1) * b.c];
            for j in 0..b.c {
                orow[j] += aki * brow[j];
            }
        }
    }
    out
}

pub const IGNORE: usize = usize::MAX;

enum Op {
    Leaf,
    Param(usize),
    MatMul(usize, usize),
    MatMulBT(usize, usize),
    Add(usize, usize),
    AddRow(usize, usize),
    Scale(usize, F),
    Relu(usize),
    /// x, gamma, beta, (xhat, rstd por fila)
    LayerNorm(usize, usize, usize, Vec<F>, Vec<F>),
    /// fila a fila; causal = enmascara j > i
    Softmax(usize),
    Gather(usize, Vec<usize>),
    SliceCols(usize, usize),
    ConcatCols(Vec<usize>),
    MeanRows(usize),
    /// logits, targets por fila (IGNORE = sin pérdida), probabilidades, n válidos
    CrossEntropy(usize, Vec<usize>, Vec<F>, F),
}

struct Node {
    val: Mat,
    grad: Vec<F>,
    op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V(pub usize);

pub struct Graph {
    nodes: Vec<Node>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Graph { nodes: Vec::with_capacity(256) }
    }
    fn push(&mut self, val: Mat, op: Op) -> V {
        let n = val.v.len();
        self.nodes.push(Node { val, grad: vec![0.0; n], op });
        V(self.nodes.len() - 1)
    }
    pub fn val(&self, x: V) -> &Mat {
        &self.nodes[x.0].val
    }
    pub fn grad(&self, x: V) -> &[F] {
        &self.nodes[x.0].grad
    }

    pub fn leaf(&mut self, m: Mat) -> V {
        self.push(m, Op::Leaf)
    }
    pub fn param(&mut self, p: &Params, idx: usize) -> V {
        self.push(p.w[idx].clone(), Op::Param(idx))
    }

    pub fn matmul(&mut self, a: V, b: V) -> V {
        let m = matmul(self.val(a), self.val(b));
        self.push(m, Op::MatMul(a.0, b.0))
    }
    pub fn matmul_bt(&mut self, a: V, b: V) -> V {
        let m = matmul_bt(self.val(a), self.val(b));
        self.push(m, Op::MatMulBT(a.0, b.0))
    }
    pub fn add(&mut self, a: V, b: V) -> V {
        let (x, y) = (self.val(a), self.val(b));
        assert!(x.r == y.r && x.c == y.c, "add dims");
        let v = x.v.iter().zip(&y.v).map(|(p, q)| p + q).collect();
        let m = Mat::from(x.r, x.c, v);
        self.push(m, Op::Add(a.0, b.0))
    }
    pub fn add_row(&mut self, a: V, b: V) -> V {
        let (x, y) = (self.val(a), self.val(b));
        assert!(y.r == 1 && y.c == x.c, "add_row dims");
        let mut m = x.clone();
        for i in 0..m.r {
            for j in 0..m.c {
                m.v[i * m.c + j] += y.v[j];
            }
        }
        self.push(m, Op::AddRow(a.0, b.0))
    }
    pub fn scale(&mut self, a: V, s: F) -> V {
        let x = self.val(a);
        let m = Mat::from(x.r, x.c, x.v.iter().map(|p| p * s).collect());
        self.push(m, Op::Scale(a.0, s))
    }
    pub fn relu(&mut self, a: V) -> V {
        let x = self.val(a);
        let m = Mat::from(x.r, x.c, x.v.iter().map(|p| p.max(0.0)).collect());
        self.push(m, Op::Relu(a.0))
    }
    pub fn layernorm(&mut self, a: V, g: V, b: V) -> V {
        let eps = 1e-5;
        let (x, gm, bm) = (self.val(a), self.val(g), self.val(b));
        assert!(gm.r == 1 && gm.c == x.c && bm.r == 1 && bm.c == x.c, "layernorm dims");
        let (r, c) = (x.r, x.c);
        let mut xhat = vec![0.0; r * c];
        let mut rstd = vec![0.0; r];
        let mut out = Mat::zeros(r, c);
        for i in 0..r {
            let row = &x.v[i * c..(i + 1) * c];
            let mu = row.iter().sum::<F>() / c as F;
            let var = row.iter().map(|p| (p - mu) * (p - mu)).sum::<F>() / c as F;
            let rs = 1.0 / (var + eps).sqrt();
            rstd[i] = rs;
            for j in 0..c {
                let h = (row[j] - mu) * rs;
                xhat[i * c + j] = h;
                out.v[i * c + j] = h * gm.v[j] + bm.v[j];
            }
        }
        self.push(out, Op::LayerNorm(a.0, g.0, b.0, xhat, rstd))
    }
    /// Softmax por filas. Si `causal`, las posiciones j > i reciben probabilidad 0.
    pub fn softmax(&mut self, a: V, causal: bool) -> V {
        let x = self.val(a);
        let (r, c) = (x.r, x.c);
        let mut out = Mat::zeros(r, c);
        for i in 0..r {
            let lim = if causal { (i + 1).min(c) } else { c };
            let row = &x.v[i * c..i * c + lim];
            let m = row.iter().cloned().fold(F::NEG_INFINITY, F::max);
            let mut s = 0.0;
            for j in 0..lim {
                let e = (row[j] - m).exp();
                out.v[i * c + j] = e;
                s += e;
            }
            for j in 0..lim {
                out.v[i * c + j] /= s;
            }
        }
        self.push(out, Op::Softmax(a.0))
    }
    pub fn gather(&mut self, table: V, ids: &[usize]) -> V {
        let t = self.val(table);
        let mut out = Mat::zeros(ids.len(), t.c);
        for (i, &id) in ids.iter().enumerate() {
            assert!(id < t.r, "gather id {} fuera de rango {}", id, t.r);
            out.v[i * t.c..(i + 1) * t.c].copy_from_slice(&t.v[id * t.c..(id + 1) * t.c]);
        }
        self.push(out, Op::Gather(table.0, ids.to_vec()))
    }
    pub fn slice_cols(&mut self, a: V, start: usize, len: usize) -> V {
        let x = self.val(a);
        assert!(start + len <= x.c);
        let mut out = Mat::zeros(x.r, len);
        for i in 0..x.r {
            out.v[i * len..(i + 1) * len].copy_from_slice(&x.v[i * x.c + start..i * x.c + start + len]);
        }
        self.push(out, Op::SliceCols(a.0, start))
    }
    pub fn concat_cols(&mut self, parts: &[V]) -> V {
        let r = self.val(parts[0]).r;
        let c: usize = parts.iter().map(|p| self.val(*p).c).sum();
        let mut out = Mat::zeros(r, c);
        let mut off = 0;
        for p in parts {
            let x = self.val(*p);
            assert_eq!(x.r, r);
            for i in 0..r {
                out.v[i * c + off..i * c + off + x.c].copy_from_slice(&x.v[i * x.c..(i + 1) * x.c]);
            }
            off += x.c;
        }
        self.push(out, Op::ConcatCols(parts.iter().map(|p| p.0).collect()))
    }
    pub fn mean_rows(&mut self, a: V) -> V {
        let x = self.val(a);
        let mut out = Mat::zeros(1, x.c);
        for i in 0..x.r {
            for j in 0..x.c {
                out.v[j] += x.v[i * x.c + j];
            }
        }
        for j in 0..x.c {
            out.v[j] /= x.r as F;
        }
        self.push(out, Op::MeanRows(a.0))
    }
    /// Entropía cruzada media sobre filas con target != IGNORE. Devuelve un escalar 1×1.
    pub fn cross_entropy(&mut self, logits: V, targets: &[usize]) -> V {
        let x = self.val(logits);
        assert_eq!(x.r, targets.len(), "cross_entropy: filas != targets");
        let (r, c) = (x.r, x.c);
        let mut probs = vec![0.0; r * c];
        let mut loss = 0.0;
        let mut n = 0.0;
        for i in 0..r {
            let row = &x.v[i * c..(i + 1) * c];
            let m = row.iter().cloned().fold(F::NEG_INFINITY, F::max);
            let mut s = 0.0;
            for j in 0..c {
                let e = (row[j] - m).exp();
                probs[i * c + j] = e;
                s += e;
            }
            for j in 0..c {
                probs[i * c + j] /= s;
            }
            if targets[i] != IGNORE {
                assert!(targets[i] < c, "target fuera de rango");
                loss -= (probs[i * c + targets[i]]).max(1e-300).ln();
                n += 1.0;
            }
        }
        let n = if n == 0.0 { 1.0 } else { n };
        self.push(Mat::from(1, 1, vec![loss / n]), Op::CrossEntropy(logits.0, targets.to_vec(), probs, n))
    }

    fn acc(&mut self, idx: usize, g: &[F]) {
        let t = &mut self.nodes[idx].grad;
        for (a, b) in t.iter_mut().zip(g) {
            *a += b;
        }
    }

    /// Retropropaga desde `out` (escalar) y acumula gradientes de parámetros en `p.g`.
    pub fn backward(&mut self, out: V, p: &mut Params) {
        assert_eq!(self.val(out).v.len(), 1, "backward requiere escalar");
        self.nodes[out.0].grad[0] = 1.0;
        for i in (0..=out.0).rev() {
            let g = std::mem::take(&mut self.nodes[i].grad);
            if g.iter().all(|x| *x == 0.0) {
                self.nodes[i].grad = g;
                continue;
            }
            let op = std::mem::replace(&mut self.nodes[i].op, Op::Leaf);
            match &op {
                Op::Leaf => {}
                Op::Param(k) => {
                    for (a, b) in p.g[*k].v.iter_mut().zip(&g) {
                        *a += b;
                    }
                }
                Op::MatMul(a, b) => {
                    let gm = Mat::from(self.nodes[i].val.r, self.nodes[i].val.c, g.clone());
                    let da = matmul_bt(&gm, &self.nodes[*b].val);
                    let db = matmul_at(&self.nodes[*a].val, &gm);
                    self.acc(*a, &da.v);
                    self.acc(*b, &db.v);
                }
                Op::MatMulBT(a, b) => {
                    // C = A Bᵀ ; dA = dC B ; dB = dCᵀ A
                    let gm = Mat::from(self.nodes[i].val.r, self.nodes[i].val.c, g.clone());
                    let da = matmul(&gm, &self.nodes[*b].val);
                    let db = matmul_at(&gm, &self.nodes[*a].val);
                    self.acc(*a, &da.v);
                    self.acc(*b, &db.v);
                }
                Op::Add(a, b) => {
                    self.acc(*a, &g);
                    self.acc(*b, &g);
                }
                Op::AddRow(a, b) => {
                    self.acc(*a, &g);
                    let c = self.nodes[i].val.c;
                    let mut gb = vec![0.0; c];
                    for (k, x) in g.iter().enumerate() {
                        gb[k % c] += x;
                    }
                    self.acc(*b, &gb);
                }
                Op::Scale(a, s) => {
                    let ga: Vec<F> = g.iter().map(|x| x * s).collect();
                    self.acc(*a, &ga);
                }
                Op::Relu(a) => {
                    let ga: Vec<F> = g
                        .iter()
                        .zip(&self.nodes[*a].val.v)
                        .map(|(gg, x)| if *x > 0.0 { *gg } else { 0.0 })
                        .collect();
                    self.acc(*a, &ga);
                }
                Op::LayerNorm(a, gi, bi, xhat, rstd) => {
                    let (r, c) = (self.nodes[i].val.r, self.nodes[i].val.c);
                    let gamma = self.nodes[*gi].val.v.clone();
                    let mut dg = vec![0.0; c];
                    let mut db = vec![0.0; c];
                    let mut dx = vec![0.0; r * c];
                    for row in 0..r {
                        let mut m1 = 0.0;
                        let mut m2 = 0.0;
                        for j in 0..c {
                            let k = row * c + j;
                            dg[j] += g[k] * xhat[k];
                            db[j] += g[k];
                            let dh = g[k] * gamma[j];
                            m1 += dh;
                            m2 += dh * xhat[k];
                        }
                        m1 /= c as F;
                        m2 /= c as F;
                        for j in 0..c {
                            let k = row * c + j;
                            let dh = g[k] * gamma[j];
                            dx[k] = rstd[row] * (dh - m1 - xhat[k] * m2);
                        }
                    }
                    self.acc(*a, &dx);
                    self.acc(*gi, &dg);
                    self.acc(*bi, &db);
                }
                Op::Softmax(a) => {
                    let (r, c) = (self.nodes[i].val.r, self.nodes[i].val.c);
                    let y = &self.nodes[i].val.v;
                    let mut dx = vec![0.0; r * c];
                    for row in 0..r {
                        let mut s = 0.0;
                        for j in 0..c {
                            s += y[row * c + j] * g[row * c + j];
                        }
                        for j in 0..c {
                            let k = row * c + j;
                            dx[k] = y[k] * (g[k] - s);
                        }
                    }
                    self.acc(*a, &dx);
                }
                Op::Gather(t, ids) => {
                    let c = self.nodes[i].val.c;
                    let tg = &mut self.nodes[*t].grad;
                    for (row, &id) in ids.iter().enumerate() {
                        for j in 0..c {
                            tg[id * c + j] += g[row * c + j];
                        }
                    }
                }
                Op::SliceCols(a, start) => {
                    let (r, len) = (self.nodes[i].val.r, self.nodes[i].val.c);
                    let pc = self.nodes[*a].val.c;
                    let ag = &mut self.nodes[*a].grad;
                    for row in 0..r {
                        for j in 0..len {
                            ag[row * pc + start + j] += g[row * len + j];
                        }
                    }
                }
                Op::ConcatCols(parts) => {
                    let (r, c) = (self.nodes[i].val.r, self.nodes[i].val.c);
                    let mut off = 0;
                    for &pidx in parts {
                        let pc = self.nodes[pidx].val.c;
                        let pg = &mut self.nodes[pidx].grad;
                        for row in 0..r {
                            for j in 0..pc {
                                pg[row * pc + j] += g[row * c + off + j];
                            }
                        }
                        off += pc;
                    }
                }
                Op::MeanRows(a) => {
                    let (r, c) = (self.nodes[*a].val.r, self.nodes[*a].val.c);
                    let ag = &mut self.nodes[*a].grad;
                    for row in 0..r {
                        for j in 0..c {
                            ag[row * c + j] += g[j] / r as F;
                        }
                    }
                }
                Op::CrossEntropy(a, t, probs, n) => {
                    let c = self.nodes[*a].val.c;
                    let up = g[0];
                    let mut dx = vec![0.0; probs.len()];
                    for (row, &tt) in t.iter().enumerate() {
                        if tt == IGNORE {
                            continue;
                        }
                        for j in 0..c {
                            let k = row * c + j;
                            dx[k] = up * (probs[k] - if j == tt { 1.0 } else { 0.0 }) / n;
                        }
                    }
                    self.acc(*a, &dx);
                }
            }
            self.nodes[i].op = op;
            self.nodes[i].grad = g;
        }
    }
}

/// Parámetros + gradientes + estado de Adam.
pub struct Params {
    pub w: Vec<Mat>,
    pub g: Vec<Mat>,
    m: Vec<Vec<F>>,
    s: Vec<Vec<F>>,
    pub decay: Vec<bool>,
    t: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self::new()
    }
}

impl Params {
    pub fn new() -> Self {
        Params { w: vec![], g: vec![], m: vec![], s: vec![], decay: vec![], t: 0 }
    }
    pub fn add(&mut self, m: Mat, decay: bool) -> usize {
        self.g.push(Mat::zeros(m.r, m.c));
        self.m.push(vec![0.0; m.v.len()]);
        self.s.push(vec![0.0; m.v.len()]);
        self.w.push(m);
        self.decay.push(decay);
        self.w.len() - 1
    }
    /// Contenedor de gradientes con las mismas formas (para acumular en paralelo).
    pub fn zeros_like(&self) -> Params {
        let mut p = Params::new();
        for (w, d) in self.w.iter().zip(&self.decay) {
            p.add(Mat::zeros(w.r, w.c), *d);
        }
        p
    }
    pub fn count(&self) -> usize {
        self.w.iter().map(|m| m.v.len()).sum()
    }
    pub fn zero_grad(&mut self) {
        for g in &mut self.g {
            g.v.iter_mut().for_each(|x| *x = 0.0);
        }
    }
    pub fn grad_norm(&self) -> F {
        self.g.iter().flat_map(|g| g.v.iter()).map(|x| x * x).sum::<F>().sqrt()
    }
    /// AdamW con escala previa de gradiente (para promediar el batch y recortar la norma).
    pub fn adam_step(&mut self, lr: F, grad_scale: F, clip: F, wd: F) {
        let mut gs = grad_scale;
        let norm = self.grad_norm() * grad_scale;
        if clip > 0.0 && norm > clip {
            gs *= clip / norm;
        }
        self.t += 1;
        let (b1, b2, eps): (F, F, F) = (0.9, 0.98, 1e-8);
        let bc1 = 1.0 - b1.powi(self.t.min(100_000) as i32);
        let bc2 = 1.0 - b2.powi(self.t.min(100_000) as i32);
        for k in 0..self.w.len() {
            let dec = self.decay[k];
            let (w, g, m, s) = (&mut self.w[k].v, &self.g[k].v, &mut self.m[k], &mut self.s[k]);
            for j in 0..w.len() {
                let gj = g[j] * gs;
                m[j] = b1 * m[j] + (1.0 - b1) * gj;
                s[j] = b2 * s[j] + (1.0 - b2) * gj * gj;
                let upd = (m[j] / bc1) / ((s[j] / bc2).sqrt() + eps);
                if dec {
                    w[j] -= lr * wd * w[j];
                }
                w[j] -= lr * upd;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn rand_mat(r: usize, c: usize, rng: &mut Rng) -> Mat {
        Mat::from(r, c, (0..r * c).map(|_| rng.normal()).collect())
    }

    /// Comprueba ∂L/∂θ analítico vs diferencias centrales para todos los parámetros.
    fn gradcheck(p: &mut Params, f: &dyn Fn(&mut Graph, &Params) -> V) {
        p.zero_grad();
        let mut g = Graph::new();
        let out = f(&mut g, p);
        g.backward(out, p);
        let eps = 1e-5;
        let mut worst: F = 0.0;
        for k in 0..p.w.len() {
            for j in 0..p.w[k].v.len() {
                let orig = p.w[k].v[j];
                p.w[k].v[j] = orig + eps;
                let mut g1 = Graph::new();
                let o1 = f(&mut g1, p);
                let l1 = g1.val(o1).v[0];
                p.w[k].v[j] = orig - eps;
                let mut g2 = Graph::new();
                let o2 = f(&mut g2, p);
                let l2 = g2.val(o2).v[0];
                p.w[k].v[j] = orig;
                let num = (l1 - l2) / (2.0 * eps);
                let ana = p.g[k].v[j];
                let err = (num - ana).abs() / (1e-6 + num.abs().max(ana.abs()));
                if (num - ana).abs() > 1e-7 {
                    worst = worst.max(err);
                }
            }
        }
        assert!(worst < 1e-4, "gradcheck falló: error relativo máximo {worst}");
    }

    #[test]
    fn gradcheck_all_ops() {
        let mut rng = Rng::new(7);
        let mut p = Params::new();
        let emb = p.add(rand_mat(5, 6, &mut rng), true);
        let w1 = p.add(rand_mat(6, 6, &mut rng), true);
        let w2 = p.add(rand_mat(6, 6, &mut rng), true);
        let b = p.add(rand_mat(1, 6, &mut rng), false);
        let gam = p.add(rand_mat(1, 6, &mut rng), false);
        let bet = p.add(rand_mat(1, 6, &mut rng), false);
        let wo = p.add(rand_mat(6, 4, &mut rng), true);
        let ids = vec![1usize, 3, 0, 3];
        let tg = vec![2usize, IGNORE, 0, 3];
        for causal in [false, true] {
            let ids = ids.clone();
            let tg = tg.clone();
            gradcheck(&mut p, &move |g: &mut Graph, p: &Params| {
                let e = g.param(p, emb);
                let x = g.gather(e, &ids);
                let gm = g.param(p, gam);
                let bt = g.param(p, bet);
                let h = g.layernorm(x, gm, bt);
                let a = g.param(p, w1);
                let q = g.matmul(h, a);
                let bb = g.param(p, w2);
                let k = g.matmul(h, bb);
                let q1 = g.slice_cols(q, 0, 3);
                let q2 = g.slice_cols(q, 3, 3);
                let k1 = g.slice_cols(k, 0, 3);
                let k2 = g.slice_cols(k, 3, 3);
                let s1 = g.matmul_bt(q1, k1);
                let s1 = g.scale(s1, 0.5);
                let a1 = g.softmax(s1, causal);
                let o1 = g.matmul(a1, k1);
                let s2 = g.matmul_bt(q2, k2);
                let a2 = g.softmax(s2, causal);
                let o2 = g.matmul(a2, q2);
                let o = g.concat_cols(&[o1, o2]);
                let bv = g.param(p, b);
                let o = g.add_row(o, bv);
                let o = g.relu(o);
                let o = g.add(o, h);
                let wov = g.param(p, wo);
                let lg = g.matmul(o, wov);
                let l1 = g.cross_entropy(lg, &tg);
                let pooled = g.mean_rows(o);
                let lg2 = g.matmul(pooled, wov);
                let l2 = g.cross_entropy(lg2, &[1]);
                g.add(l1, l2)
            });
        }
    }

    #[test]
    fn matmul_variants_agree() {
        let mut rng = Rng::new(1);
        let a = rand_mat(3, 4, &mut rng);
        let b = rand_mat(5, 4, &mut rng);
        let bt = Mat::from(4, 5, (0..20).map(|k| b.at(k % 5, k / 5)).collect());
        let c1 = matmul_bt(&a, &b);
        let c2 = matmul(&a, &bt);
        for (x, y) in c1.v.iter().zip(&c2.v) {
            assert!((x - y).abs() < 1e-12);
        }
        let at = Mat::from(4, 3, (0..12).map(|k| a.at(k % 3, k / 3)).collect());
        let c3 = matmul_at(&at, &bt);
        for (x, y) in c3.v.iter().zip(&c2.v) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
