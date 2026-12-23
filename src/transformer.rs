//! Transformer pre-LN (encoder bidireccional o decoder causal) entrenado de verdad con AdamW.
use crate::ag::{Graph, Mat, Params, IGNORE, V};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct TfCfg {
    pub vocab: usize,
    pub n_out: usize,
    pub max_len: usize,
    pub d: usize,
    pub heads: usize,
    pub layers: usize,
    pub ff: usize,
    pub causal: bool,
    /// true: un único logit por secuencia (media de posiciones). false: un logit por posición.
    pub pool: bool,
}

struct Layer {
    ln1g: usize,
    ln1b: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ln2g: usize,
    ln2b: usize,
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
}

pub struct Transformer {
    pub cfg: TfCfg,
    pub p: Params,
    tok: usize,
    pos: usize,
    layers: Vec<Layer>,
    lnfg: usize,
    lnfb: usize,
    head: usize,
    headb: usize,
}

fn init(r: usize, c: usize, std: f64, rng: &mut Rng) -> Mat {
    Mat::from(r, c, (0..r * c).map(|_| rng.normal() * std).collect())
}
fn ones(c: usize) -> Mat {
    Mat::from(1, c, vec![1.0; c])
}

impl Transformer {
    pub fn new(cfg: TfCfg, rng: &mut Rng) -> Self {
        assert!(cfg.d % cfg.heads == 0);
        let mut p = Params::new();
        let d = cfg.d;
        let sd = 1.0 / (d as f64).sqrt();
        let res = sd / (2.0 * cfg.layers as f64).sqrt();
        let tok = p.add(init(cfg.vocab, d, 1.0, rng), false);
        let pos = p.add(init(cfg.max_len, d, 1.0, rng), false);
        let mut layers = vec![];
        for _ in 0..cfg.layers {
            layers.push(Layer {
                ln1g: p.add(ones(d), false),
                ln1b: p.add(Mat::zeros(1, d), false),
                wq: p.add(init(d, d, sd, rng), true),
                wk: p.add(init(d, d, sd, rng), true),
                wv: p.add(init(d, d, sd, rng), true),
                wo: p.add(init(d, d, res, rng), true),
                ln2g: p.add(ones(d), false),
                ln2b: p.add(Mat::zeros(1, d), false),
                w1: p.add(init(d, cfg.ff, sd, rng), true),
                b1: p.add(Mat::zeros(1, cfg.ff), false),
                w2: p.add(init(cfg.ff, d, 1.0 / (cfg.ff as f64).sqrt() / (2.0 * cfg.layers as f64).sqrt(), rng), true),
                b2: p.add(Mat::zeros(1, d), false),
            });
        }
        let lnfg = p.add(ones(d), false);
        let lnfb = p.add(Mat::zeros(1, d), false);
        let head = p.add(init(d, cfg.n_out, sd, rng), true);
        let headb = p.add(Mat::zeros(1, cfg.n_out), false);
        Transformer { cfg, p, tok, pos, layers, lnfg, lnfb, head, headb }
    }

    pub fn n_params(&self) -> usize {
        self.p.count()
    }

    /// Construye el grafo y devuelve logits (T×n_out, o 1×n_out si pool).
    pub fn forward(&self, g: &mut Graph, ids: &[usize]) -> V {
        let c = &self.cfg;
        let t = ids.len();
        assert!(t <= c.max_len, "secuencia más larga que max_len");
        let tokt = g.param(&self.p, self.tok);
        let post = g.param(&self.p, self.pos);
        let te = g.gather(tokt, ids);
        let pids: Vec<usize> = (0..t).collect();
        let pe = g.gather(post, &pids);
        let mut x = g.add(te, pe);
        let dh = c.d / c.heads;
        let sc = 1.0 / (dh as f64).sqrt();
        for l in &self.layers {
            let (lg, lb) = (g.param(&self.p, l.ln1g), g.param(&self.p, l.ln1b));
            let h = g.layernorm(x, lg, lb);
            let (wq, wk, wv, wo) =
                (g.param(&self.p, l.wq), g.param(&self.p, l.wk), g.param(&self.p, l.wv), g.param(&self.p, l.wo));
            let q = g.matmul(h, wq);
            let k = g.matmul(h, wk);
            let v = g.matmul(h, wv);
            let mut outs = vec![];
            for hd in 0..c.heads {
                let qh = g.slice_cols(q, hd * dh, dh);
                let kh = g.slice_cols(k, hd * dh, dh);
                let vh = g.slice_cols(v, hd * dh, dh);
                let s = g.matmul_bt(qh, kh);
                let s = g.scale(s, sc);
                let a = g.softmax(s, c.causal);
                outs.push(g.matmul(a, vh));
            }
            let o = if outs.len() == 1 { outs[0] } else { g.concat_cols(&outs) };
            let o = g.matmul(o, wo);
            x = g.add(x, o);
            let (lg, lb) = (g.param(&self.p, l.ln2g), g.param(&self.p, l.ln2b));
            let h = g.layernorm(x, lg, lb);
            let (w1, b1, w2, b2) =
                (g.param(&self.p, l.w1), g.param(&self.p, l.b1), g.param(&self.p, l.w2), g.param(&self.p, l.b2));
            let f = g.matmul(h, w1);
            let f = g.add_row(f, b1);
            let f = g.relu(f);
            let f = g.matmul(f, w2);
            let f = g.add_row(f, b2);
            x = g.add(x, f);
        }
        let (lg, lb) = (g.param(&self.p, self.lnfg), g.param(&self.p, self.lnfb));
        let mut h = g.layernorm(x, lg, lb);
        if c.pool {
            h = g.mean_rows(h);
        }
        let (hw, hb) = (g.param(&self.p, self.head), g.param(&self.p, self.headb));
        let lo = g.matmul(h, hw);
        g.add_row(lo, hb)
    }

    pub fn logits(&self, ids: &[usize]) -> Mat {
        let mut g = Graph::new();
        let o = self.forward(&mut g, ids);
        g.val(o).clone()
    }

    pub fn predict(&self, ids: &[usize]) -> Vec<usize> {
        let m = self.logits(ids);
        (0..m.r)
            .map(|i| {
                let row = &m.v[i * m.c..(i + 1) * m.c];
                let mut best = 0;
                for j in 1..m.c {
                    if row[j] > row[best] {
                        best = j;
                    }
                }
                best
            })
            .collect()
    }

    /// Pérdida y gradiente de un ejemplo acumulando en un contenedor externo (`g.g`); no toca self.
    pub fn loss_grad_into(&self, ids: &[usize], tg: &[usize], g: &mut Params) -> f64 {
        let mut gr = Graph::new();
        let lo = self.forward(&mut gr, ids);
        let l = gr.cross_entropy(lo, tg);
        let val = gr.val(l).v[0];
        gr.backward(l, g);
        val
    }

    /// Pérdida y gradiente de un ejemplo (acumula en p.g).
    pub fn loss_grad(&mut self, ids: &[usize], tg: &[usize]) -> f64 {
        let mut g = Graph::new();
        let lo = self.forward(&mut g, ids);
        let l = g.cross_entropy(lo, tg);
        let val = g.val(l).v[0];
        g.backward(l, &mut self.p);
        val
    }
}

/// Un ejemplo supervisado: entrada y targets (uno por posición, o uno solo si pool). IGNORE = sin pérdida.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ex {
    pub x: Vec<usize>,
    pub y: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct TrainCfg {
    pub lr: f64,
    pub batch: usize,
    pub max_steps: usize,
    pub eval_every: usize,
    /// parar si la exactitud de validación no mejora en `patience` evaluaciones
    pub patience: usize,
    pub wd: f64,
    pub warmup: usize,
}

/// Exactitud por token (sobre targets != IGNORE) y exactitud de secuencia completa.
pub fn accuracy(m: &Transformer, data: &[Ex]) -> (f64, f64) {
    let (mut ok, mut n, mut seq_ok) = (0usize, 0usize, 0usize);
    for e in data {
        let p = m.predict(&e.x);
        let mut all = true;
        for (a, b) in p.iter().zip(&e.y) {
            if *b == IGNORE {
                continue;
            }
            n += 1;
            if a == b {
                ok += 1;
            } else {
                all = false;
            }
        }
        if all {
            seq_ok += 1;
        }
    }
    (ok as f64 / n.max(1) as f64, seq_ok as f64 / data.len().max(1) as f64)
}

pub struct TrainResult {
    pub model: Transformer,
    pub best_val: f64,
    pub steps: usize,
}

/// Entrena con early stopping sobre exactitud de validación (token), y restaura el mejor checkpoint.
pub fn train(cfg: TfCfg, tc: &TrainCfg, train: &[Ex], val: &[Ex], seed: u64) -> TrainResult {
    let mut rng = Rng::new(seed);
    let mut m = Transformer::new(cfg, &mut rng);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut cursor = order.len();
    let mut best_val = -1.0;
    let mut best_w = m.p.w.clone();
    let mut bad = 0;
    let mut steps = 0;
    for step in 1..=tc.max_steps {
        m.p.zero_grad();
        let bs = tc.batch.min(train.len());
        for _ in 0..bs {
            if cursor >= order.len() {
                rng.shuffle(&mut order);
                cursor = 0;
            }
            let e = &train[order[cursor]];
            cursor += 1;
            m.loss_grad(&e.x, &e.y);
        }
        // warmup lineal + coseno
        let lr = if step <= tc.warmup {
            tc.lr * step as f64 / tc.warmup as f64
        } else {
            let pr = (step - tc.warmup) as f64 / (tc.max_steps - tc.warmup).max(1) as f64;
            tc.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * pr).cos()))
        };
        m.p.adam_step(lr, 1.0 / bs as f64, 1.0, tc.wd);
        steps = step;
        if step % tc.eval_every == 0 || step == tc.max_steps {
            let (va, _) = accuracy(&m, val);
            if va > best_val {
                best_val = va;
                best_w = m.p.w.clone();
                bad = 0;
            } else {
                bad += 1;
            }
            if va >= 1.0 || bad >= tc.patience {
                break;
            }
        }
    }
    m.p.w = best_w;
    TrainResult { model: m, best_val, steps }
}

/// Entrenamiento de un modelo de lenguaje causal con paralelismo de datos (hilos de std).
/// Cada paso: `batch` ventanas aleatorias de `t` símbolos del texto; gradientes promediados.
pub struct LmTrain {
    pub lr: f64,
    pub batch: usize,
    pub steps: usize,
    pub warmup: usize,
    pub wd: f64,
    pub threads: usize,
    /// límite de tiempo de entrenamiento en segundos (0 = sin límite)
    pub time_budget: f64,
}

/// `log(paso, loss_media, segundos, &modelo)` se llama tras cada paso (puede evaluar o copiar pesos).
pub fn train_lm(m: &mut Transformer, text: &[usize], tc: &LmTrain, seed: u64, mut log: impl FnMut(usize, f64, f64, &Transformer)) -> (usize, f64) {
    let t = m.cfg.max_len;
    let mut rng = Rng::new(seed);
    let start = std::time::Instant::now();
    let mut done = 0;
    for step in 1..=tc.steps {
        let starts: Vec<usize> = (0..tc.batch).map(|_| rng.below(text.len() - t - 1)).collect();
        let chunks: Vec<Vec<usize>> = starts.chunks(tc.batch.div_ceil(tc.threads)).map(|c| c.to_vec()).collect();
        let model: &Transformer = m;
        let results: Vec<(Params, f64)> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunks
                .iter()
                .map(|ch| {
                    sc.spawn(move || {
                        let mut g = model.p.zeros_like();
                        let mut loss = 0.0;
                        for &s0 in ch {
                            loss += model.loss_grad_into(&text[s0..s0 + t], &text[s0 + 1..s0 + t + 1], &mut g);
                        }
                        (g, loss)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        m.p.zero_grad();
        let mut loss = 0.0;
        for (g, l) in &results {
            loss += l;
            for (dst, src) in m.p.g.iter_mut().zip(&g.g) {
                for (a, b) in dst.v.iter_mut().zip(&src.v) {
                    *a += b;
                }
            }
        }
        let lr = if step <= tc.warmup {
            tc.lr * step as f64 / tc.warmup as f64
        } else {
            let pr = (step - tc.warmup) as f64 / (tc.steps - tc.warmup).max(1) as f64;
            tc.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * pr.min(1.0)).cos()))
        };
        m.p.adam_step(lr, 1.0 / tc.batch as f64, 1.0, tc.wd);
        done = step;
        let el = start.elapsed().as_secs_f64();
        log(step, loss / tc.batch as f64, el, m);
        if tc.time_budget > 0.0 && el >= tc.time_budget {
            break;
        }
    }
    (done, start.elapsed().as_secs_f64())
}

/// Bits por símbolo y exactitud del LM sobre `text[from..to]`: ventanas de longitud t con paso t/2;
/// solo se puntúa la segunda mitad de cada ventana (cada predicción ve ≥ t/2 de contexto).
pub fn lm_eval(m: &Transformer, text: &[usize], from: usize, to: usize, threads: usize) -> (f64, f64) {
    let t = m.cfg.max_len;
    let half = t / 2;
    // primer bloque: posiciones [from, from+half) con el contexto anterior disponible
    let mut starts = vec![];
    let mut s0 = from.saturating_sub(half);
    while s0 + t <= to {
        starts.push(s0);
        s0 += half;
    }
    let res = crate::par::par_map(&starts, threads, |&s| {
        let ids = &text[s..s + t];
        let lo = m.logits(ids);
        let (mut bits, mut ok, mut n) = (0.0, 0usize, 0usize);
        for i in half..t {
            let pos = s + i + 1; // símbolo predicho
            if pos < from || pos >= to {
                continue;
            }
            let row = &lo.v[(i) * lo.c..(i + 1) * lo.c];
            let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = row.iter().map(|x| (x - mx).exp()).sum();
            let y = text[pos];
            bits -= ((row[y] - mx) - z.ln()) / std::f64::consts::LN_2;
            let am = (0..row.len()).max_by(|a, b| row[*a].partial_cmp(&row[*b]).unwrap()).unwrap();
            ok += (am == y) as usize;
            n += 1;
        }
        (bits, ok, n)
    });
    let (b, o, n) = res.iter().fold((0.0, 0, 0), |a, r| (a.0 + r.0, a.1 + r.1, a.2 + r.2));
    (b / n.max(1) as f64, o as f64 / n.max(1) as f64)
}

/// Genera `n` símbolos muestreando con temperatura.
pub fn lm_sample(m: &Transformer, prompt: &[usize], n: usize, temp: f64, rng: &mut Rng) -> Vec<usize> {
    let t = m.cfg.max_len;
    let mut out = prompt.to_vec();
    for _ in 0..n {
        let s = out.len().saturating_sub(t);
        let lo = m.logits(&out[s..]);
        let last = lo.r - 1;
        let row = &lo.v[last * lo.c..(last + 1) * lo.c];
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = row.iter().map(|x| ((x - mx) / temp).exp()).collect();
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
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_model_gradcheck() {
        for (causal, pool) in [(false, false), (true, false), (false, true)] {
            let cfg = TfCfg { vocab: 5, n_out: 3, max_len: 4, d: 8, heads: 2, layers: 2, ff: 12, causal, pool };
            let mut rng = Rng::new(11);
            let mut m = Transformer::new(cfg, &mut rng);
            let ids = vec![1, 4, 0, 2];
            let tg = if pool { vec![2] } else { vec![0, IGNORE, 2, 1] };
            m.p.zero_grad();
            m.loss_grad(&ids, &tg);
            let loss = |m: &Transformer| {
                let mut g = Graph::new();
                let o = m.forward(&mut g, &ids);
                let l = g.cross_entropy(o, &tg);
                g.val(l).v[0]
            };
            let eps = 1e-5;
            let mut worst: f64 = 0.0;
            for k in 0..m.p.w.len() {
                for j in (0..m.p.w[k].v.len()).step_by(3) {
                    let o = m.p.w[k].v[j];
                    m.p.w[k].v[j] = o + eps;
                    let l1 = loss(&m);
                    m.p.w[k].v[j] = o - eps;
                    let l2 = loss(&m);
                    m.p.w[k].v[j] = o;
                    let num = (l1 - l2) / (2.0 * eps);
                    let ana = m.p.g[k].v[j];
                    if (num - ana).abs() > 1e-7 {
                        worst = worst.max((num - ana).abs() / num.abs().max(ana.abs()));
                    }
                }
            }
            assert!(worst < 1e-4, "causal={causal} pool={pool} err={worst}");
        }
    }

    #[test]
    fn learns_copy_task() {
        // Sanity: el Transformer debe aprender a copiar secuencias (tarea trivial).
        let mut rng = Rng::new(5);
        let mk = |rng: &mut Rng| {
            let x: Vec<usize> = (0..5).map(|_| rng.below(6)).collect();
            Ex { y: x.clone(), x }
        };
        let tr: Vec<Ex> = (0..300).map(|_| mk(&mut rng)).collect();
        let va: Vec<Ex> = (0..100).map(|_| mk(&mut rng)).collect();
        let cfg = TfCfg { vocab: 6, n_out: 6, max_len: 5, d: 16, heads: 2, layers: 1, ff: 32, causal: false, pool: false };
        let tc = TrainCfg { lr: 3e-3, batch: 16, max_steps: 600, eval_every: 50, patience: 100, wd: 0.0, warmup: 20 };
        let r = train(cfg, &tc, &tr, &va, 1);
        let (acc, _) = accuracy(&r.model, &va);
        assert!(acc > 0.95, "copy acc {acc}");
    }

    #[test]
    fn learns_xor_classification() {
        let data: Vec<Ex> = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
            .iter()
            .map(|&(a, b, y)| Ex { x: vec![a, 2 + b], y: vec![y] })
            .collect();
        let cfg = TfCfg { vocab: 4, n_out: 2, max_len: 2, d: 16, heads: 2, layers: 1, ff: 32, causal: false, pool: true };
        let tc = TrainCfg { lr: 3e-3, batch: 4, max_steps: 500, eval_every: 25, patience: 100, wd: 0.0, warmup: 10 };
        let r = train(cfg, &tc, &data, &data, 2);
        assert_eq!(accuracy(&r.model, &data).0, 1.0);
    }
}
