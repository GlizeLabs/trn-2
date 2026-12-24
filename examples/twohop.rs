// ¿Puede la TRN responder relaciones que NUNCA almacenó, combinando surcos existentes?
//
// Tarea: N entidades y R = 2 relaciones funcionales (p. ej. "padre", "jefe"), cada una una función
// aleatoria entidad → entidad. Hechos de un paso: (A, r) → f_r(A). Consulta de k pasos: (A, r1, …, rk) →
// f_rk(…f_r1(A)).
//   · train: TODOS los hechos de un paso + consultas de dos pasos de un 70 % de las entidades (para que el
//     Transformer aprenda el formato y la composición en esas entidades);
//   · val: consultas de dos pasos de otro 15 % de entidades (solo para elegir hiperparámetros);
//   · test: consultas de dos pasos del 15 % restante (su composición NUNCA se mostró; sus hechos de un
//     paso sí) y consultas de TRES pasos de esas mismas entidades (nadie vio nunca tres pasos).
//
// TRN: memoria distribuida POR CONTEO sobre SDRs de bloques (L segmentos de W valores). Guardar (A, r, B):
// clave = A ⊛ r; en cada segmento s se cuenta el valor B_s bajo la clave k_s. Consultar: unbinding →
// voto por segmento → limpieza por resonancia (entidad con más segmentos coincidentes). Varios pasos =
// encadenar consultas sobre la entidad limpiada. La TRN almacena SOLO los hechos de un paso.
//
// Transformer: encoder de 2 capas (autograd propio verificado), AdamW, hiperparámetros elegidos por val,
// early stopping por val; test una vez.
use std::collections::HashMap;
use std::time::Instant;
use trn_rs::ag::IGNORE;
use trn_rs::rng::Rng;
use trn_rs::sdr::{Block, Space};
use trn_rs::transformer::{self as tf, Ex, TfCfg, TrainCfg};

struct World {
    n: usize,
    f: Vec<Vec<usize>>, // f[r][a]
}
impl World {
    fn new(n: usize, r: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        World { n, f: (0..r).map(|_| (0..n).map(|_| rng.below(n)).collect()).collect() }
    }
    fn answer(&self, a: usize, rels: &[usize]) -> usize {
        rels.iter().fold(a, |x, &r| self.f[r][x])
    }
}

/// Memoria distribuida por conteo: por segmento, clave (valor del segmento) → [(valor, cuenta)].
struct TrnMem {
    sp: Space,
    ent: Vec<Block>,
    rel: Vec<Block>,
    seg: Vec<HashMap<u16, Vec<(u16, u32)>>>,
    /// índice inverso para la limpieza: por segmento, valor → entidades con ese valor
    inv: Vec<HashMap<u16, Vec<u32>>>,
    /// true: lectura por RESONANCIA con toda la superposición del hueco; false: ganador por segmento
    resonance: bool,
}
impl TrnMem {
    fn new(sp: Space, n: usize, r: usize) -> Self {
        let ent: Vec<Block> = (0..n).map(|i| sp.hashed(0xE47 ^ (i as u64) << 8)).collect();
        let rel = (0..r).map(|i| sp.hashed(0x9E1 ^ (i as u64) << 40)).collect();
        let seg = (0..sp.w).map(|_| HashMap::new()).collect();
        let mut inv: Vec<HashMap<u16, Vec<u32>>> = (0..sp.w).map(|_| HashMap::new()).collect();
        for (i, e) in ent.iter().enumerate() {
            for s in 0..sp.w {
                inv[s].entry(e.0[s]).or_default().push(i as u32);
            }
        }
        TrnMem { sp, ent, rel, seg, inv, resonance: false }
    }
    fn store(&mut self, a: usize, r: usize, b: usize) {
        let k = self.sp.bind(&self.ent[a], &self.rel[r]);
        for s in 0..self.sp.w {
            let e = self.seg[s].entry(k.0[s]).or_default();
            match e.iter_mut().find(|x| x.0 == self.ent[b].0[s]) {
                Some(x) => x.1 += 1,
                None => e.push((self.ent[b].0[s], 1)),
            }
        }
    }
    /// Un paso: unbinding + voto por segmento + limpieza por resonancia. Devuelve (entidad, resonancia).
    fn step(&self, x: &Block, r: usize) -> (usize, usize) {
        let k = self.sp.bind(x, &self.rel[r]);
        if self.resonance {
            // cada entidad recibe un voto por cada segmento cuyo hueco contiene su valor
            let mut votes: HashMap<u32, u16> = HashMap::new();
            for s in 0..self.sp.w {
                if let Some(vals) = self.seg[s].get(&k.0[s]) {
                    for &(v, _) in vals {
                        if let Some(es) = self.inv[s].get(&v) {
                            for &e in es {
                                *votes.entry(e).or_default() += 1;
                            }
                        }
                    }
                }
            }
            return votes.into_iter().max_by_key(|&(e, c)| (c, std::cmp::Reverse(e))).map_or((0, 0), |(e, c)| (e as usize, c as usize));
        }
        let raw: Vec<Option<u16>> =
            (0..self.sp.w).map(|s| self.seg[s].get(&k.0[s]).and_then(|v| v.iter().max_by_key(|e| e.1).map(|e| e.0))).collect();
        let mut best = (0, 0);
        for (i, e) in self.ent.iter().enumerate() {
            let res = raw.iter().zip(&e.0).filter(|(a, b)| **a == Some(**b)).count();
            if res > best.1 {
                best = (i, res);
            }
        }
        best
    }
    fn query(&self, a: usize, rels: &[usize]) -> usize {
        let mut x = a;
        for &r in rels {
            x = self.step(&self.ent[x], r).0;
        }
        x
    }
    fn bytes(&self) -> usize {
        self.seg.iter().map(|m| m.values().map(|v| 2 + 6 * v.len()).sum::<usize>()).sum()
    }
}

fn combos(r: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    for _ in 0..k {
        out = out.into_iter().flat_map(|c| (0..r).map(move |x| [c.clone(), vec![x]].concat())).collect();
    }
    out
}

fn ex(w: &World, a: usize, rels: &[usize]) -> Ex {
    let mut x = vec![a];
    x.extend(rels.iter().map(|&r| w.n + r));
    let mut y = vec![IGNORE; x.len()];
    *y.last_mut().unwrap() = w.answer(a, rels);
    Ex { x, y }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let with_tf = !args.iter().any(|a| a == "--solo-trn");
    let r = 2;
    let w = World::new(n, r, 7);
    let mut ents: Vec<usize> = (0..n).collect();
    Rng::new(11).shuffle(&mut ents);
    let (n_tr, n_va) = (n * 70 / 100, n * 15 / 100);
    let (e_tr, e_va, e_te) = (&ents[..n_tr], &ents[n_tr..n_tr + n_va], &ents[n_tr + n_va..]);
    let one: Vec<Ex> = (0..n).flat_map(|a| (0..r).map(move |rr| (a, rr))).map(|(a, rr)| ex(&w, a, &[rr])).collect();
    let two_tr: Vec<Ex> = e_tr.iter().flat_map(|&a| combos(r, 2).into_iter().map(move |c| (a, c))).map(|(a, c)| ex(&w, a, &c)).collect();
    let two_va: Vec<Ex> = e_va.iter().flat_map(|&a| combos(r, 2).into_iter().map(move |c| (a, c))).map(|(a, c)| ex(&w, a, &c)).collect();
    let two_te: Vec<Ex> = e_te.iter().flat_map(|&a| combos(r, 2).into_iter().map(move |c| (a, c))).map(|(a, c)| ex(&w, a, &c)).collect();
    let three_te: Vec<Ex> = e_te.iter().flat_map(|&a| combos(r, 3).into_iter().map(move |c| (a, c))).map(|(a, c)| ex(&w, a, &c)).collect();
    println!("N = {n} entidades, R = {r} relaciones. Train: {} hechos de un paso + {} consultas de dos pasos ({} entidades).", one.len(), two_tr.len(), e_tr.len());
    println!("Val: {} consultas de dos pasos. Test: {} de dos pasos y {} de tres pasos (entidades cuya composición nunca se mostró).\n", two_va.len(), two_te.len(), three_te.len());
    let acc_last = |pred: &dyn Fn(&Ex) -> usize, d: &[Ex]| d.iter().filter(|e| pred(e) == *e.y.last().unwrap()).count() as f64 / d.len() as f64;

    // ── TRN: guarda SOLO los hechos de un paso ──
    println!("| modelo | 1 paso (train) | 2 pasos (entidades de train) | 2 pasos val | **2 pasos test** | **3 pasos test** | almacenado | tiempo |");
    println!("|---|---|---|---|---|---|---|---|");
    let all = [("TRN, segmentos de 1.024, lectura por ganador", 1024usize, false), ("TRN, segmentos de 1.024, lectura por resonancia", 1024, true), ("TRN, segmentos de 65.535, lectura por resonancia", 65535, true)];
    // --rapido: solo la variante de segmentos grandes (las otras escalan como N por consulta)
    let vars = if args.iter().any(|a| a == "--rapido") { &all[2..] } else { &all[..] };
    for &(name, l, res) in vars {
    let t0 = Instant::now();
    let mut m = TrnMem::new(Space::new(64, l), n, r);
    m.resonance = res;
    for a in 0..n {
        for rr in 0..r {
            m.store(a, rr, w.f[rr][a]);
        }
    }
    let fit = t0.elapsed().as_secs_f64();
    let tq = |e: &Ex| m.query(e.x[0], &e.x[1..].iter().map(|&t| t - n).collect::<Vec<_>>());
    println!(
        "| {name} | {:.1} % | {:.1} % | {:.1} % | **{:.1} %** | **{:.1} %** | {} hechos, {:.2} MB | {:.2} s |",
        100.0 * acc_last(&tq, &one),
        100.0 * acc_last(&tq, &two_tr),
        100.0 * acc_last(&tq, &two_va),
        100.0 * acc_last(&tq, &two_te),
        100.0 * acc_last(&tq, &three_te),
        n * r,
        m.bytes() as f64 / 1e6,
        t0.elapsed().as_secs_f64().max(fit)
    );
    }
    println!("| azar | {:.1} % | | | | | | |", 100.0 / n as f64);
    if !with_tf {
        return;
    }

    // ── Transformer: hiperparámetros por val ──
    let train_set: Vec<Ex> = one.iter().chain(&two_tr).cloned().collect();
    let mut best: Option<(f64, String, tf::TrainResult)> = None;
    for &(d, lr, wd) in &[(64usize, 1e-3, 0.1), (128, 1e-3, 0.1), (128, 1e-3, 1.0), (128, 3e-3, 1.0), (256, 1e-3, 0.1), (256, 1e-3, 1.0)] {
        let t0 = Instant::now();
        let cfg = TfCfg { vocab: n + r, n_out: n, max_len: 4, d, heads: 4, layers: 2, ff: 4 * d, causal: false, pool: false };
        let tc = TrainCfg { lr, batch: 64, max_steps: 40_000, eval_every: 250, patience: 40, wd, warmup: 200 };
        let res = tf::train(cfg, &tc, &train_set, &two_va, 3);
        let name = format!("d={d}, lr={lr}, wd={wd}");
        let tr2 = acc_last(&|e: &Ex| *res.model.predict(&e.x).last().unwrap(), &two_tr);
        println!("  Transformer {name}: val {:.1} %, 2 pasos (entidades de train) {:.1} %, {} pasos, {:.0} s", 100.0 * res.best_val, 100.0 * tr2, res.steps, t0.elapsed().as_secs_f64());
        if best.as_ref().map_or(true, |b| res.best_val > b.0) {
            best = Some((res.best_val, name, res));
        }
    }
    let (bv, name, res) = best.unwrap();
    let p = |e: &Ex| *res.model.predict(&e.x).last().unwrap();
    println!(
        "| Transformer ({name}, elegido por val) | {:.1} % | {:.1} % | {:.1} % | **{:.1} %** | **{:.1} %** | {} parámetros | |",
        100.0 * acc_last(&p, &one),
        100.0 * acc_last(&p, &two_tr),
        100.0 * bv,
        100.0 * acc_last(&p, &two_te),
        100.0 * acc_last(&p, &three_te),
        res.model.n_params()
    );
}
