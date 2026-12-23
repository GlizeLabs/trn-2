//! Benchmark: TRN (literal, v3 corregida, v4) vs Transformer ENTRENADO, en tareas simples.
//!
//! Protocolo (idéntico para todos los modelos):
//! * train / val / test disjuntos (se verifica). Test = 1000 entradas nunca vistas (salvo XOR).
//! * Cada modelo elige sus hiperparámetros SOLO por exactitud en val; test se mira una vez.
//! * 3 semillas por punto; se reporta media ± desviación.
//! * Nada está hardcodeado: todas las cifras salen de esta ejecución.
//!
//! Uso: cargo run --release --bin bench [-- --quick] [-- --only copy,sort]
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;
use trn_rs::ag::IGNORE;
use trn_rs::par::{n_threads, par_map};
use trn_rs::sdr::{Block, Space};
use trn_rs::stats::{mean, std};
use trn_rs::tasks::*;
use trn_rs::transformer::{self as tf, Ex, TfCfg, TrainCfg};
use trn_rs::trn::{self, Enc, ProtoCfg};

#[derive(Clone, Debug)]
enum Spec {
    Tf { d: usize, ff: usize, lr: f64, wd: f64, steps: usize, patience: usize },
    Literal,
    Mem { enc: Enc, k: usize },
    Proto { enc: Enc, margin: f64, averaged: bool },
    Groove { enc: Enc, l: usize },
    Crystal,
    Pointer,
    Order,
    Unbind,
}

impl Spec {
    fn family(&self) -> &'static str {
        match self {
            Spec::Tf { .. } => "Transformer",
            Spec::Literal => "TRN-literal",
            Spec::Mem { .. } => "TRN-v3",
            Spec::Proto { .. } => "TRN-v4",
            Spec::Groove { .. } => "TRN-v5",
            Spec::Crystal | Spec::Pointer | Spec::Order => "TRN-H",
            Spec::Unbind => "TRN-unbind*",
        }
    }
    fn desc(&self) -> String {
        match self {
            Spec::Tf { d, lr, wd, .. } => format!("d={d} lr={lr} wd={wd}"),
            Spec::Literal => "D=10000 W=200".into(),
            Spec::Mem { enc, k } => format!("{} k={k}", enc.name()),
            Spec::Proto { enc, margin, averaged } => format!("{} m={margin}{}", enc.name(), if *averaged { " avg" } else { "" }),
            Spec::Groove { enc, l } => format!("surcos {} L={l}", enc.name()),
            Spec::Crystal => "cristalización Z_C".into(),
            Spec::Pointer => "hipótesis puntero".into(),
            Spec::Order => "hipótesis orden cristalizado".into(),
            Spec::Unbind => "W=256 L=64".into(),
        }
    }
}

#[derive(Clone, Debug)]
struct Out {
    /// detalle elegido dentro del trabajo (modo de lectura, abstenciones…)
    note: String,
    val: f64,
    tok: f64,
    seq: f64,
    train_s: f64,
    infer_us: f64,
    size: usize,
}

fn eval(data: &[Ex], mut pred: impl FnMut(&[usize]) -> Vec<usize>) -> (f64, f64, f64) {
    let (mut ok, mut n, mut sok) = (0usize, 0usize, 0usize);
    let t = Instant::now();
    for e in data {
        let p = pred(&e.x);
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
        sok += all as usize;
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / data.len().max(1) as f64;
    (ok as f64 / n.max(1) as f64, sok as f64 / data.len().max(1) as f64, us)
}

fn run(task: &Task, spec: &Spec, seed: u64) -> Out {
    let t0 = Instant::now();
    match spec {
        Spec::Tf { d, ff, lr, wd, steps, patience } => {
            let cfg = TfCfg {
                vocab: task.vocab,
                n_out: task.classes,
                max_len: task.max_len,
                d: *d,
                heads: 4,
                layers: 2,
                ff: *ff,
                causal: false,
                pool: task.pool,
            };
            let tc = TrainCfg { lr: *lr, batch: 32, max_steps: *steps, eval_every: 100, patience: *patience, wd: *wd, warmup: 100 };
            let r = tf::train(cfg, &tc, &task.train, &task.val, seed);
            let train_s = t0.elapsed().as_secs_f64();
            let (tok, seq, us) = eval(&task.test, |x| r.model.predict(x));
            Out { note: String::new(), val: r.best_val, tok, seq, train_s, infer_us: us, size: r.model.n_params() }
        }
        Spec::Literal => {
            let mut m = trn::Literal::new(10_000, 200, task.vocab, task.max_len, seed);
            for e in &task.train {
                m.train(&e.x, &e.y);
            }
            let train_s = t0.elapsed().as_secs_f64();
            let (val, _, _) = eval(&task.val, |x| m.predict(x));
            let (tok, seq, us) = eval(&task.test, |x| m.predict(x));
            Out { note: String::new(), val, tok, seq, train_s, infer_us: us, size: task.train.len() * 200 }
        }
        Spec::Mem { enc, k } => {
            let mut m = trn::Mem::new(Space::new(256, 64), *enc, task.classes, *k, seed);
            for e in &task.train {
                m.store(&e.x, &e.y);
            }
            let train_s = t0.elapsed().as_secs_f64();
            let (val, _, _) = eval(&task.val, |x| m.predict(x));
            let (tok, seq, us) = eval(&task.test, |x| m.predict(x));
            Out { note: String::new(), val, tok, seq, train_s, infer_us: us, size: m.n_stored_bits() }
        }
        Spec::Proto { enc, margin, averaged } => {
            let cfg = ProtoCfg { w: 64, l: 64, enc: *enc, max_epochs: 200, patience: 15, margin: *margin, sediment: false, averaged: *averaged };
            let (m, val, _) = trn::train_proto(&cfg, task.n_out, task.classes, &task.train, &task.val, seed);
            let train_s = t0.elapsed().as_secs_f64();
            let (tok, seq, us) = eval(&task.test, |x| trn::proto_predict(&m, x, *averaged));
            Out { note: String::new(), val, tok, seq, train_s, infer_us: us, size: m.nnz() }
        }
        Spec::Groove { enc, l } => {
            // una sola pasada de almacenamiento; el modo de lectura se elige SOLO por validación
            let m = trn::GrooveModel::fit(Space::new(64, *l), *enc, task.n_out, task.classes, 1.0, &task.train, seed);
            let train_s = t0.elapsed().as_secs_f64();
            let mut best: Option<(f64, trn::Read)> = None;
            for r in trn::Read::all() {
                let (v, _, _) = eval(&task.val, |x| m.predict_read(x, r));
                if best.map_or(true, |(bv, _)| v > bv) {
                    best = Some((v, r));
                }
            }
            let (val, r) = best.unwrap();
            let (tok, seq, us) = eval(&task.test, |x| m.predict_read(x, r));
            Out { note: r.name(), val, tok, seq, train_s, infer_us: us, size: m.nnz() }
        }
        Spec::Crystal => {
            let tr: Vec<(usize, usize, usize)> = task.train.iter().map(|e| (e.x[0], e.x[1], e.y[0])).collect();
            let cr = trn_rs::algebra::crystallize(&tr, task.vocab, task.classes);
            let train_s = t0.elapsed().as_secs_f64();
            let pred = |x: &[usize]| -> Vec<usize> {
                // abstención ⇒ un valor que nunca coincide con una clase ⇒ cuenta como error
                vec![cr.as_ref().and_then(|c| c.predict(x[0], x[1])).unwrap_or(IGNORE - 1)]
            };
            let (val, _, _) = eval(&task.val, pred);
            let (tok, seq, us) = eval(&task.test, pred);
            let abst = task.test.iter().filter(|e| cr.as_ref().and_then(|c| c.predict(e.x[0], e.x[1])).is_none()).count();
            let note = if cr.is_none() { "hipótesis rechazada".to_string() } else { format!("abstenciones test {abst}") };
            Out { note, val, tok, seq, train_s, infer_us: us, size: cr.map_or(0, |c| c.sols.len() * 3 * task.vocab) }
        }
        Spec::Pointer | Spec::Order => {
            let tr: Vec<(Vec<usize>, Vec<usize>)> = task.train.iter().map(|e| (e.x.clone(), e.y.clone())).collect();
            let ptr = if matches!(spec, Spec::Pointer) { trn_rs::algebra::pointer_fit(&tr) } else { None };
            let ord = if matches!(spec, Spec::Order) { trn_rs::algebra::order_fit(&tr, task.vocab.max(task.classes)) } else { None };
            let train_s = t0.elapsed().as_secs_f64();
            let bad = IGNORE - 1; // abstención ⇒ nunca coincide ⇒ error
            let pred = |x: &[usize]| -> Vec<usize> {
                if let Some(p) = &ptr {
                    trn_rs::algebra::pointer_predict(p, x).into_iter().map(|v| v.unwrap_or(bad)).collect()
                } else if let Some(o) = &ord {
                    o.predict(x).unwrap_or_else(|| vec![bad; x.len()])
                } else {
                    vec![bad; x.len()]
                }
            };
            let (val, _, _) = eval(&task.val, pred);
            let (tok, seq, us) = eval(&task.test, pred);
            let note = if ptr.is_none() && ord.is_none() { "hipótesis rechazada".to_string() } else { "hipótesis consistente con train".to_string() };
            Out { note, val, tok, seq, train_s, infer_us: us, size: 0 }
        }
        Spec::Unbind => {
            // Mecanismo de inferencia del paper (Fases 3–4) con binding corregido, PROGRAMADO para esta tarea:
            // contexto = bundle_i (clave_i ⊛ ρ(valor_i)); respuesta = limpieza( ρ⁻¹(contexto ⊘ consulta) ).
            let sp = Space::new(256, 64);
            let cb = trn::Codebook::new(sp, seed);
            let k_sym = task.vocab - task.classes;
            let predict = |x: &[usize]| -> Vec<usize> {
                let n_pairs = (x.len() - 1) / 2;
                let bound: Vec<Block> = (0..n_pairs).map(|i| sp.bind(&cb.tok(x[2 * i]), &sp.permute(&cb.tok(x[2 * i + 1]), 1))).collect();
                let r: Vec<&Block> = bound.iter().collect();
                let ctx = sp.bundle(&r, 3);
                let cand = sp.permute(&sp.unbind(&ctx, &cb.tok(*x.last().unwrap())), sp.w - 1);
                let best = (0..task.classes).max_by_key(|&v| (sp.overlap(&cand, &cb.tok(k_sym + v)), usize::MAX - v)).unwrap();
                let mut y = vec![IGNORE; x.len()];
                *y.last_mut().unwrap() = best;
                y
            };
            let (val, _, _) = eval(&task.val, predict);
            let (tok, seq, us) = eval(&task.test, predict);
            Out { note: String::new(), val, tok, seq, train_s: 0.0, infer_us: us, size: 0 }
        }
    }
}

fn enc_candidates() -> Vec<Enc> {
    let e = Enc::new();
    vec![
        Enc { pos: true, ..e },
        Enc { pos: true, rpos: true, ..e },
        Enc { pos: true, rpos: true, ngram: 3, ..e },
        Enc { pos: true, rpos: true, ngram: 3, ngram_anchor: true, ..e },
        Enc { pos: true, pairs: true, ..e },
        Enc { pos: true, rpos: true, ngram: 3, pairs: true, ..e },
        Enc { pos: true, rpos: true, induct: true, ..e },
        Enc { pos: true, rpos: true, ngram: 3, ngram_anchor: true, induct: true, ..e },
    ]
}

fn specs(family: &str) -> Vec<Spec> {
    let mut v = vec![];
    let (steps, patience, wds): (usize, usize, Vec<f64>) = match family {
        "modadd" => (10_000, 1000, vec![0.1, 1.0]),
        "recall" => (10_000, 40, vec![0.01]),
        _ => (4_000, 10, vec![0.01]),
    };
    for &wd in &wds {
        v.push(Spec::Tf { d: 64, ff: 128, lr: 1e-3, wd, steps, patience });
        v.push(Spec::Tf { d: 64, ff: 128, lr: 3e-3, wd, steps, patience });
        v.push(Spec::Tf { d: 32, ff: 64, lr: 3e-3, wd, steps, patience });
    }
    if family != "modadd" {
        v.push(Spec::Tf { d: 64, ff: 128, lr: 1e-3, wd: 0.1, steps, patience });
    }
    v.push(Spec::Literal);
    for enc in enc_candidates() {
        for k in [1, 5] {
            v.push(Spec::Mem { enc, k });
        }
        for l in [64, 256, 1024] {
            v.push(Spec::Groove { enc, l });
        }
        for margin in [1.0, 4.0, 16.0] {
            for averaged in [false, true] {
                v.push(Spec::Proto { enc, margin, averaged });
            }
        }
    }
    if family == "recall" {
        v.push(Spec::Unbind);
    }
    if family == "xor" || family == "modadd" {
        v.push(Spec::Crystal);
    }
    if family == "copy" || family == "reverse" || family == "sort" {
        v.push(Spec::Pointer);
        v.push(Spec::Order);
    }
    v
}

struct Point {
    family: String,
    name: String,
    n: usize,
    seed: u64,
    task: Task,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let only: Option<Vec<String>> = args.iter().position(|a| a == "--only").map(|i| args[i + 1].split(',').map(|s| s.to_string()).collect());
    let seeds: Vec<u64> = if quick { vec![1] } else { vec![1, 2, 3] };
    let sizes = |f: &str| -> Vec<usize> {
        match (f, quick) {
            ("xor", _) | ("modadd", _) => vec![0],
            ("recall", false) => vec![128, 512, 2048, 8192],
            ("recall", true) => vec![512],
            (_, false) => vec![32, 128, 512, 2048],
            (_, true) => vec![128],
        }
    };
    let families = ["xor", "copy", "reverse", "sort", "senti", "recall", "modadd"];
    let mut points = vec![];
    for f in families {
        if let Some(o) = &only {
            if !o.iter().any(|x| x == f) {
                continue;
            }
        }
        for n in sizes(f) {
            for &s in &seeds {
                let task = match f {
                    "xor" => xor_task(),
                    "copy" | "reverse" | "sort" => seq_task(f, 8, 10, n, 1000 * s + n as u64),
                    "senti" => senti_task(n, 1000 * s + n as u64),
                    "recall" => recall_task(4, 16, 16, n, 1000 * s + n as u64),
                    "modadd" => modadd_task(23, 0.5, 1000 * s),
                    _ => unreachable!(),
                };
                if f != "xor" {
                    assert_disjoint(&task);
                }
                let n_eff = task.train.len();
                points.push(Point { family: f.to_string(), name: task.name.clone(), n: n_eff, seed: s, task });
            }
        }
    }
    // --reuse <csv>: reutiliza resultados ya calculados (mismas semillas ⇒ mismos números)
    let mut cache: std::collections::HashMap<(String, usize, u64, String, String), Out> = std::collections::HashMap::new();
    if let Some(i) = args.iter().position(|a| a == "--reuse") {
        let txt = std::fs::read_to_string(&args[i + 1]).expect("no se pudo leer el CSV de --reuse");
        let sep = if txt.lines().next().unwrap_or("").contains(';') { ';' } else { ',' };
        for line in txt.lines().skip(1) {
            // familia, tarea (puede contener comas en CSVs antiguos), N, semilla, modelo, config, 6 números [, detalle]
            let c: Vec<&str> = line.split(sep).collect();
            let has_note = sep == ';';
            let tail = if has_note { 7 } else { 6 };
            assert!(c.len() >= 6 + tail, "fila CSV inesperada: {line}");
            let k = c.len() - tail; // índice del primer número
            let num = |i: usize| -> f64 { c[k + i].parse().unwrap_or_else(|_| panic!("número inválido en: {line}")) };
            let o = Out {
                note: if has_note { c[c.len() - 1].to_string() } else { String::new() },
                val: num(0),
                tok: num(1),
                seq: num(2),
                train_s: num(3),
                infer_us: num(4),
                size: num(5) as usize,
            };
            let task = c[1..k - 4].join(&sep.to_string());
            let key = (task, c[k - 4].parse().unwrap(), c[k - 3].parse().unwrap(), c[k - 2].to_string(), c[k - 1].to_string());
            cache.insert(key, o);
        }
        eprintln!("cache: {} resultados reutilizables", cache.len());
    }
    let mut jobs = vec![];
    for (pi, p) in points.iter().enumerate() {
        for s in specs(&p.family) {
            jobs.push((pi, s));
        }
    }
    // los Transformers primero (son los trabajos largos) para equilibrar la carga
    jobs.sort_by_key(|(_, s)| !matches!(s, Spec::Tf { .. }));
    let th = n_threads();
    eprintln!("{} puntos, {} trabajos, {} hilos", points.len(), jobs.len(), th);
    let t0 = Instant::now();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let outs = par_map(&jobs, th, |(pi, s)| {
        let p = &points[*pi];
        if let Some(o) = cache.get(&(p.name.clone(), p.n, p.seed, s.family().to_string(), s.desc())) {
            return o.clone();
        }
        let o = run(&p.task, s, p.seed * 7919 + 17);
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if matches!(s, Spec::Tf { .. }) || k % 200 == 0 {
            eprintln!("[{k}/{} {:.0}s] {} N={} seed={} {} {} val={:.3} test={:.3} ({:.1}s)", jobs.len(), t0.elapsed().as_secs_f64(), p.name, p.n, p.seed, s.family(), s.desc(), o.val, o.tok, o.train_s);
        }
        o
    });

    // selección por validación: para cada (punto, familia de modelo) el config con mejor val (empate → el primero)
    let mut best: BTreeMap<(usize, &'static str), (Spec, Out)> = BTreeMap::new();
    let mut raw = String::from("familia;tarea;N;semilla;modelo;config;val;test_tok;test_seq;train_s;infer_us;tamaño;detalle\n");
    for ((pi, s), o) in jobs.iter().zip(&outs) {
        let p = &points[*pi];
        writeln!(raw, "{};{};{};{};{};{};{:.4};{:.4};{:.4};{:.3};{:.2};{};{}", p.family, p.name, p.n, p.seed, s.family(), s.desc(), o.val, o.tok, o.seq, o.train_s, o.infer_us, o.size, o.note).unwrap();
        let mut keys = vec![(*pi, s.family())];
        if matches!(s.family(), "TRN-v5" | "TRN-H") {
            keys.push((*pi, "TRN-v5+H")); // memoria pura + hipótesis estructurales, elegido por val
        }
        for key in keys {
            let better = match best.get(&key) {
                None => true,
                Some((_, b)) => o.val > b.val,
            };
            if better {
                best.insert(key, (s.clone(), o.clone()));
            }
        }
    }

    let models = ["Transformer", "TRN-literal", "TRN-v3", "TRN-v4", "TRN-v5", "TRN-v5+H", "TRN-unbind*"];
    let mut md = String::new();
    writeln!(md, "# Benchmark TRN vs Transformer entrenado\n").unwrap();
    writeln!(md, "Generado por `cargo run --release --bin bench{}`. Tiempo total {:.0}s con {th} hilos. {} configuraciones entrenadas.\n", if quick { " -- --quick" } else { "" }, t0.elapsed().as_secs_f64(), jobs.len()).unwrap();
    writeln!(md, "Protocolo: train/val/test disjuntos; cada modelo elige config por exactitud en **val**; se reporta **test** (1000 entradas no vistas, salvo XOR) como media ± desviación sobre {} semilla(s). Exactitud por token (y de secuencia completa para tareas seq→seq).\n", seeds.len()).unwrap();
    writeln!(md, "Modelos: `TRN-literal` = especificación tal cual · `TRN-v3` = códigos de bloque corregidos + memoria k-NN · `TRN-v4` = memoria de contadores entrenada por refuerzo con margen (**matemáticamente un perceptrón**: se parece a una red neuronal) · `TRN-v5` = **sin neuronas**: una sola pasada de almacenamiento (surcos) + lectura por fatiga informacional o por backoff del surco más puro (elegida por val); sin pesos ajustados por error ni gradientes · `TRN-v5+H` = lo mejor (por val) entre TRN-v5 y las **hipótesis estructurales** `TRN-H`: *cristalización algebraica* (grupo cíclico resuelto por propagación de restricciones), *puntero* (salida j = copia de la entrada k) y *orden cristalizado* (orden total deducido de las salidas). Las hipótesis se verifican contra train y se rechazan si no encajan; son sesgos inductivos fuertes, no memoria.\n").unwrap();
    writeln!(md, "`TRN-unbind*` = mecanismo de unbinding del paper con binding corregido, **programado a mano** para la tarea (no aprende); se incluye como referencia, no como competidor.\n").unwrap();
    let mut fams: Vec<String> = vec![];
    for p in &points {
        if !fams.contains(&p.family) {
            fams.push(p.family.clone());
        }
    }
    let mut summary = vec![];
    for f in &fams {
        let pts: Vec<usize> = (0..points.len()).filter(|&i| &points[i].family == f).collect();
        let name = points[pts[0]].name.clone();
        let note = points[pts[0]].task.note.clone();
        writeln!(md, "## {name}\n").unwrap();
        if !note.is_empty() {
            writeln!(md, "_{note}_\n").unwrap();
        }
        let present: Vec<&str> = models.iter().cloned().filter(|m| pts.iter().any(|&i| best.contains_key(&(i, *m)))).collect();
        let is_seq = !points[pts[0]].task.pool && f != "recall";
        let mut ns: Vec<usize> = pts.iter().map(|&i| points[i].n).collect();
        ns.dedup();
        for metric in if is_seq { vec!["tok", "seq"] } else { vec!["tok"] } {
            writeln!(md, "{}\n", if metric == "tok" { "**Exactitud en test (por token)**" } else { "**Exactitud en test (secuencia completa)**" }).unwrap();
            writeln!(md, "| N train | {} | mejor (sin contar v5+H) |", present.join(" | ")).unwrap();
            writeln!(md, "|---|{}---|", "---|".repeat(present.len())).unwrap();
            for &n in &ns {
                let mut cells = vec![];
                let mut means = vec![];
                for m in &present {
                    let v: Vec<f64> = pts.iter().filter(|&&i| points[i].n == n).filter_map(|&i| best.get(&(i, *m))).map(|(_, o)| if metric == "tok" { o.tok } else { o.seq }).collect();
                    let (mu, sd) = (mean(&v), std(&v));
                    means.push(mu);
                    cells.push(format!("{:.1} ± {:.1}", 100.0 * mu, 100.0 * sd));
                }
                // ganador entre modelos que APRENDEN (excluye TRN-unbind*)
                let mut wi = 0;
                for (i, m) in present.iter().enumerate() {
                    if *m != "TRN-unbind*" && *m != "TRN-v5+H" && means[i] > means[wi] {
                        wi = i;
                    }
                }
                let ties: Vec<&str> = present.iter().enumerate().filter(|(i, m)| **m != "TRN-unbind*" && **m != "TRN-v5+H" && (means[*i] - means[wi]).abs() < 0.005).map(|(_, m)| *m).collect();
                let w = ties.join(" = ");
                if metric == "tok" {
                    let tf_i = present.iter().position(|m| *m == "Transformer").unwrap();
                    let v4_i = present.iter().position(|m| *m == "TRN-v4").unwrap();
                    let v5_i = present.iter().position(|m| *m == "TRN-v5").unwrap();
                    let vh_i = present.iter().position(|m| *m == "TRN-v5+H").unwrap();
                    summary.push((name.clone(), n, means[v5_i], means[vh_i], means[v4_i], means[tf_i]));
                }
                writeln!(md, "| {n} | {} | {w} |", cells.join(" | ")).unwrap();
            }
            writeln!(md).unwrap();
        }
        writeln!(md, "**Coste (media sobre semillas, config elegida)**\n").unwrap();
        writeln!(md, "| N train | modelo | config elegida (semilla 1) | entrenamiento (s) | inferencia (µs/ej) | tamaño |").unwrap();
        writeln!(md, "|---|---|---|---|---|---|").unwrap();
        for &n in &ns {
            for m in &present {
                let sel: Vec<&(Spec, Out)> = pts.iter().filter(|&&i| points[i].n == n).filter_map(|&i| best.get(&(i, *m))).collect();
                let ts: Vec<f64> = sel.iter().map(|(_, o)| o.train_s).collect();
                let us: Vec<f64> = sel.iter().map(|(_, o)| o.infer_us).collect();
                let unit = match *m {
                    "Transformer" => "parámetros f64",
                    "TRN-v4" => "contadores i32 ≠ 0",
                    "TRN-v5" => "contadores u32 ≠ 0",
                    "TRN-v5+H" => "(ver config)",
                    "TRN-literal" => "índices guardados",
                    "TRN-v3" => "segmentos guardados",
                    _ => "",
                };
                let d = if sel[0].1.note.is_empty() { sel[0].0.desc() } else { format!("{} ({})", sel[0].0.desc(), sel[0].1.note) };
                writeln!(md, "| {n} | {m} | {d} | {:.3} | {:.1} | {} {} |", mean(&ts), mean(&us), sel[0].1.size, unit).unwrap();
            }
        }
        writeln!(md).unwrap();
    }
    writeln!(md, "## Resumen: TRN-v5 (sin neuronas) vs Transformer (exactitud por token en test)\n").unwrap();
    writeln!(md, "| tarea | N train | TRN-v5 (memoria pura) | TRN-v5+H (con hipótesis) | TRN-v4 (perceptrón) | Transformer | veredicto v5 | veredicto v5+H |").unwrap();
    writeln!(md, "|---|---|---|---|---|---|---|---|").unwrap();
    let verdict = |d: f64| if d > 1.0 { "**TRN gana**" } else if d < -1.0 { "Transformer gana" } else { "empate (±1)" };
    for (name, n, a, h, b4, b) in &summary {
        writeln!(md, "| {name} | {n} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {} |", 100.0 * a, 100.0 * h, 100.0 * b4, 100.0 * b, verdict(100.0 * (a - b)), verdict(100.0 * (h - b))).unwrap();
    }
    std::fs::create_dir_all("results").ok();
    let tag = if quick { "_quick" } else { "" };
    std::fs::write(format!("results/BENCH{tag}.md"), &md).unwrap();
    std::fs::write(format!("results/bench_raw{tag}.csv"), &raw).unwrap();
    println!("{md}");
}
