//! Tareas simples con divisiones train / val / test DISJUNTAS (verificado por construcción).
use crate::ag::IGNORE;
use crate::rng::Rng;
use crate::transformer::Ex;
use std::collections::HashSet;

#[derive(Clone, Debug)]
pub struct Task {
    pub name: String,
    pub vocab: usize,
    pub classes: usize,
    pub max_len: usize,
    /// nº de posiciones de salida (1 si es clasificación de secuencia)
    pub n_out: usize,
    /// true ⇒ una salida por secuencia (pool en el Transformer)
    pub pool: bool,
    pub train: Vec<Ex>,
    pub val: Vec<Ex>,
    pub test: Vec<Ex>,
    pub note: String,
}

/// Genera ejemplos únicos con `gen` y los reparte en train/val/test sin solapamiento de entradas.
fn split_unique(mut gen: impl FnMut(&mut Rng) -> Ex, n_train: usize, n_val: usize, n_test: usize, rng: &mut Rng) -> (Vec<Ex>, Vec<Ex>, Vec<Ex>) {
    let total = n_train + n_val + n_test;
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut all = Vec::with_capacity(total);
    let mut tries = 0usize;
    while all.len() < total {
        tries += 1;
        assert!(tries < total * 1000 + 100_000, "no hay suficientes ejemplos únicos");
        let e = gen(rng);
        if seen.insert(e.x.clone()) {
            all.push(e);
        }
    }
    let test = all.split_off(n_train + n_val);
    let val = all.split_off(n_train);
    (all, val, test)
}

pub fn assert_disjoint(t: &Task) {
    let tr: HashSet<&Vec<usize>> = t.train.iter().map(|e| &e.x).collect();
    for e in t.val.iter().chain(&t.test) {
        assert!(!tr.contains(&e.x), "fuga: entrada de val/test presente en train ({})", t.name);
    }
}

pub fn seq_task(kind: &str, len: usize, vocab: usize, n_train: usize, seed: u64) -> Task {
    let mut rng = Rng::new(seed);
    let k = kind.to_string();
    let gen = move |r: &mut Rng| {
        let x: Vec<usize> = (0..len).map(|_| r.below(vocab)).collect();
        let y = match k.as_str() {
            "copy" => x.clone(),
            "reverse" => x.iter().rev().cloned().collect(),
            "sort" => {
                let mut s = x.clone();
                s.sort_unstable();
                s
            }
            _ => panic!("tarea desconocida"),
        };
        Ex { x, y }
    };
    let (train, val, test) = split_unique(gen, n_train, 200, 1000, &mut rng);
    Task {
        name: format!("{kind}(L={len},V={vocab})"),
        vocab,
        classes: vocab,
        max_len: len,
        n_out: len,
        pool: false,
        train,
        val,
        test,
        note: String::new(),
    }
}

/// XOR de 2 bits: solo existen 4 entradas, así que train = val = test (pura memorización).
pub fn xor_task() -> Task {
    let data: Vec<Ex> = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        .iter()
        .map(|&(a, b, y)| Ex { x: vec![a, 2 + b], y: vec![y] })
        .collect();
    Task {
        name: "xor(4 patrones)".into(),
        vocab: 4,
        classes: 2,
        max_len: 2,
        n_out: 1,
        pool: true,
        train: data.clone(),
        val: data.clone(),
        test: data,
        note: "train=test: con 4 entradas posibles no existe generalización; mide capacidad de memorizar".into(),
    }
}

/// Recuperación asociativa en contexto: k1 v1 k2 v2 … kn vn q → valor de q.
/// Claves 0..K, valores K..K+V, todas las claves de un ejemplo distintas.
pub fn recall_task(n_pairs: usize, k_sym: usize, v_sym: usize, n_train: usize, seed: u64) -> Task {
    let mut rng = Rng::new(seed);
    let gen = move |r: &mut Rng| {
        let keys = r.sample_distinct(k_sym, n_pairs);
        let mut x = vec![];
        let mut vals = vec![];
        for &k in &keys {
            let v = r.below(v_sym);
            x.push(k);
            x.push(k_sym + v);
            vals.push(v);
        }
        let qi = r.below(n_pairs);
        x.push(keys[qi]);
        let mut y = vec![IGNORE; x.len()];
        *y.last_mut().unwrap() = vals[qi];
        Ex { x, y }
    };
    let (train, val, test) = split_unique(gen, n_train, 200, 1000, &mut rng);
    Task {
        name: format!("recall(pares={n_pairs},K={k_sym},V={v_sym})"),
        vocab: k_sym + v_sym,
        classes: v_sym,
        max_len: 2 * n_pairs + 1,
        n_out: 2 * n_pairs + 1,
        pool: false,
        train,
        val,
        test,
        note: "la salida se evalúa solo en la última posición".into(),
    }
}

/// (a + b) mod p con una fracción de los p² pares para entrenar; test = pares nunca vistos.
pub fn modadd_task(p: usize, train_frac: f64, seed: u64) -> Task {
    let mut rng = Rng::new(seed);
    let mut pairs: Vec<(usize, usize)> = (0..p).flat_map(|a| (0..p).map(move |b| (a, b))).collect();
    rng.shuffle(&mut pairs);
    let n_tr = ((p * p) as f64 * train_frac).round() as usize;
    let n_val = ((p * p - n_tr) / 4).max(1);
    let mk = |&(a, b): &(usize, usize)| Ex { x: vec![a, p + b], y: vec![(a + b) % p] };
    let train: Vec<Ex> = pairs[..n_tr].iter().map(mk).collect();
    let val: Vec<Ex> = pairs[n_tr..n_tr + n_val].iter().map(mk).collect();
    let test: Vec<Ex> = pairs[n_tr + n_val..].iter().map(mk).collect();
    Task {
        name: format!("modadd(p={p},train={:.0}%)", train_frac * 100.0),
        vocab: 2 * p,
        classes: p,
        max_len: 2,
        n_out: 1,
        pool: true,
        train,
        val,
        test,
        note: "test = pares (a,b) nunca vistos".into(),
    }
}

/// Sentimiento con negación y "pero" (el orden importa).
/// Frase: <sujeto> fue [no] [muy] ADJ  [pero <sujeto> fue [no] [muy] ADJ]
/// Etiqueta = polaridad de la ÚLTIMA cláusula (la que sigue a "pero"), invertida si lleva "no".
pub mod senti {
    pub const POS: [&str; 8] = ["buena", "genial", "excelente", "bonita", "divertida", "brillante", "agradable", "fantastica"];
    pub const NEG: [&str; 8] = ["mala", "aburrida", "horrible", "terrible", "lenta", "pesima", "triste", "floja"];
    pub const SUBJ: [&str; 6] = ["la pelicula", "la trama", "la musica", "el final", "la actuacion", "la historia"];
    pub const FUNC: [&str; 4] = ["fue", "no", "muy", "pero"];
}

pub fn senti_task(n_train: usize, seed: u64) -> Task {
    use senti::*;
    // vocabulario: 0..4 función, luego sujetos (2 tokens c/u se tratan como 1 token compuesto), adjetivos
    let fue = 0;
    let no = 1;
    let muy = 2;
    let pero = 3;
    let subj0 = 4;
    let pos0 = subj0 + SUBJ.len();
    let neg0 = pos0 + POS.len();
    let vocab = neg0 + NEG.len();
    let mut rng = Rng::new(seed);
    let clause = move |r: &mut Rng, x: &mut Vec<usize>| -> usize {
        x.push(subj0 + r.below(SUBJ.len()));
        x.push(fue);
        let negd = r.below(2) == 1;
        if negd {
            x.push(no);
        }
        if r.below(2) == 1 {
            x.push(muy);
        }
        let positive = r.below(2) == 1;
        x.push(if positive { pos0 + r.below(POS.len()) } else { neg0 + r.below(NEG.len()) });
        (positive ^ negd) as usize
    };
    let gen = move |r: &mut Rng| {
        let mut x = vec![];
        let mut lab = clause(r, &mut x);
        if r.below(2) == 1 {
            x.push(pero);
            lab = clause(r, &mut x);
        }
        Ex { x, y: vec![lab] }
    };
    let (train, val, test) = split_unique(gen, n_train, 200, 1000, &mut rng);
    Task {
        name: "sentimiento(negación+pero)".into(),
        vocab,
        classes: 2,
        max_len: 11,
        n_out: 1,
        pool: true,
        train,
        val,
        test,
        note: "etiqueta = polaridad de la última cláusula, invertida por 'no'".into(),
    }
}

pub fn senti_decode(x: &[usize]) -> String {
    use senti::*;
    let subj0 = 4;
    let pos0 = subj0 + SUBJ.len();
    let neg0 = pos0 + POS.len();
    x.iter()
        .map(|&t| {
            if t < 4 {
                FUNC[t].to_string()
            } else if t < pos0 {
                SUBJ[t - subj0].to_string()
            } else if t < neg0 {
                POS[t - pos0].to_string()
            } else {
                NEG[t - neg0].to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_are_disjoint() {
        for t in [seq_task("copy", 6, 8, 300, 1), seq_task("sort", 6, 8, 300, 1), recall_task(4, 16, 16, 300, 1), senti_task(300, 1), modadd_task(13, 0.5, 1)] {
            assert_disjoint(&t);
            for e in t.train.iter().chain(&t.val).chain(&t.test) {
                assert!(e.x.len() <= t.max_len);
                assert!(e.x.iter().all(|&v| v < t.vocab));
                assert!(e.y.iter().all(|&v| v == IGNORE || v < t.classes));
                assert_eq!(e.y.len(), if t.pool { 1 } else { e.x.len() });
            }
        }
    }
    #[test]
    fn senti_labels_are_right() {
        // "la pelicula fue no buena pero el final fue muy mala" → última cláusula: mala ⇒ 0
        let t = senti_task(50, 3);
        for e in t.train.iter().take(20) {
            let s = senti_decode(&e.x);
            let last = s.rsplit("pero").next().unwrap();
            let neg = last.contains(" no ");
            let pos = senti::POS.iter().any(|w| last.ends_with(w));
            assert_eq!(e.y[0], (pos ^ neg) as usize, "{s}");
        }
    }
    #[test]
    fn recall_label_is_value_of_query() {
        let t = recall_task(3, 8, 8, 20, 2);
        for e in &t.train {
            let q = *e.x.last().unwrap();
            let i = (0..3).find(|&i| e.x[2 * i] == q).unwrap();
            assert_eq!(*e.y.last().unwrap(), e.x[2 * i + 1] - 8);
        }
    }
}
