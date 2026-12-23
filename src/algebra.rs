//! "Cristalización algebraica" (sin neuronas, sin gradientes).
//!
//! En la TRN corregida el binding es suma modular por segmento: código(a) ⊛ código(b) = código(a)+código(b).
//! Hipótesis: la tarea (dos operandos → una salida) es un GRUPO CÍCLICO de orden C = nº de clases.
//! Entonces existen códigos x_a, y_b, z_c ∈ Z_C con x_a + y_b = z_c para cada ejemplo de entrenamiento.
//! Se resuelven por propagación de restricciones + búsqueda con vuelta atrás (como un Sudoku).
//! Si los datos contradicen la hipótesis → se rechaza. Si hay más de una solución → se abstiene.

#[derive(Clone)]
struct St {
    x: Vec<Option<i64>>,
    y: Vec<Option<i64>>,
    z: Vec<Option<i64>>,
}

/// Una solución: códigos de operandos y tabla código → clase.
pub struct Sol {
    pub x: Vec<Option<i64>>,
    pub y: Vec<Option<i64>>,
    pub inv: Vec<Option<usize>>,
}

pub struct Crystal {
    /// varias soluciones encontradas (p. ej. distintos automorfismos); se predice solo donde todas coinciden
    pub sols: Vec<Sol>,
    pub c: i64,
}

fn md(v: i64, c: i64) -> i64 {
    ((v % c) + c) % c
}

/// Propaga hasta punto fijo. Devuelve false si hay contradicción.
fn propagate(st: &mut St, tr: &[(usize, usize, usize)], c: i64) -> bool {
    loop {
        let mut changed = false;
        for &(a, b, o) in tr {
            match (st.x[a], st.y[b], st.z[o]) {
                (Some(p), Some(q), None) => {
                    st.z[o] = Some(md(p + q, c));
                    changed = true;
                }
                (Some(p), None, Some(r)) => {
                    st.y[b] = Some(md(r - p, c));
                    changed = true;
                }
                (None, Some(q), Some(r)) => {
                    st.x[a] = Some(md(r - q, c));
                    changed = true;
                }
                (Some(p), Some(q), Some(r)) => {
                    if md(p + q, c) != r {
                        return false;
                    }
                }
                _ => {}
            }
        }
        // las salidas distintas deben tener códigos distintos (si no, el grupo no discrimina las clases)
        let mut seen = vec![false; c as usize];
        for v in st.z.iter().flatten() {
            if seen[*v as usize] {
                return false;
            }
            seen[*v as usize] = true;
        }
        if !changed {
            return true;
        }
    }
}

/// Busca hasta `limit` soluciones completas (sobre las variables que aparecen en train).
fn search(st: St, tr: &[(usize, usize, usize)], c: i64, used: &[(bool, bool, bool)], out: &mut Vec<St>, limit: usize, budget: &mut usize) {
    if out.len() >= limit || *budget == 0 {
        return;
    }
    *budget -= 1;
    let mut st = st;
    if !propagate(&mut st, tr, c) {
        return;
    }
    // elegir una variable libre (de las que aparecen en train)
    let pick = (0..st.x.len())
        .find(|&i| used[i].0 && st.x[i].is_none())
        .map(|i| (0, i))
        .or_else(|| (0..st.y.len()).find(|&i| used[i].1 && st.y[i].is_none()).map(|i| (1, i)))
        .or_else(|| (0..st.z.len()).find(|&i| st.z[i].is_none() && tr.iter().any(|t| t.2 == i)).map(|i| (2, i)));
    match pick {
        None => out.push(st),
        Some((kind, i)) => {
            for v in 0..c {
                let mut s2 = st.clone();
                match kind {
                    0 => s2.x[i] = Some(v),
                    1 => s2.y[i] = Some(v),
                    _ => s2.z[i] = Some(v),
                }
                search(s2, tr, c, used, out, limit, budget);
                if out.len() >= limit || *budget == 0 {
                    return;
                }
            }
        }
    }
}

/// `train`: (operando1, operando2, clase). Devuelve None si la hipótesis de grupo cíclico se rechaza
/// o queda ambigua.
pub fn crystallize(train: &[(usize, usize, usize)], vocab: usize, classes: usize) -> Option<Crystal> {
    let c = classes as i64;
    if train.is_empty() || classes < 2 {
        return None;
    }
    let mut used = vec![(false, false, false); vocab.max(classes)];
    for &(a, b, _) in train {
        used[a].0 = true;
        used[b].1 = true;
    }
    let mut st = St { x: vec![None; vocab], y: vec![None; vocab], z: vec![None; classes] };
    // fijar el gauge de desplazamientos (x_a0 = 0, y_b0 = 0); la escala (automorfismo) queda libre:
    // distintas escalas dan las MISMAS predicciones donde los datos determinan la estructura.
    let (a0, b0, _) = train[0];
    st.x[a0] = Some(0);
    st.y[b0] = Some(0);
    let mut found = vec![];
    let mut budget = 200_000;
    search(st, train, c, &used, &mut found, 8, &mut budget);
    if found.is_empty() {
        return None;
    }
    let sols = found
        .into_iter()
        .map(|s| {
            let mut inv = vec![None; classes];
            for (k, z) in s.z.iter().enumerate() {
                if let Some(v) = z {
                    inv[*v as usize] = Some(k);
                }
            }
            Sol { x: s.x, y: s.y, inv }
        })
        .collect();
    Some(Crystal { sols, c })
}

impl Crystal {
    /// Predicción para (a, b). None = abstención: operando nunca visto, código sin clase,
    /// o las soluciones encontradas discrepan.
    pub fn predict(&self, a: usize, b: usize) -> Option<usize> {
        let mut ans = None;
        for s in &self.sols {
            let p = (*s.x.get(a)?)?;
            let q = (*s.y.get(b)?)?;
            let k = s.inv[md(p + q, self.c) as usize]?;
            match ans {
                None => ans = Some(k),
                Some(prev) if prev != k => return None,
                _ => {}
            }
        }
        ans
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn modadd(p: usize, frac: f64, seed: u64) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize, usize)>) {
        let mut r = Rng::new(seed);
        let mut all: Vec<(usize, usize, usize)> = (0..p).flat_map(|a| (0..p).map(move |b| (a, p + b, (a + b) % p))).collect();
        r.shuffle(&mut all);
        let n = (all.len() as f64 * frac) as usize;
        let test = all.split_off(n);
        (all, test)
    }

    #[test]
    fn crystallizes_modular_addition_and_generalizes() {
        for seed in 1..6 {
            let (tr, te) = modadd(13, 0.5, seed);
            let cr = crystallize(&tr, 26, 13).expect("debería cristalizar");
            let ok = te.iter().filter(|&&(a, b, y)| cr.predict(a, b) == Some(y)).count();
            assert_eq!(ok, te.len(), "seed {seed}");
        }
    }

    #[test]
    fn rejects_random_labels() {
        let (mut tr, _) = modadd(13, 0.5, 3);
        let mut r = Rng::new(9);
        for t in tr.iter_mut() {
            t.2 = r.below(13);
        }
        assert!(crystallize(&tr, 26, 13).is_none());
    }

    #[test]
    fn xor_is_z2() {
        let tr = vec![(0, 2, 0), (0, 3, 1), (1, 2, 1), (1, 3, 0)];
        let cr = crystallize(&tr, 4, 2).unwrap();
        for &(a, b, y) in &tr {
            assert_eq!(cr.predict(a, b), Some(y));
        }
    }
}

// ═══════════════════════ Hipótesis "puntero": salida j = copia de la entrada k_j ═══════════════════════

/// Para cada posición de salida j busca las posiciones de entrada k con y_j == x_k en TODOS los ejemplos.
/// Devuelve None si alguna salida no tiene ninguna k consistente (hipótesis rechazada).
/// Si hay varias k consistentes se guardan todas y se predice solo donde coinciden.
pub fn pointer_fit(train: &[(Vec<usize>, Vec<usize>)]) -> Option<Vec<Vec<usize>>> {
    let (x0, y0) = train.first()?;
    let n_out = y0.len();
    let n_in = x0.len();
    let mut cand: Vec<Vec<usize>> = vec![(0..n_in).collect(); n_out];
    for (x, y) in train {
        if x.len() != n_in || y.len() != n_out {
            return None;
        }
        for j in 0..n_out {
            cand[j].retain(|&k| x[k] == y[j]);
        }
    }
    if cand.iter().any(|c| c.is_empty()) {
        return None;
    }
    Some(cand)
}

pub fn pointer_predict(ptr: &[Vec<usize>], x: &[usize]) -> Vec<Option<usize>> {
    ptr.iter()
        .map(|ks| {
            let v = x.get(ks[0]).copied()?;
            if ks.iter().all(|&k| x.get(k) == Some(&v)) {
                Some(v)
            } else {
                None
            }
        })
        .collect()
}

// ═══════════════════════ Hipótesis "orden cristalizado": salida = entrada ordenada ═══════════════════════

/// Relación de orden aprendida: less[a][b] = a < b (clausura transitiva).
pub struct Order {
    pub less: Vec<Vec<bool>>,
}

/// Comprueba que cada salida es una permutación de su entrada y que existe un orden total parcial
/// consistente con todas las salidas (sin ciclos). Devuelve None si se rechaza.
pub fn order_fit(train: &[(Vec<usize>, Vec<usize>)], vocab: usize) -> Option<Order> {
    let mut less = vec![vec![false; vocab]; vocab];
    for (x, y) in train {
        let mut a = x.clone();
        let mut b = y.clone();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return None; // la salida no es una permutación de la entrada
        }
        for w in y.windows(2) {
            if w[0] != w[1] {
                less[w[0]][w[1]] = true;
            }
        }
    }
    // clausura transitiva (Floyd–Warshall booleano)
    for k in 0..vocab {
        for i in 0..vocab {
            if less[i][k] {
                for j in 0..vocab {
                    if less[k][j] {
                        less[i][j] = true;
                    }
                }
            }
        }
    }
    if (0..vocab).any(|i| less[i][i]) {
        return None; // ciclo ⇒ no hay orden consistente
    }
    Some(Order { less })
}

impl Order {
    /// Ordena x según el orden aprendido; None si hay pares de símbolos distintos incomparables.
    pub fn predict(&self, x: &[usize]) -> Option<Vec<usize>> {
        for &a in x {
            for &b in x {
                if a != b && !self.less[a][b] && !self.less[b][a] {
                    return None;
                }
            }
        }
        let mut y = x.to_vec();
        y.sort_by(|a, b| {
            if a == b {
                std::cmp::Ordering::Equal
            } else if self.less[*a][*b] {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
        Some(y)
    }
}

#[cfg(test)]
mod hyp_tests {
    use super::*;
    use crate::rng::Rng;

    fn data(kind: &str, n: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut r = Rng::new(seed);
        (0..n)
            .map(|_| {
                let x: Vec<usize> = (0..8).map(|_| r.below(10)).collect();
                let y = match kind {
                    "reverse" => x.iter().rev().cloned().collect(),
                    "sort" => {
                        let mut s = x.clone();
                        s.sort();
                        s
                    }
                    _ => (0..8).map(|_| r.below(10)).collect(),
                };
                (x, y)
            })
            .collect()
    }

    #[test]
    fn pointer_learns_reverse_and_rejects_noise() {
        let tr = data("reverse", 32, 1);
        let p = pointer_fit(&tr).unwrap();
        for (x, y) in data("reverse", 50, 2) {
            let pr: Vec<usize> = pointer_predict(&p, &x).into_iter().map(|v| v.unwrap()).collect();
            assert_eq!(pr, y);
        }
        assert!(pointer_fit(&data("random", 32, 3)).is_none());
        assert!(pointer_fit(&data("sort", 64, 4)).is_none());
    }

    #[test]
    fn order_learns_sort_and_rejects_noise() {
        let o = order_fit(&data("sort", 32, 1), 10).unwrap();
        for (x, y) in data("sort", 50, 2) {
            assert_eq!(o.predict(&x).unwrap(), y);
        }
        assert!(order_fit(&data("random", 32, 3), 10).is_none());
        assert!(order_fit(&data("reverse", 32, 3), 10).is_none());
    }
}
