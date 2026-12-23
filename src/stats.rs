//! Estadística mínima: media, desviación, intervalo de Wilson.
pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() { return f64::NAN; }
    x.iter().sum::<f64>() / x.len() as f64
}
pub fn std(x: &[f64]) -> f64 {
    if x.len() < 2 { return 0.0; }
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}
