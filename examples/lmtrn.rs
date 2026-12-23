// Ajuste de la TRN-LM en Tiny Shakespeare (misma división que bin/lm): orden × KN simple/modificado × precisión.
use trn_rs::{lm::{self, TrnLm}, trn::Quant};
use std::time::Instant;
fn main(){
  let raw=std::fs::read("data/tinyshakespeare.txt").unwrap();
  let mut a=raw.clone(); a.sort_unstable(); a.dedup(); let mut idx=[0u8;256]; for (i,&c) in a.iter().enumerate(){idx[c as usize]=i as u8;}
  let text:Vec<u8>=raw.iter().map(|&c|idx[c as usize]).collect(); let v=a.len(); let n=text.len();
  let (tr,va)=((n as f64*0.855) as usize,(n as f64*0.9) as usize);
  let mut best=(f64::INFINITY,String::new());
  for &(qn,q) in &[("32b",Quant::Exact),("sat4",Quant::Saturating(4)),("hib4",Quant::Hybrid{bits:4,lin:5,shift:1})] {
    for &modified in &[false,true] { for &order in &[5usize,6,7,8,10] {
      let t0=Instant::now(); let mut m=TrnLm::new(order,v,7); m.modified=modified; m.quant=q; m.fit(&text[..tr]); let fit=t0.elapsed().as_secs_f64();
      let (vb,_)=lm::evaluate(&m,&text,tr,va,0.0,3,1);
      let ctxs:usize=(0..=order).map(|k|m.n_contexts(k)).sum();
      println!("{qn} {} orden={order} val_bpc={vb:.4} fit={fit:.1}s contextos={ctxs}", if modified {"KNmod"} else {"KN"});
      if vb<best.0 { best=(vb,format!("{qn} mod={modified} orden={order}")); }
    } } }
  println!("MEJOR(val, sin sonda): {} {:.4}", best.1, best.0);
}
