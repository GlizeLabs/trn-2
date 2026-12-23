// TRN-LM jerárquica (mejor estructura elegida por val en lmmix) con cuentas de 32 vs 4 bits.
use trn_rs::{lm2::{Chain, ChainLm, Mixture}, trn::Quant};
fn main(){
  let raw=std::fs::read("data/tinyshakespeare.txt").unwrap();
  let mut alpha=raw.clone(); alpha.sort_unstable(); alpha.dedup(); let mut idx=[0u8;256]; for (i,&c) in alpha.iter().enumerate(){idx[c as usize]=i as u8;}
  let text:Vec<u8>=raw.iter().map(|&c|idx[c as usize]).collect(); let v=alpha.len(); let n=text.len();
  let (tr,va)=((n as f64*0.855) as usize,(n as f64*0.9) as usize);
  for (name,q) in [("32 bits",Quant::Exact),("saturante 4b",Quant::Saturating(4)),("híbrido 4b",Quant::Hybrid{bits:4,lin:5,shift:1})] {
    let ex:Vec<ChainLm>=[Chain::Chars(8),Chain::Words,Chain::Line].iter().map(|&c|ChainLm::fit_q(c,&text[..tr],&alpha,v,q)).collect();
    let entries:usize=ex.iter().map(|e|e.n_entries()).sum();
    let mut mx=Mixture::new(ex,vec![2,4,6,10],4000,0.02,v);
    let (vb,_)=mx.run(&text,tr,va,&alpha,true); mx.freeze_average();
    let (tb,ta)=mx.run(&text,va,n,&alpha,false);
    let bits = if q==Quant::Exact {32.0} else {4.0};
    println!("{name}: val {vb:.4} | TEST {tb:.4} bpc, exactitud {:.1}% | {} cuentas → {:.1} MB de contadores", 100.0*ta, entries, entries as f64*bits/8.0/1e6);
  }
}
