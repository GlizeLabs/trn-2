// TRN-LM jerárquica en Tiny Shakespeare (misma división que bin/lm).
// 1) se ajustan las memorias con train; 2) búsqueda de estructura por val (pesos de mezcla aprendidos
//    secuencialmente sobre val: predice y luego actualiza); 3) test con pesos CONGELADOS y, aparte, online.
use trn_rs::lm2::{Chain, ChainLm, Mixture};
use std::time::Instant;
fn main(){
  let t_all=Instant::now();
  let raw=std::fs::read("data/tinyshakespeare.txt").unwrap();
  let mut alpha=raw.clone(); alpha.sort_unstable(); alpha.dedup(); let mut idx=[0u8;256]; for (i,&c) in alpha.iter().enumerate(){idx[c as usize]=i as u8;}
  let text:Vec<u8>=raw.iter().map(|&c|idx[c as usize]).collect(); let v=alpha.len(); let n=text.len();
  let frac: f64 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(1.0);
  let (tr_full,va)=((n as f64*0.855) as usize,(n as f64*0.9) as usize); let tr=(tr_full as f64*frac) as usize;
  println!("frac={frac} train=[0,{tr}) val=[{tr_full},{va}) test=[{va},{n})");
  let fit=|c:Chain|{ let t0=Instant::now(); let m=ChainLm::fit(c,&text[..tr],&alpha,v); println!("  fit {:?}: {:.1}s",c,t0.elapsed().as_secs_f64()); m };
  let others=[Chain::Words,Chain::Line,Chain::Skip];
  let mut best:(f64,String,usize,Vec<bool>,Vec<usize>,usize,f64)=(f64::INFINITY,String::new(),0,vec![],vec![],0,0.0);
  let mut fit_total=0.0;
  for k in [5usize,6,8] {
    let t0=Instant::now(); let chars=fit(Chain::Chars(k)); let oth:Vec<ChainLm>=others.iter().map(|&c|fit(c)).collect(); fit_total+=t0.elapsed().as_secs_f64();
    // estructuras candidatas: qué memorias auxiliares se usan
    for mask in [[false,false,false],[true,false,false],[true,true,false],[true,true,true]] {
      for ind in [vec![],vec![3usize],vec![2usize,4,6,10]] { for &win in &[1000usize,4000] { for &a in &[0.002,0.02] {
        if ind.is_empty() && win != 1000 { continue; }
        let mut experts:Vec<ChainLm>=vec![];
        experts.push(ChainLm::fit(Chain::Chars(k),&text[..tr],&alpha,v));
        for (i,&on) in mask.iter().enumerate(){ if on { experts.push(ChainLm::fit(others[i],&text[..tr],&alpha,v)); } }
        let mut mx=Mixture::new(experts,ind.clone(),win,a,v);
        let (vb,_)=mx.run(&text,tr_full,va,&alpha,true);
        let name=format!("chars{k} words={} line={} skip={} induccion={:?} ventana={win} α={a}",mask[0],mask[1],mask[2],ind);
        println!("val {vb:.4}  {name}");
        if vb<best.0 { best=(vb,name,k,mask.to_vec(),ind.clone(),win,a); }
      } } }
    }
    drop((chars,oth));
  }
  println!("MEJOR val {:.4}: {}", best.0, best.1);
  // modelo final: aprender pesos en val (secuencial) y evaluar test congelado y online
  let (_,_,k,mask,ind,win,a)=best.clone();
  let t0=Instant::now();
  let mut experts=vec![ChainLm::fit(Chain::Chars(k),&text[..tr],&alpha,v)];
  for (i,&on) in mask.iter().enumerate(){ if on { experts.push(ChainLm::fit(others[i],&text[..tr],&alpha,v)); } }
  let final_fit=t0.elapsed().as_secs_f64();
  let mut mx=Mixture::new(experts,ind,win,a,v);
  mx.run(&text,tr_full,va,&alpha,true);
  let online_w=mx.w.clone();
  mx.freeze_average();
  let frozen_w=mx.w.clone();
  let t1=Instant::now(); let (tb,ta)=mx.run(&text,va,n,&alpha,false); let us=t1.elapsed().as_secs_f64()*1e6/(n-va) as f64;
  println!("TEST congelado: {tb:.4} bpc, exactitud {:.1}% (ajuste final {final_fit:.1}s, inferencia {us:.0} µs/carácter)",100.0*ta);
  mx.w=online_w; let (ob,oa)=mx.run(&text,va,n,&alpha,true);
  println!("TEST online (pesos de mezcla se siguen actualizando; memorias fijas): {ob:.4} bpc, exactitud {:.1}%",100.0*oa);
  // pesos de mezcla aprendidos (informativo; no se hace ninguna selección sobre test)
  println!("pesos finales por selector (orden: chars, aux…, inducción…):");
  for (s,w) in frozen_w.iter().enumerate(){ println!("  sel{s}: {}", w.iter().map(|x|format!("{x:.3}")).collect::<Vec<_>>().join(" ")); }
  let mut r=trn_rs::rng::Rng::new(99); let prompt:Vec<u8>="ROMEO:\n".bytes().map(|c|idx[c as usize]).collect();
  mx.w=frozen_w; let s=mx.sample(&prompt,500,0.8,&alpha,&mut r);
  println!("MUESTRA:\n{}", s.iter().map(|&c|alpha[c as usize] as char).collect::<String>());
  println!("tiempo total CPU (1 hilo) incl. búsqueda: {:.0}s (ajustes en búsqueda {fit_total:.0}s)", t_all.elapsed().as_secs_f64());
}
