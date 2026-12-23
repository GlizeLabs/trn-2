use trn_rs::lm2::{Chain, ChainLm, Mixture};
fn main(){
  let raw=std::fs::read("data/tinyshakespeare.txt").unwrap();
  let mut alpha=raw.clone(); alpha.sort_unstable(); alpha.dedup(); let mut idx=[0u8;256]; for (i,&c) in alpha.iter().enumerate(){idx[c as usize]=i as u8;}
  let text:Vec<u8>=raw.iter().map(|&c|idx[c as usize]).collect(); let v=alpha.len(); let n=text.len();
  let (tr,va)=((n as f64*0.855) as usize,(n as f64*0.9) as usize);
  for c in [Chain::Chars(6),Chain::Words,Chain::Line,Chain::Skip] {
    let m=ChainLm::fit(c,&text[..tr],&alpha,v);
    let bpc=|a:usize,b:usize|{ let mut s=0.0; for t in a..b { let (p,_)=m.dist(&text,t,&alpha); s-=p[text[t] as usize].log2(); } s/(b-a) as f64 };
    println!("{:?}: val {:.4} test {:.4} train-muestra {:.4}", c, bpc(tr,va), bpc(va,n), bpc(100000,150000));
  }
  // mezcla chars6+words+line con pesos uniformes FIJOS (sin aprendizaje)
  let ex=vec![ChainLm::fit(Chain::Chars(6),&text[..tr],&alpha,v),ChainLm::fit(Chain::Words,&text[..tr],&alpha,v),ChainLm::fit(Chain::Line,&text[..tr],&alpha,v)];
  let mut mx=Mixture::new(ex,vec![],3000,0.02,v);
  let w0=mx.w.clone();
  println!("uniforme fijo: val {:.4} test {:.4}", mx.run(&text,tr,va,&alpha,false).0, { mx.w=w0.clone(); mx.run(&text,va,n,&alpha,false).0 });
  mx.w=w0.clone(); println!("online desde uniforme: val {:.4}", mx.run(&text,tr,va,&alpha,true).0);
  mx.w=w0.clone(); println!("online desde uniforme: test {:.4}", mx.run(&text,va,n,&alpha,true).0);
}
