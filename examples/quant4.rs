// ¿Entrenar la TRN-v5 con contadores de 4 bits? Exacto (32b) vs saturante 4b vs Morris 4b (y 2b como estrés).
use trn_rs::{tasks::*, trn::*, sdr::Space, ag::IGNORE, transformer::Ex};
fn acc(m:&GrooveModel, d:&[Ex], r:Read)->f64{ let (mut ok,mut n)=(0,0);
  for e in d { let p=m.predict_read(&e.x,r); for (a,b) in p.iter().zip(&e.y){ if *b!=IGNORE { n+=1; ok+=(a==b) as usize; } } } ok as f64/n as f64 }
fn main(){
  let e=Enc::new();
  let cases:Vec<(Task,Enc)>=vec![ (senti_task(2048,1000*2+2048),Enc{rpos:true,ngram:3,ngram_anchor:true,..e}), (seq_task("sort",8,10,2048,2000+2048),Enc{pos:true,..e}),
    (seq_task("copy",8,10,32,1032),Enc{pos:true,..e}), (seq_task("copy",8,10,128,1128),Enc{pos:true,..e}),
    (senti_task(512,1512),Enc{rpos:true,ngram:3,ngram_anchor:true,..e}), (senti_task(2048,1000*1+2048),Enc{rpos:true,ngram:3,ngram_anchor:true,..e}),
    (recall_task(4,16,16,512,1512),Enc{pos:true,rpos:true,induct:true,..e}), (recall_task(4,16,16,8192,1000+8192),Enc{pos:true,rpos:true,induct:true,..e}),
    (seq_task("sort",8,10,2048,1000+2048),Enc{pos:true,..e}) ];
  for (t,enc) in &cases { let mut row=vec![];
    for (qn,q) in [("32b",Quant::Exact),("h(7,b4)",Quant::Hybrid{bits:4,lin:7,shift:2}),("h(7,b2)",Quant::Hybrid{bits:4,lin:7,shift:1}),("h(5,b2)",Quant::Hybrid{bits:4,lin:5,shift:1}),("h(3,b2)",Quant::Hybrid{bits:4,lin:3,shift:1})] {
      let m=GrooveModel::fit_q(Space::new(64,256),*enc,t.n_out,t.classes,1.0,&t.train,7,q);
      let r=Read::all().into_iter().max_by(|a,b| acc(&m,&t.val,*a).partial_cmp(&acc(&m,&t.val,*b)).unwrap()).unwrap();
      let bits = match q { Quant::Exact=>32, Quant::Saturating(b)|Quant::Morris(b)|Quant::Hybrid{bits:b,..}=>b as usize };
      row.push(format!("{qn}={:.1}% ({:.0} KB)", 100.0*acc(&m,&t.test,r), (m.nnz()*bits) as f64/8.0/1024.0)); }
    println!("{:26} N={:5} {}", t.name, t.train.len(), row.join("  ")); }
}
