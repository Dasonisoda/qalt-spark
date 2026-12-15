use std::{env,io::{Write,BufWriter},fs::File,path::Path,ffi::{CString,CStr,c_char,c_void},ptr::NonNull,time::Instant};
#[repr(C)]
#[derive(Default,Copy,Clone)]
struct Report {
    ids:[i32;6], weights:[f32;6], vram:u32, ram:u32, reads:u32, evicted:u32,
    bytes:u64, uploads:u64, ms:f64,
}
const _: ()=assert!(std::mem::size_of::<Report>()==88);
#[link(name="v5090_core")]
unsafe extern "C" {
    fn decoder_open_ctx(path:*const c_char,pack:*const c_char,mb:u32,trace:*const c_char,ctx:i32)->*mut c_void;
    fn decoder_prepare_prefix(ptr:*mut c_void,ids:*const i32,n:i32)->i32;
    fn decoder_finish_turn(ptr:*mut c_void)->i32;
    fn decoder_prefill(ptr:*mut c_void,ids:*const i32,n:i32,logits:*mut f32,reports:*mut Report,stats:*mut u64)->i32;
    fn decoder_step(ptr:*mut c_void,id:i32,predict:i32,layers:*mut Report)->i32;
    fn decoder_window(ptr:*mut c_void,ids:*const i32,count:i32,predict:i32,output:*mut i32,stats:*mut Report,reuse:*mut u64)->i32;
    fn decoder_reset(ptr:*mut c_void)->i32;
    fn decoder_self(ptr:*mut c_void,last:i32,n:i32,layers:i32,cutoff:f32,ids:*mut i32,conf:*mut f32,hits:*mut i32)->i32;
    fn decoder_capacity(ptr:*const c_void)->i32;
    fn decoder_draft(ptr:*mut c_void,last:i32,n:i32,ids:*mut i32,conf:*mut f32,bytes:*mut u64)->i32;
    fn decoder_eagle(ptr:*mut c_void,last:i32,n:i32,cutoff:f32,ids:*mut i32,conf:*mut f32)->i32;
    fn decoder_close(ptr:*mut c_void);
    fn twin_error()->*const c_char;
}
fn error()->String {
    // The error belongs to the caller's thread until the next DLL call.
    unsafe{CStr::from_ptr(twin_error())}.to_string_lossy().into_owned()
}
struct Model(NonNull<c_void>,usize);
impl Drop for Model {
    fn drop(&mut self){unsafe{decoder_close(self.0.as_ptr())}}
}
impl Model {
    fn new(cache:u32,trace:&str)->Result<Self,String>{
        let capture=CString::new(trace).map_err(|e|e.to_string())?;
        // The file paths are consumed before open returns.
        let dir=env::var("TC_MODEL_DIR").map_err(|_|"missing TC_MODEL_DIR; use the configured launcher")?;
        let aux=CString::new(env::var("TC_AUX_DIR").unwrap_or_else(|_|dir.clone())).map_err(|e|e.to_string())?;
        let root=CString::new(dir).map_err(|e|e.to_string())?;
        let ctx=setting("TC_CTX",65536).map_err(|e|e.to_string())?;
        if !(1..=65536).contains(&ctx){return Err("invalid context".into())}
        let ptr=unsafe{decoder_open_ctx(root.as_ptr(),aux.as_ptr(),cache,capture.as_ptr(),ctx as i32)};
        NonNull::new(ptr).map(|p|Self(p,ctx)).ok_or_else(error)
    }
    fn verify(&mut self, ids:&[i32],predict:bool,layer:bool)->Result<Window,String>{
        if ids.is_empty()||(!layer&&ids.len()>8)||ids.len()>self.1{return Err("invalid window".into());}
        let mut w=Window{reports:vec![[Report::default();40];ids.len()],reuse:[0;3],output:[-2;8],kept:1};
        // A synchronous call borrows up to eight positions and fills 40 contiguous
        // reports per position. The native side advances by the returned prefix.
        if layer {
            w.output[0]=unsafe{decoder_prefill(self.0.as_ptr(),ids.as_ptr(),ids.len() as i32,
                std::ptr::null_mut(),w.reports.as_mut_ptr().cast(),w.reuse.as_mut_ptr())};
            if w.output[0]<0{return Err(error())}
            w.kept=ids.len();
        }else if ids.len()==1 {
            w.output[0]=unsafe{decoder_step(self.0.as_ptr(),ids[0],predict as i32,w.reports[0].as_mut_ptr())};
            if w.output[0]==-1 {return Err(error())}
        }else{
            let n=unsafe{decoder_window(self.0.as_ptr(),ids.as_ptr(),ids.len() as i32,predict as i32,
                w.output.as_mut_ptr(),w.reports.as_mut_ptr().cast(),w.reuse.as_mut_ptr())};
            if n<1{return Err(error())}
            w.kept=n as usize;
            if w.kept>ids.len()||(!predict&&w.kept!=ids.len())||w.reuse[0]+w.reuse[1]>240*ids.len() as u64{
                return Err("bad window accounting".into());
            }
            if predict&&w.output[..w.kept-1]!=ids[1..w.kept]{return Err("draft prefix mismatch".into())}
        }
        for &id in &w.output[..if layer{1}else{w.kept}] {
            if predict&&!(0..129280).contains(&id){return Err("invalid output ID".into())}
        }
        let mut active=0;
        let min_k=setting("TC_DYN_K",6).map_err(|e|e.to_string())?;
        for reports in &w.reports[..ids.len()] {
            for r in reports {
                for (i,v) in r.ids.iter().enumerate(){
                    if !(0..384).contains(v)||r.ids[..i].contains(v){return Err("invalid route".into())}
                }
                let k=if min_k==6{6}else{r.weights.iter().filter(|&&x|x>0.).count()};
                active+=k;
                if k<min_k||r.vram+r.ram+r.reads!=4+3*k as u32||r.weights.iter().any(|v|!v.is_finite()||*v<0.)||
                    (r.weights.iter().sum::<f32>()-1.5).abs()>1e-5{return Err("bad expert report".into())}
            }
        }
        if ids.len()>1&&w.reuse[0]+w.reuse[1]!=active as u64{return Err("bad active union".into())}
        Ok(w)
    }
}
struct Window {reports:Vec<[Report;40]>,output:[i32;8],reuse:[u64;3],kept:usize}
// Propose only from an earlier occurrence of the *current request's* suffix.
// Ambiguous short matches abstain. No cross-session predictions or saved answers.
fn propose(history:&[i32],limit:usize,min_match:usize)->Vec<i32>{
    let n=history.len();
    if limit==0||n<=min_match{return vec![]}
    for width in (min_match..=16.min(n-1)).rev(){
        let suffix=&history[n-width..];
        let mut matches=(0..n-width).rev().filter(|&i|&history[i..i+width]==suffix);
        if let Some(i)=matches.next(){
            let start=i+width;
            if width<4&&matches.any(|j|history[j+width]!=history[start]){return vec![]}
            let cap=if width>=4{limit}else{1};
            return history[start..].iter().copied().take(cap).take_while(|&v|v>1&&v<128800).collect()
        }
    }
    vec![]
}
fn setting(key:&str,default:usize)->Result<usize,Box<dyn std::error::Error>>{
    Ok(match env::var(key){Ok(s)=>s.parse()?,Err(_)=>default})
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let mut args=env::args().skip(1);
    let mode=args.next().ok_or("need output length or --session")?;
    let cache:u32=args.next().ok_or("need cache size")?.parse()?;
    if mode=="--session"{
        use std::io::BufRead;
        let start=Instant::now();
        let mut model=Model::new(cache,"")?;
        let load=start.elapsed().as_secs_f64();
        for (index,line) in std::io::stdin().lock().lines().enumerate(){
            let line=line?;
            let mut fields=line.splitn(3,'\t');
            let max=fields.next().ok_or("missing limit")?.parse()?;
            let trace=fields.next().ok_or("missing trace")?.to_string();
            let input=fields.next().ok_or("missing tokens")?.split_whitespace().map(str::parse).collect::<Result<Vec<_>,_>>()?;
            if index>0&&env::var_os("TC_PREFIX").is_none()&&unsafe{decoder_reset(model.0.as_ptr())}!=0{return Err(error().into())}
            eprintln!("@request {index}");
            generate(&mut model,cache,if index==0{load}else{0.},max,trace,input)?;
            println!("@done");
            std::io::stdout().flush()?;
        }
        return Ok(());
    }
    let max=mode.parse()?;
    let trace=args.next().ok_or("missing trace parameter")?;
    let input=if env::var_os("TC_STDIN_IDS").is_some(){
        let mut line=String::new();
        std::io::stdin().read_line(&mut line)?;
        line.split_whitespace().map(str::parse).collect::<Result<Vec<_>,_>>()?
    }else{args.map(|v|v.parse::<i32>()).collect::<Result<Vec<_>,_>>()?};
    let start=Instant::now();
    let mut model=Model::new(cache,&trace)?;
    generate(&mut model,cache,start.elapsed().as_secs_f64(),max,trace,input)
}
fn generate(model:&mut Model,cache:u32,load:f64,max:usize,trace:String,input:Vec<i32>)->Result<(),Box<dyn std::error::Error>>{
    let self_k=setting("TC_SELF",0)?;
    let depth=setting("TC_SELF_LAYERS",40)?;
    let threshold:f32=env::var("TC_SELF_THRESHOLD").unwrap_or_else(|_|"0.65".into()).parse()?;
    let lookup_enabled=env::var_os("TC_NO_LOOKUP").is_none();
    let eagle=env::var_os("TC_EAGLE").is_some();
    let spark=env::var_os("TC_MTP").is_some();
    let mtp=spark||eagle;
    let two=env::var_os("TC_SPARK_TWO").is_some();
    let decay=setting("TC_CONF_DECAY",0)? as f32/100.;
    let cutoff=setting("TC_CONF",55)? as f32/100.;
    let draft=setting("TC_DRAFT",0)?;
    let combined=env::var_os("TC_COMBINED").is_some();
    let min_match=setting("TC_MIN_MATCH",3)?;
    let prefill=setting("TC_PREFILL",3)?;
    if input.is_empty()||max==0||max>model.1||input.len()+max>model.1||input.iter().any(|v|!(0..129280).contains(v))
        ||(eagle&&(spark||two||!(1..=4).contains(&draft)||cutoff>1.||decay!=0.))
        ||self_k>7||!(1..=40).contains(&depth)||!(0.0..=1.0).contains(&threshold)
        ||(self_k>0&&(draft>0||mtp))||draft>5||!(1..=8).contains(&prefill)||!(1..=16).contains(&min_match){
        return Err("invalid settings or context overflow".into())
    }
    let log=|name:&str|->std::io::Result<Option<BufWriter<File>>>{
        if trace.is_empty(){Ok(None)}else{Ok(Some(BufWriter::new(File::create_new(Path::new(&trace).join(name))?)))}
    };
    let dynamic=setting("TC_DYN_K",6)?<6;
    let mut active=0usize;
    let mut evaluated=0usize;
    let mut weights=if dynamic{log("weights.csv")?}else{None};
    let mut routes=log("routes.csv")?;
    let mut windows=log("windows.csv")?;
    if let Some(f)=&mut windows{writeln!(f,"position,width,kept,predict,unique,reused,shared_weight_bytes,file_bytes,upload_bytes")?;}
    let capacity=unsafe{decoder_capacity(model.0.as_ptr())};
    if !(1..=8).contains(&capacity){return Err("invalid native capacity".into())}
    if prefill>capacity as usize{
        eprintln!("requested_prefill={prefill} limited_by_cache={capacity}");
    }
    let prefill=prefill.min(capacity as usize);
    let draft=draft.max(self_k).min(capacity as usize-1);
    eprintln!("5090v24 CUDA kv=fp8_e4m3 longkv=nvfp4 dspark={spark} eagle={eagle} cutoff={cutoff} load_s={load:.3} input={} requested_gpu_mib={cache} requested_host_mib={} draft={draft} min_match={min_match} prefill={prefill}",input.len(),setting("TC_RAM_MIB",0)?);
    let begin=Instant::now();
    let mut first=None;
    let mut history=input.clone();
    let prefix=env::var_os("TC_PREFIX").is_some();
    let skipped=if prefix{
        let n=unsafe{decoder_prepare_prefix(model.0.as_ptr(),input.as_ptr(),input.len() as i32)};
        if n<0||n as usize>=input.len(){return Err(error().into())}
        n as usize
    }else{0};
    let mut pos=skipped;
    let mut count=0;
    let mut elapsed=0.;
    let(mut read,mut up,mut accepted,mut proposed,mut rolls)=(0u64,0u64,0usize,0usize,0usize);
    let(mut reuse_in,mut reuse_out,mut coalesced,mut calls)=(0u64,0u64,0u64,0usize);
    let mut steps=0;
    let mut width_ms=[0f64;9];
    let mut width_calls=[0usize;9];
    let mut width_kept=[0usize;9];
    let mut mtp_bytes=0u64;
    let mut mtp_time=0.;
    let mut extra_passes=0;
    let mut draft_steps=0usize;
    let mut mtp_trace=if mtp{log(if eagle{"eagle.csv"}else{"dspark.csv"})?}else{None};
    if let Some(f)=&mut mtp_trace{writeln!(f,"pos,n,included,accepted,id0,id1,id2,id3,id4,id5,id6,conf0,conf1,conf2,conf3,conf4,conf5,conf6,ms,bytes,lookup")?;}
    let mut spec_log=if self_k>0{log("self.csv")?}else{None};
    if let Some(f)=&mut spec_log{writeln!(f,"position,steps,proposed,accepted,lookup,hits,ms,ids,probabilities")?;}
    let(mut attempts,mut cached,mut lookups,mut spec_ms)=(0usize,0usize,0usize,0f64);
    while count<max {
        let layer=count==0 && env::var_os("TC_LAYER_PREFILL").is_some()
            && (input.len()-pos>=setting("TC_LAYER_PREFILL",16)? || env::var_os("TC_PREFILL_ZERO_SSD").is_some());
        let predict=layer||pos+1>=input.len();
        let mut ids=vec![history[pos]];
        let mut guesses=[-1;7];
        let mut conf=[0f32;7];
        let mut bytes=0u64;
        let mut ms=0.;
        let mut n=draft.min(max-count-1);
        if eagle{n=n.min(1024usize.saturating_sub(pos));}
        if two&&n==4&&capacity>=7&&max-count>=7{
            n=(capacity as usize-1).min(max-count-1);
        }
        let mut lookup=0;
        let mut tried=0usize;
        let mut hits=[0i32;7];
        let mut prob=[0f32;7];
        if count>0&&self_k>0&&n>0{
            if lookup_enabled{ids.extend(propose(&history,n,min_match));}
            lookup=ids.len()-1;
            lookups+=lookup;
            if lookup==0{
                let mut tokens=[0i32;7];
                let start=Instant::now();
                let got=unsafe{decoder_self(model.0.as_ptr(),history[pos],n as i32,depth as i32,threshold,
                    tokens.as_mut_ptr(),prob.as_mut_ptr(),hits.as_mut_ptr())};
                ms=start.elapsed().as_secs_f64()*1000.;
                if got<1||got>n as i32{return Err(error().into())}
                tried=got as usize;attempts+=tried;spec_ms+=ms;
                for k in 0..tried{
                    if !(0..129280).contains(&tokens[k])||!(0.0..=1.0).contains(&prob[k])||
                        !(0..=(6*depth) as i32).contains(&hits[k]){return Err("bad self proposal".into())}
                    cached+=hits[k] as usize;
                    if prob[k]<threshold{break}
                    ids.push(tokens[k]);
                }
            }
        }else if count>0&&mtp&&n>0 {
            let start=Instant::now();
            let got=unsafe{if eagle{
                decoder_eagle(model.0.as_ptr(),history[pos],n as i32,cutoff,guesses.as_mut_ptr(),conf.as_mut_ptr())
            }else{
                decoder_draft(model.0.as_ptr(),history[pos],n as i32,guesses.as_mut_ptr(),conf.as_mut_ptr(),&mut bytes)
            }};
            if got<1||got>n as i32||(!eagle&&got!=n as i32&&!(n>5&&got==4)){return Err(error().into())}
            n=got as usize;
            draft_steps+=n;
            if n>5{extra_passes+=1;}
            for j in 0..n{
                if !(0..129280).contains(&guesses[j])||!conf[j].is_finite(){return Err("bad MTP draft".into())}
                if conf[j]<(cutoff-decay*j as f32).max(0.){break}
                ids.push(guesses[j]);
                if guesses[j]==1{break}
            }
            let limit=if eagle{draft.min(max-count-1)}else{n};
            if combined&&ids.len()<=limit&&ids.last()!=Some(&1){
                // Only use a long suffix from this request.
                let mut prefix=history.clone();
                prefix.extend_from_slice(&ids[1..]);
                let extra=propose(&prefix,limit+1-ids.len(),min_match.max(5));
                for token in extra{
                    let j=ids.len()-1;
                    guesses[j]=token;conf[j]=0.;
                    ids.push(token);lookup+=1;
                }
            }
            ms=start.elapsed().as_secs_f64()*1000.;
            mtp_time+=ms;mtp_bytes+=bytes;steps+=1;
        }else if count>0{
            ids.extend(propose(&history,n,min_match));
        }else if !predict&&pos>0{
            let stop=(pos+prefill).min(input.len()-1);
            ids.extend_from_slice(&input[pos+1..stop]);
        }
        let verify_start=Instant::now();
        if layer{ids.extend_from_slice(&input[pos+1..]);}
        let w=model.verify(&ids,predict,layer)?;
        if count>0{
            width_ms[ids.len()]+=verify_start.elapsed().as_secs_f64()*1000.;
            width_calls[ids.len()]+=1;
            width_kept[ids.len()]+=w.kept;
            if let Some(f)=&mut spec_log{
                let tokens=ids[1..].iter().map(i32::to_string).collect::<Vec<_>>().join(" ");
                let probabilities=prob[..tried].iter().map(f32::to_string).collect::<Vec<_>>().join(" ");
                writeln!(f,"{pos},{tried},{},{},{lookup},{},{ms:.5},{tokens},{probabilities}",
                    ids.len()-1,w.kept-1,hits.iter().sum::<i32>())?;
            }
        }
        if count>0&&mtp&&n>0{
            if let Some(f)=&mut mtp_trace{
                write!(f,"{pos},{n},{},{}",ids.len()-1,w.kept-1)?;
                for id in guesses{write!(f,",{id}")?;}
                for c in conf{write!(f,",{c}")?;}
                writeln!(f,",{ms:.3},{bytes},{lookup}")?;
            }
        }
        let mut fbytes=0;let mut ubytes=0;
        for (k,layers) in w.reports[..ids.len()].iter().enumerate(){
            for (l,r) in layers.iter().enumerate(){
                fbytes+=r.bytes;ubytes+=r.uploads;
                if count>0{
                    active+=if dynamic{r.weights.iter().filter(|&&v|v>0.).count()}else{6};
                    evaluated+=1;
                }
                if let Some(f)=&mut weights{
                    let [a,b,c,d,e,g]=r.weights;
                    writeln!(f,"{pos},{k},{l},{a},{b},{c},{d},{e},{g}")?;
                }
                if k<w.kept{
                    if let Some(f)=&mut routes {
                        writeln!(f,"{},{},{l},{},{},{},{},{},{},{},{},{},{}",pos+k,ids[k],r.ids[0],r.ids[1],r.ids[2],
                            r.ids[3],r.ids[4],r.ids[5],r.vram,r.ram,r.bytes,r.uploads)?;
                    }
                }
            }
        }
        if let Some(f)=&mut windows{
            writeln!(f,"{pos},{},{},{},{},{},{},{fbytes},{ubytes}",ids.len(),w.kept,if layer{2}else{predict as u8},w.reuse[0],w.reuse[1],w.reuse[2])?;
        }
        if count>0{
            calls+=1;accepted+=w.kept-1;proposed+=ids.len()-1;rolls+=usize::from(w.kept<ids.len());
            read+=fbytes;up+=ubytes;reuse_out+=w.reuse[1];coalesced+=w.reuse[2];
        }else{reuse_in+=w.reuse[1];}
        pos+=w.kept;
        if predict{
            let now=Instant::now();
            let initial=first.get_or_insert(now);
            elapsed=now.duration_since(*initial).as_secs_f64();
            if layer{eprintln!("layer_tokens={} unique_experts={} prefill_file_bytes={fbytes} prefill_h2d_bytes={ubytes}",ids.len(),w.reuse[0]);}
            for &v in &w.output[..if layer{1}else{w.kept}]{
                history.push(v);count+=1;println!("{v}");
            }
            std::io::stdout().flush()?;
            if history.last()==Some(&1){break}
        }
    }
    if prefix{
        // The last sampled token is not an input to the last decode step.
        model.verify(&history[pos..pos+1],false,false)?;
        if unsafe{decoder_finish_turn(model.0.as_ptr())}!=history.len() as i32{return Err(error().into())}
    }
    if let Some(f)=&mut weights{f.flush()?}
    eprintln!("k_eff={:.6} evaluated_layers={evaluated}",active as f64/evaluated.max(1) as f64);
    if let Some(f)=&mut routes{f.flush()?}
    if let Some(f)=&mut windows{f.flush()?}
    let rate=if elapsed>0.{(count-1) as f64/elapsed}else{0.};
    let ttft=first.unwrap().duration_since(begin).as_secs_f64();
    if let Some(f)=&mut mtp_trace{f.flush()?}
    if let Some(f)=&mut spec_log{f.flush()?;}
    if self_k>0{eprintln!("self_k={self_k} self_layers={depth} self_threshold={threshold} self_steps={attempts} self_ms={spec_ms:.4} self_hits={cached} lookup_tokens={lookups}");}
    for i in 1..=8{
        if width_calls[i]>0{
            eprintln!("verify_b{i}_calls={} verify_b{i}_ms={:.4} verify_b{i}_kept={}",width_calls[i],width_ms[i],width_kept[i]);
        }
    }
    if spark{eprintln!("dspark_steps={steps} extra_passes={extra_passes} mx_fp4_h2d_bytes={mtp_bytes} dspark_ms={mtp_time:.2}");}
    if eagle{eprintln!("eagle_calls={steps} eagle_steps={draft_steps} eagle_ms={mtp_time:.4} eagle_ms_per_call={:.4} eagle_ms_per_step={:.4}",mtp_time/steps.max(1) as f64,mtp_time/draft_steps.max(1) as f64);}
    eprintln!("cached_tokens={skipped} prefill_tok_s={:.4} rounds={calls} proposed={proposed} accepted={accepted} rollbacks={rolls} prefill_reuse={reuse_in} decode_reuse={reuse_out} shared_weight_bytes={coalesced}",(input.len()-skipped) as f64/ttft);
    eprintln!("ttft_s={ttft:.4} tokens={count} decode_s={elapsed:.4} tok_s={rate:.4} eos={} ffn_file_bytes={read} ffn_h2d_bytes={up}",history.last()==Some(&1));
    Ok(())
}
