// Four interleaved byte-renormalized range ANS states. All probability tables
// are stored explicitly. A raw plane wins ties, including the cost of tables.
use std::convert::TryInto;
const BITS:u32=12;
const TOTAL:u32=1<<BITS;
const L:u32=1<<23;
const LANES:usize=4;
pub type Result<T> = std::result::Result<T,()>;

pub fn take<'a>(data:&mut &'a [u8],n:usize)->Result<&'a [u8]> {
    if n>data.len() {return Err(())}
    let (a,b)=data.split_at(n);
    *data=b;
    Ok(a)
}
fn word(data:&mut &[u8])->Result<u32>{
    Ok(u32::from_le_bytes(take(data,4)?.try_into().map_err(|_|())?))
}
fn frequencies(counts:&[u32],dst:&mut [u16]) {
    let n=counts.iter().map(|&a|a as u64).sum::<u64>();
    if n==0 {dst[0]=TOTAL as u16;return}
    let free=TOTAL-counts.iter().filter(|&&a|a>0).count() as u32;
    let mut sum=0u64;
    let mut before=0u64;
    for (i,&count) in counts.iter().enumerate() {
        if count==0 {continue}
        sum+=count as u64;
        let next=(sum*free as u64+n/2)/n;
        dst[i]=(1+next-before) as u16;
        before=next;
    }
}

// The decoder computes the same context IDs from already recovered planes.
// Every context can independently assign zero probability to unused symbols.
fn encode<const CONDITIONAL:bool>(plain:&[u8],ctx:&[u8],contexts:usize,
                                alphabet:usize,out:&mut Vec<u8>) {
    let mut counts=vec![0u32;contexts*alphabet];
    for (i,&v) in plain.iter().enumerate(){
        let c=if CONDITIONAL {ctx[i] as usize}else{0};
        counts[c*alphabet+v as usize]+=1;
    }
    let mut freq=vec![0u16;counts.len()];
    let mut start=vec![0u16;counts.len()];
    let pos=out.len();
    out.extend_from_slice(&[0;4]);
    if plain.len()>contexts*alphabet*2+LANES*4 {
        for head in (0..counts.len()).step_by(alphabet){
            frequencies(&counts[head..head+alphabet],&mut freq[head..head+alphabet]);
            let mut total=0;
            for index in head..head+alphabet {
                out.extend_from_slice(&freq[index].to_le_bytes());
                start[index]=total;
                total+=freq[index];
            }
        }
        let mut state=[L;LANES];
        let header=out.len();
        out.extend_from_slice(&[0;LANES*4]);
        for i in (0..plain.len()).rev(){
            let c=if CONDITIONAL {ctx[i] as usize}else{0};
            let k=c*alphabet+plain[i] as usize;
            let f=freq[k] as u32;
            let x=&mut state[i&(LANES-1)];
            let limit=((L>>BITS)<<8)*f;
            while *x>=limit {out.push(*x as u8);*x>>=8;}
            *x=(*x/f)*TOTAL+*x%f+start[k] as u32;
        }
        for (slot,v) in out[header..header+LANES*4].chunks_exact_mut(4).zip(state) {
            slot.copy_from_slice(&v.to_le_bytes());
        }
        out[header+LANES*4..].reverse();
        let payload=out.len()-pos-4;
        if payload<plain.len(){
            out[pos..pos+4].copy_from_slice(&(payload as u32).to_le_bytes());
            return
        }
        out.truncate(pos+4);
    }
    out.extend_from_slice(plain);
}
pub fn plane(plain:&[u8],out:&mut Vec<u8>){
    encode::<false>(plain,&[],1,256,out)
}
pub fn conditional(plain:&[u8],ctx:&[u8],contexts:usize,alphabet:usize,out:&mut Vec<u8>){
    encode::<true>(plain,ctx,contexts,alphabet,out)
}

fn decode<const CONDITIONAL:bool>(src:&mut &[u8],n:usize,ctx:&[u8],contexts:usize,alphabet:usize)->Result<Vec<u8>> {
    let bytes=word(src)? as usize;
    if bytes==0 {
        let raw=take(src,n)?;
        if alphabet<256 && raw.iter().any(|&x|x as usize>=alphabet){return Err(())}
        return Ok(raw.to_vec())
    }
    if bytes>=n {return Err(())}
    let mut p=take(src,bytes)?;
    // Store symbol, cumulative start and (frequency - 1) in one 32-bit entry.
    let mut lut=vec![0u32;contexts*TOTAL as usize];
    for c in 0..contexts {
        let mut start=0u32;
        let table=&mut lut[c*TOTAL as usize..(c+1)*TOTAL as usize];
        for symbol in 0..alphabet {
            let b=take(&mut p,2)?;
            let f=u16::from_le_bytes([b[0],b[1]]) as u32;
            if start+f>TOTAL{return Err(())}
            if f>0 {
                table[start as usize..(start+f) as usize].fill(((f-1)<<20)|(start<<8)|symbol as u32);
                start+=f;
            }
        }
        if start!=TOTAL{return Err(())}
    }
    let mut state=[0u32;LANES];
    for x in state.iter_mut(){
        *x=word(&mut p)?;
        if !(L..L*256).contains(x){return Err(())}
    }
    let mut plain=vec![0u8;n];
    for (i,v) in plain.iter_mut().enumerate(){
        let c=if CONDITIONAL {ctx[i] as usize}else{0};
        let x=&mut state[i&(LANES-1)];
        let offset=*x&(TOTAL-1);
        let t=lut[(c<<BITS)+offset as usize];
        *v=t as u8;
        *x=((t>>20)+1)*(*x>>BITS)+offset-((t>>8)&(TOTAL-1));
        while *x<L {
            let (&b,tail)=p.split_first().ok_or(())?;
            p=tail;
            *x=(*x<<8)|b as u32;
        }
    }
    if !p.is_empty() || state!=[L;LANES]{return Err(())}
    Ok(plain)
}
pub fn read(src:&mut &[u8],n:usize)->Result<Vec<u8>>{
    decode::<false>(src,n,&[],1,256)
}
pub fn read_conditional(src:&mut &[u8],n:usize,ctx:&[u8],contexts:usize,alphabet:usize)->Result<Vec<u8>>{
    if ctx.len()!=n || ctx.iter().any(|&x|x as usize>=contexts){return Err(())}
    decode::<true>(src,n,ctx,contexts,alphabet)
}
