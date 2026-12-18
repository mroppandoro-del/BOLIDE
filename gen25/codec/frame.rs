//! Bounded, bitwise reversible transforms on the original GGUF bytes.
mod coder;
use coder::{plane,conditional,read,read_conditional,Result};
const LIMIT:usize=8<<20;
fn size(kind:u8)->usize {
    match kind {1|2=>66,3=>144,4=>34,5=>2,6=>18,7=>84,8=>176,9=>210,_=>1}
}

fn iq_context(scales:&[u8],conditional_mode:bool)->Vec<u8>{
    let mut v=Vec::with_capacity(scales.len()*8);
    for &pair in scales {
        for s in [pair&15,pair>>4]{
            v.extend_from_slice(&[if conditional_mode{s}else{0};4]);
        }
    }
    v
}
fn iq_encode(raw:&[u8],conditional_mode:bool,out:&mut Vec<u8>) {
    let count=raw.len()/66;
    let mut hi=Vec::with_capacity(count);
    let mut lo=Vec::with_capacity(count);
    let mut scales=Vec::with_capacity(count*4);
    let mut codes=Vec::with_capacity(count*32);
    for block in raw.chunks_exact(66) {
        lo.push(block[0]);
        hi.push(block[1]);
        for pair in block[2..].chunks_exact(16) {
            codes.extend_from_slice(&pair[..4]);
            codes.extend_from_slice(&pair[8..12]);
            let a=u32::from_le_bytes(pair[4..8].try_into().unwrap()) as u64;
            let b=u32::from_le_bytes(pair[12..].try_into().unwrap()) as u64;
            scales.push(((a>>28)|((b>>28)<<4)) as u8);
            // Exactly 56 sign bits per pair. Do not entropy-code noise.
            let signs=(a&0xfffffff)|((b&0xfffffff)<<28);
            out.extend_from_slice(&signs.to_le_bytes()[..7]);
        }
    }
    plane(&lo,out);
    plane(&hi,out);
    plane(&scales,out);
    if conditional_mode {
        conditional(&codes,&iq_context(&scales,true),16,256,out);
    } else {plane(&codes,out)}
}
fn iq_decode(p:&mut &[u8],conditional_mode:bool,out:&mut [u8])->Result<()> {
    let count=out.len()/66;
    let signs=coder::take(p,count*28)?;
    let lo=read(p,count)?;
    let hi=read(p,count)?;
    let scales=read(p,count*4)?;
    let codes=if conditional_mode{
        read_conditional(p,count*32,&iq_context(&scales,true),16,256)?
    }else{read(p,count*32)?};
    for (i,block) in out.chunks_exact_mut(66).enumerate(){
        block[0]=lo[i];block[1]=hi[i];
        for (k,pair) in block[2..].chunks_exact_mut(16).enumerate() {
            let j=i*4+k;
            let mut s=[0u8;8];
            s[..7].copy_from_slice(&signs[j*7..j*7+7]);
            let mask=u64::from_le_bytes(s);
            let fine=scales[j] as u32;
            let a=(mask as u32&0xfffffff)|(fine<<28);
            let b=(mask>>28) as u32|((fine>>4)<<28);
            pair[..4].copy_from_slice(&codes[j*8..j*8+4]);
            pair[8..12].copy_from_slice(&codes[j*8+4..j*8+8]);
            pair[4..8].copy_from_slice(&a.to_le_bytes());
            pair[12..].copy_from_slice(&b.to_le_bytes());
        }
    }
    Ok(())
}

// Reproduce the scale ratio with integers, independent of native FP rounding.
fn half_units(x:&[u8])->u64{
    let v=u16::from_le_bytes([x[0],x[1]]) as u64;
    let e=(v>>10)&31;
    if e==0{v&1023}else{(1024+(v&1023))<<(e-1)}
}
fn q4_context(header:&[u8])->Vec<u8> {
    let mut ctx=Vec::with_capacity(header.len()*16);
    for b in header.chunks_exact(16){
        let d=half_units(b);
        let m=half_units(&b[2..]);
        let s=&b[4..];
        for j in 0..8 {
            let (a,z)=if j<4{(s[j]&63,s[j+4]&63)}else{
                ((s[j+4]&15)|((s[j-4]>>6)<<4),(s[j+4]>>4)|((s[j]>>6)<<4))
            };
            let den=d*a as u64;
            let zero=if den>0{(m*z as u64+den/2)/den}else{0};
            ctx.extend_from_slice(&[zero.saturating_sub(4).min(7) as u8;32]);
        }
    }
    ctx
}
fn q4_encode(raw:&[u8],out:&mut Vec<u8>){
    let count=raw.len()/144;
    let mut headers=Vec::with_capacity(count*16);
    let mut q=Vec::with_capacity(count*256);
    for block in raw.chunks_exact(144){
        headers.extend_from_slice(&block[..16]);
        for pairs in block[16..].chunks_exact(32){
            q.extend(pairs.iter().map(|x|x&15));
            q.extend(pairs.iter().map(|x|x>>4));
        }
    }
    for i in 0..16 {
        let h:Vec<u8>=headers.iter().skip(i).step_by(16).copied().collect();
        plane(&h,out);
    }
    conditional(&q,&q4_context(&headers),8,16,out);
}
fn q4_decode(p:&mut &[u8],out:&mut [u8])->Result<()>{
    let count=out.len()/144;
    let mut headers=vec![0;count*16];
    for i in 0..16{
        let h=read(p,count)?;
        for (j,&v) in h.iter().enumerate(){headers[16*j+i]=v}
    }
    let q=read_conditional(p,count*256,&q4_context(&headers),8,16)?;
    for (i,block) in out.chunks_exact_mut(144).enumerate(){
        block[..16].copy_from_slice(&headers[i*16..i*16+16]);
        for (j,pairs) in block[16..].chunks_exact_mut(32).enumerate(){
            let start=i*256+j*64;
            for k in 0..32 {pairs[k]=q[start+k]|(q[start+k+32]<<4)}
        }
    }
    Ok(())
}
fn sections(kind:u8)->&'static [usize]{
    match kind{
        4=>&[1,1,32],6=>&[1,1,16],7=>&[16,64,1,1,1,1],
        8=>&[1,1,1,1,12,32,128],9=>&[128,64,16,1,1],_=>&[1]
    }
}
fn pack(kind:u8,raw:&[u8])->Vec<u8> {
    let mut out=Vec::with_capacity(raw.len()+1024);
    let width=size(kind);
    match kind{
        1|2=>iq_encode(raw,kind==1,&mut out),
        3=>q4_encode(raw,&mut out),
        5=>{
            let mut exp=Vec::with_capacity(raw.len()/2);
            let mut frac=Vec::with_capacity(raw.len()/2);
            for b in raw.chunks_exact(2){
                exp.push((b[1]<<1)|(b[0]>>7));
                frac.push((b[1]&128)|(b[0]&127));
            }
            plane(&exp,&mut out);
            plane(&frac,&mut out);
        }
        _=>{
            let mut off=0;
            for &len in sections(kind) {
                let mut tmp=Vec::with_capacity(raw.len()/width*len);
                for block in raw.chunks_exact(width){tmp.extend_from_slice(&block[off..off+len]);}
                plane(&tmp,&mut out);
                off+=len;
            }
        }
    }
    out
}
fn unpack(kind:u8,src:&[u8],out:&mut [u8])->Result<()>{
    let width=size(kind);
    let mut p=src;
    match kind{
        1|2=>iq_decode(&mut p,kind==1,out)?,
        3=>q4_decode(&mut p,out)?,
        5=>{
            let exp=read(&mut p,out.len()/2)?;
            let frac=read(&mut p,out.len()/2)?;
            for (i,b) in out.chunks_exact_mut(2).enumerate(){
                b[0]=(exp[i]<<7)|(frac[i]&127);
                b[1]=(exp[i]>>1)|(frac[i]&128);
            }
        }
        _=>{
            let mut off=0;
            for &len in sections(kind){
                let tmp=read(&mut p,out.len()/width*len)?;
                for (i,block) in out.chunks_exact_mut(width).enumerate(){
                    block[off..off+len].copy_from_slice(&tmp[i*len..i*len+len]);
                }
                off+=len;
            }
        }
    }
    if !p.is_empty(){return Err(())}
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn b_encode(kind:u8,p:*const u8,n:usize,out:*mut u8,cap:usize)->isize{
    if p.is_null()||out.is_null()||kind>9||n==0||n>LIMIT||n%size(kind)!=0||cap<n{return -1}
    let bytes=pack(kind,std::slice::from_raw_parts(p,n));
    if bytes.len()>=n{return 0}
    std::ptr::copy_nonoverlapping(bytes.as_ptr(),out,bytes.len());
    bytes.len() as isize
}
#[no_mangle]
pub unsafe extern "C" fn b_decode(kind:u8,p:*const u8,n:usize,out:*mut u8,len:usize)->i32{
    if p.is_null()||out.is_null()||kind>9||n==0||len>LIMIT||n>=len||len%size(kind)!=0{return -1}
    match unpack(kind,std::slice::from_raw_parts(p,n),std::slice::from_raw_parts_mut(out,len)){
        Ok(())=>0,Err(())=>-2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrips(){
        for kind in 0..=9{
            for blocks in [1,8,257,1300]{
                let mut x=13u32;
                for mask in [0u8,15,255]{
                    let raw:Vec<u8>=(0..blocks*size(kind)).map(|_|{
                        x=x.wrapping_mul(1664525).wrapping_add(1013904223);
                        (x>>24) as u8&mask
                    }).collect();
                    let bytes=pack(kind,&raw);
                    let mut out=vec![0;raw.len()];
                    unpack(kind,&bytes,&mut out).unwrap();
                    assert_eq!(raw,out);
                    assert!(unpack(kind,&bytes[..bytes.len()-1],&mut out).is_err());
                }
            }
        }
    }
}
