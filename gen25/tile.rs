// Multi-column IQ2 projection. The integer reduction and scaling convention changes
// for the installed backend's tiled path at eight columns.
include!("iq.rs");

#[inline(always)]
unsafe fn unpack(p:*const u8)->(__m256i,__m256i,__m256i) {
    let grid=std::ptr::addr_of!(GRID.0).cast::<i64>();
    let b=_mm256_set1_epi32((p.add(4) as *const i32).read_unaligned());
    let bytes=_mm256_shuffle_epi8(b,_mm256_loadu_si256(MASK_BYTE.as_ptr().cast()));
    let mask=_mm256_loadu_si256(MASK_BIT.as_ptr().cast());
    let lower=_mm256_cmpeq_epi8(_mm256_and_si256(bytes,mask),mask);
    let parity=_mm256_sad_epu8(lower,_mm256_setzero_si256());
    let signs=_mm256_xor_si256(lower,_mm256_slli_epi64::<63>(parity));
    let mags=_mm256_setr_epi64x(*grid.add(p.read_volatile() as usize),*grid.add(p.add(1).read_volatile() as usize),
                    *grid.add(p.add(2).read_volatile() as usize),*grid.add(p.add(3).read_volatile() as usize));
    (mags,_mm256_or_si256(signs,_mm256_set1_epi8(1)),_mm256_set1_epi16(*SCALE.get_unchecked(*p.add(7) as usize)))
}

#[inline(always)]
unsafe fn total(a:__m256i)->i32{
    let x=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256::<1>(a));
    let y=_mm_add_epi32(x,_mm_shuffle_epi32::<78>(x));
    _mm_cvtsi128_si32(_mm_add_epi32(y,_mm_shuffle_epi32::<85>(y)))
}
#[inline(always)]
unsafe fn finish(a:__m256)->f32{
    let x=_mm_add_ps(_mm256_extractf128_ps::<1>(a),_mm256_castps256_ps128(a));
    let y=_mm_add_ps(x,_mm_movehl_ps(x,x));
    _mm_cvtss_f32(_mm_add_ss(y,_mm_movehdup_ps(y)))*0.125
}
#[inline(always)]
unsafe fn pack_sums(s:&[__m256i])->__m256i{
    let ab=_mm256_hadd_epi32(s[0],s[1]);
    let cd=_mm256_hadd_epi32(s[2],s[3]);
    let ef=_mm256_hadd_epi32(s[4],s[5]);
    let gh=_mm256_hadd_epi32(s[6],s[7]);
    let lo=_mm256_hadd_epi32(ab,cd);
    let hi=_mm256_hadd_epi32(ef,gh);
    _mm256_add_epi32(_mm256_permute2x128_si256::<32>(lo,hi),_mm256_permute2x128_si256::<49>(lo,hi))
}

// Input activations are prequantized q8_K in block-major or column-major order.
#[inline(never)]
unsafe fn multi<const B:usize,const TILED:bool,const BIAS:bool>(
    n:usize,rows:usize,p:*const u8,q:*const u8,y:*mut f32,ld:usize,qblock:usize,qcol:usize) {
    let nb=n/256;
    for row in 0..rows {
        let mut acc=[_mm256_setzero_ps();B];
        let mut partial=[0f32;B];
        let mut eight=_mm256_setzero_ps();
        for b in 0..nb {
            let x=p.add((row*nb+b)*66);
            let z=q.add(b*qblock);
            let dx=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((x as *const u16).read_unaligned() as i32)));
            let mut sum=[_mm256_setzero_si256();B];
            let mut correction=_mm256_setzero_si256();
            for j in 0..8 {
                let (m,s,k)=unpack(x.add(2+8*j));
                let signed=_mm256_sign_epi8(m,s);
                if BIAS {
                    let off=_mm256_maddubs_epi16(_mm256_set1_epi8(-128),signed);
                    correction=_mm256_add_epi32(correction,_mm256_madd_epi16(off,k));
                }
                for col in 0..B {
                    let a=_mm256_loadu_si256(z.add(col*qcol+4+j*32).cast());
                    let v=if BIAS {_mm256_maddubs_epi16(a,signed)}
                          else {_mm256_maddubs_epi16(m,_mm256_sign_epi8(a,s))};
                    sum[col]=_mm256_add_epi32(sum[col],_mm256_madd_epi16(v,k));
                }
            }
            if B==8 && TILED {
                let mut v=pack_sums(&sum);
                if BIAS {v=_mm256_sub_epi32(v,_mm256_set1_epi32(total(correction)))}
                let dy=std::array::from_fn::<_,8,_>(|c| (z.add(c*qcol) as *const f32).read_unaligned());
                eight=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(v),_mm256_set1_ps(dx*0.125)),
                    _mm256_loadu_ps(dy.as_ptr()),eight);
            }else{
                for col in 0..B {
                    let dy=(z.add(col*qcol) as *const f32).read_unaligned();
                    let v=_mm256_sub_epi32(sum[col],correction);
                    if TILED {
                        partial[col]=(total(v) as f32*(dx*0.125)).mul_add(dy,partial[col]);
                    }else{
                        acc[col]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(v),_mm256_set1_ps(dx*dy),acc[col]);
                    }
                }
            }
        }
        if B==8 && TILED {_mm256_storeu_ps(partial.as_mut_ptr(),eight)}
        for col in 0..B {
            *y.add(row+col*ld)=if TILED {partial[col]}else{finish(acc[col])};
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn batch_rows(mode:i32,n:usize,rows:usize,p:*const u8,q:*const u8,
                y:*mut f32,ld:usize,cols:usize,qblock:usize,qcol:usize) {
    let mut start=0;
    macro_rules! run {
        ($width:literal,$is_tiled:literal,$bias:literal)=>{
            { multi::<$width,$is_tiled,$bias>(n,rows,p,q.add(start*qcol),y.add(start*ld),ld,qblock,qcol);start+=$width; }
        };
    }
    while start<cols {
        let left=cols-start;
        if cols<8 {
            match left {
                4.. =>run!(4,false,false),
                3=>run!(3,false,false),
                2=>run!(2,false,false),
                _=>run!(1,false,false)
            }
        }else if mode==1 {
            match left {
                8.. =>run!(8,true,true),
                4.. =>run!(4,true,true),
                2.. =>run!(2,true,true),
                _=>run!(1,true,true)
            }
        }else{
            match left {
                8.. if mode==0=>run!(8,true,false),
                4.. =>run!(4,true,false),
                2.. =>run!(2,true,false),
                _=>run!(1,true,false)
            }
        }
    }
}

