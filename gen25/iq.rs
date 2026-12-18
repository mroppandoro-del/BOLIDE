// IQ2_XXS experiments. AVX2 execution with the reference reduction order.
use std::arch::x86_64::*;
type Dot=unsafe extern "C" fn(i32,*mut f32,usize,*const u8,usize,*const u8,usize,i32);
#[repr(align(64))]
struct Table([i64;32768]);
const fn scales()->[i16;256] {
    let mut table=[0;256];
    let mut j=0;
    while j<256 {table[j]=((j>>4)*2+1) as i16; j+=1}
    table
}
static SCALE:[i16;256]=scales();
const fn mask_bits()->[u8;32]{
    let mut a=[0;32];let mut i=0;
    while i<32{
        let k=i/8*7+i%8;
        if i%8!=7 {a[i]=1u8<<(k%8)}
        i+=1
    }
    a
}
const fn mask_indices()->[u8;32]{
    let mut a=[0;32];let mut i=0;
    while i<32{
        a[i]=((i/8*7+i%8)/8) as u8;
        i+=1
    }
    a
}
static MASK_BIT:[u8;32]=mask_bits();
static MASK_BYTE:[u8;32]=mask_indices();
static mut CODES:Table=Table([0;32768]);
static mut GRID:Table=Table([0;32768]);
static mut SIGN:Table=Table([0;32768]);
#[no_mangle]
pub unsafe extern "C" fn setup(grid:*const i8){
    for i in 0usize..256{
        let mut g=[0i8;8];
        for k in 0..8 {g[k]=*grid.add(i*8+k)}
        GRID.0[i]=std::mem::transmute(g);
        for j in 0usize..128{
            let q=j|(((j.count_ones() as usize)&1)<<7);
            let mut s=[0i8;8];
            let mut c=[0i8;8];
            for k in 0..8 {
                s[k]=1-2*((q>>k)&1) as i8;
                c[k]=g[k]*s[k]
            }
            SIGN.0[j]=std::mem::transmute(s);
            CODES.0[j*256+i]=std::mem::transmute(c);
        }
    }
}
#[inline(always)]
unsafe fn broadcast4(ptr:*const i64,x:u32)->__m256i{
    let idx=_mm_cvtepu8_epi32(_mm_cvtsi32_si128(x as i32));
    _mm256_i32gather_epi64::<8>(ptr,idx)
}
#[inline(always)]
unsafe fn collect4(ptr:*const i64,x:u32)->__m256i{
    _mm256_setr_epi64x(*ptr.add(x as u8 as usize),*ptr.add((x>>8) as u8 as usize),*ptr.add((x>>16) as u8 as usize),*ptr.add((x>>24) as usize))
}
#[inline(always)]
unsafe fn group<const M:usize>(p:*const u8,q:*const i8)->__m256i{
    let mat=(p as *const u32).read_unaligned();
    let bits=(p.add(4) as *const u32).read_unaligned();
    let signs=_pdep_u32(bits,0x7f7f7f7f);
    let grid=std::ptr::addr_of!(GRID.0).cast::<i64>();
    let sign=std::ptr::addr_of!(SIGN.0).cast::<i64>();
    let codes=std::ptr::addr_of!(CODES.0).cast::<i64>();
    let (v,s)=match M {
        1 => (collect4(grid,mat),collect4(sign,signs)),
        2 => (broadcast4(grid,mat),broadcast4(sign,signs)),
        3|4 => {
            let is=_mm_unpacklo_epi8(_mm_cvtsi32_si128(mat as i32),_mm_cvtsi32_si128(signs as i32));
            let w=if M==3{
                _mm256_i32gather_epi64::<8>(codes,_mm_cvtepu16_epi32(is))
            } else {
                _mm256_setr_epi64x(*codes.add(_mm_extract_epi16::<0>(is) as usize),*codes.add(_mm_extract_epi16::<1>(is) as usize),*codes.add(_mm_extract_epi16::<2>(is) as usize),*codes.add(_mm_extract_epi16::<3>(is) as usize))
            };
            (_mm256_abs_epi8(w),w)
        }
        5|6 => {
            let b=_mm256_set1_epi32(signs as i32);
            let bytes=_mm256_shuffle_epi8(b,_mm256_setr_epi64x(0,0x0101010101010101,0x0202020202020202,0x0303030303030303));
            let mask=_mm256_set1_epi64x(0x0040201008040201);
            let lower=_mm256_cmpeq_epi8(_mm256_and_si256(bytes,mask),mask);
            let parity=_mm256_sad_epu8(lower,_mm256_setzero_si256());
            // Last byte has zero sign before parity repair.
            let sign_vec=_mm256_xor_si256(lower,_mm256_slli_epi64::<63>(parity));
            let mags=if M==5{broadcast4(grid,mat)}else{collect4(grid,mat)};
            (mags,_mm256_or_si256(sign_vec,_mm256_set1_epi8(1)))
        }
        7..=14 => {
            // Gather each of the 28 packed sign bits at its natural offset.
            // The eighth lane of each code is set by parity, with no scalar deposit.
            let b=_mm256_set1_epi32(bits as i32);
            let bytes=_mm256_shuffle_epi8(b,_mm256_loadu_si256(MASK_BYTE.as_ptr().cast()));
            let mask=_mm256_loadu_si256(MASK_BIT.as_ptr().cast());
            let lower=_mm256_cmpeq_epi8(_mm256_and_si256(bytes,mask),mask);
            let parity=_mm256_sad_epu8(lower,_mm256_setzero_si256());
            let sign_vec=_mm256_xor_si256(lower,_mm256_slli_epi64::<63>(parity));
            let mags=if M==7 || M==9{collect4(grid,mat)}else{
                _mm256_setr_epi64x(*grid.add(p.read_volatile() as usize),*grid.add(p.add(1).read_volatile() as usize),
                    *grid.add(p.add(2).read_volatile() as usize),*grid.add(p.add(3).read_volatile() as usize))
            };
            (mags,_mm256_or_si256(sign_vec,_mm256_set1_epi8(1)))
        }
        _=>unreachable!()
    };
    let a=_mm256_sign_epi8(_mm256_loadu_si256(q.cast()),s);
    let d=_mm256_maddubs_epi16(v,a);
    let sc=if M==9||M==10||M==12||M==14 {
        _mm256_set1_epi16(*SCALE.get_unchecked(*p.add(7) as usize))
    } else {_mm256_set1_epi16((2*(bits>>28)+1) as i16)};
    _mm256_madd_epi16(d,sc)
}
#[inline(always)]
unsafe fn dot<const M:usize>(n:usize,p:*const u8,q:*const u8)->f32{
    let mut acc=_mm256_setzero_ps();
    for i in 0..n/256{
        let a=p.add(66*i);
        let b=q.add(292*i);
        let dx=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((a as *const u16).read_unaligned() as i32)));
        let dy=(b as *const f32).read_unaligned();
        let mut sum=_mm256_setzero_si256();
        let unroll=if M>=13 {4}else if M>=11 {2}else {1};
        for k in 0..8/unroll{
            for l in 0..unroll{
                let j=k*unroll+l;
                sum=_mm256_add_epi32(sum,group::<M>(a.add(2+j*8),b.add(4+j*32).cast()));
            }
        }
        acc=_mm256_fmadd_ps(_mm256_cvtepi32_ps(sum),_mm256_set1_ps(dx*dy),acc);
    }
    let x=_mm_add_ps(_mm256_extractf128_ps::<1>(acc),_mm256_castps256_ps128(acc));
    let y=_mm_add_ps(x,_mm_movehl_ps(x,x));
    _mm_cvtss_f32(_mm_add_ss(y,_mm_movehdup_ps(y)))*0.125
}
#[no_mangle]
pub unsafe extern "C" fn bench_rows(mode:i32,base:Dot,n:usize,rows:usize,p:*const u8,q:*const u8,y:*mut f32){
    for k in 0..rows{
        let x=p.add(k*(n/256)*66);
        let v=y.add(k);
        match mode{
          0=>base(n as i32,v,0,x,0,q,0,1),
          1=>*v=dot::<1>(n,x,q),
          2=>*v=dot::<2>(n,x,q),
          3=>*v=dot::<3>(n,x,q),
          4=>*v=dot::<4>(n,x,q),
          5=>*v=dot::<5>(n,x,q),
          6=>*v=dot::<6>(n,x,q),
          7=>*v=dot::<7>(n,x,q),
          8=>*v=dot::<8>(n,x,q),
          9=>*v=dot::<9>(n,x,q),
          10=>*v=dot::<10>(n,x,q),
          11=>*v=dot::<11>(n,x,q),
          12=>*v=dot::<12>(n,x,q),
          13=>*v=dot::<13>(n,x,q),
          14=>*v=dot::<14>(n,x,q),
          _=>unreachable!()
        }
    }
}
