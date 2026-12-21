// BOLIDE Generation 26: wide exact IQ2_XXS projection.
//
// Goal: weight bytes and IQ2 decode work are paid once per pass, however many
// columns (tokens) are verified. Each column's float result is bit-identical
// to the scalar dot::<M> path in iq.rs, which matches stock GGML.
//
// How exactness is kept:
// * Integer stage: dot::<M> computes, per 32-weight group, the lanes
//   madd(maddubs(|w|, sign_epi8(a, s)), k). Here the activation is biased to
//   u8 (a+128) and weights carry the sign: madd(maddubs(a+128, w), k) minus a
//   per-lane correction 128*sum(w)*k. Integer lanes are identical, with no
//   saturation (255*43*2 < 32767).
// * sign_epi8 quirk: when a == -128 and the weight sign is negative,
//   sign_epi8 keeps -128 instead of +128. Those positions are listed per
//   (block, column) by the caller and repaired with an exact integer fixup.
// * Float stage: per block, acc = fmadd(cvt(lanes), dx*dy, acc) in block order,
//   then the same horizontal reduction and *0.125 as finish().
//
// Loop order: a tile of R rows is decoded once per block into L1, then reused
// across all columns in register tiles of R rows x C columns. Each activation
// load feeds R rows; each weight/scale register feeds C columns.
include!("../gen25/tile.rs");

const MAXR: usize = 4;

#[repr(C, align(32))]
struct Decoded {
    w: [[__m256i; 8]; MAXR],
    k: [[__m256i; 8]; MAXR],
    corr: [__m256i; MAXR],
    dx: [f32; MAXR],
}

#[inline(always)]
unsafe fn decode<const R: usize>(d: &mut Decoded, p: *const u8, nb: usize, rows: &[usize; MAXR], b: usize) {
    let bias = _mm256_set1_epi8(-128);
    for r in 0..R {
        let x = p.add((rows[r] * nb + b) * 66);
        d.dx[r] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((x as *const u16).read_unaligned() as i32)));
        let mut corr = _mm256_setzero_si256();
        for j in 0..8 {
            let (m, s, k) = unpack(x.add(2 + 8 * j));
            let w = _mm256_sign_epi8(m, s);
            d.w[r][j] = w;
            d.k[r][j] = k;
            corr = _mm256_add_epi32(corr, _mm256_madd_epi16(_mm256_maddubs_epi16(bias, w), k));
        }
        d.corr[r] = corr;
    }
}

#[inline(never)]
unsafe fn fixup<const R: usize>(d: &Decoded, s: &mut [__m256i; MAXR], fixpos: *const u16, lo: usize, hi: usize) {
    // Rare path: reproduce sign_epi8(-128, negative) == -128 exactly.
    for r in 0..R {
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), s[r]);
        for idx in lo..hi {
            let pos = *fixpos.add(idx) as usize;
            let j = pos / 32;
            let wb: [i8; 32] = std::mem::transmute(d.w[r][j]);
            let kv: [i16; 16] = std::mem::transmute(d.k[r][j]);
            let wv = wb[pos % 32] as i32;
            if wv < 0 {
                lanes[(pos % 32) / 4] += 256 * wv * kv[0] as i32;
            }
        }
        s[r] = _mm256_loadu_si256(lanes.as_ptr().cast());
    }
}

#[inline(always)]
unsafe fn tile<const R: usize, const C: usize>(
    d: &Decoded, ab: *const u8, c0: usize, cols: usize, b: usize,
    fixoff: *const u32, fixpos: *const u16, acc: *mut __m256,
) {
    let mut s = [[_mm256_setzero_si256(); C]; R];
    for j in 0..8 {
        let w: [__m256i; R] = std::array::from_fn(|r| d.w[r][j]);
        let k: [__m256i; R] = std::array::from_fn(|r| d.k[r][j]);
        for cc in 0..C {
            let a = _mm256_loadu_si256(ab.add((c0 + cc) * 292 + 4 + 32 * j).cast());
            for r in 0..R {
                let v = _mm256_maddubs_epi16(a, w[r]);
                s[r][cc] = _mm256_add_epi32(s[r][cc], _mm256_madd_epi16(v, k[r]));
            }
        }
    }
    for cc in 0..C {
        let col = c0 + cc;
        let lo = *fixoff.add(b * cols + col) as usize;
        let hi = *fixoff.add(b * cols + col + 1) as usize;
        let mut sc = [_mm256_setzero_si256(); MAXR];
        for r in 0..R { sc[r] = s[r][cc]; }
        if lo < hi { fixup::<R>(d, &mut sc, fixpos, lo, hi); }
        let dy = (ab.add(col * 292) as *const f32).read_unaligned();
        for r in 0..R {
            let v = _mm256_sub_epi32(sc[r], d.corr[r]);
            let pa = acc.add(r * cols + col);
            *pa = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(d.dx[r] * dy), *pa);
        }
    }
}

#[inline(never)]
unsafe fn wide<const R: usize, const C: usize>(
    n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize,
    fixoff: *const u32, fixpos: *const u16, y: *mut f32, ld: usize,
) {
    if rows == 0 || cols == 0 { return; }
    let nb = n / 256;
    let mut accv = vec![_mm256_setzero_ps(); R * cols];
    let acc = accv.as_mut_ptr();
    let mut d: Decoded = std::mem::zeroed();
    let mut row = 0;
    while row < rows {
        let rr = (rows - row).min(R);
        let ids: [usize; MAXR] = std::array::from_fn(|r| row + r.min(rr - 1));
        for i in 0..R * cols { *acc.add(i) = _mm256_setzero_ps(); }
        for b in 0..nb {
            decode::<R>(&mut d, p, nb, &ids, b);
            let ab = act.add(b * cols * 292);
            let mut c = 0;
            while c + C <= cols {
                tile::<R, C>(&d, ab, c, cols, b, fixoff, fixpos, acc);
                c += C;
            }
            while c < cols {
                tile::<R, 1>(&d, ab, c, cols, b, fixoff, fixpos, acc);
                c += 1;
            }
        }
        for r in 0..rr {
            for col in 0..cols {
                *y.add(row + r + col * ld) = finish(*acc.add(r * cols + col));
            }
        }
        row += R;
    }
}

/// n: input width (multiple of 256). rows: output rows in this call.
/// p: IQ2_XXS rows (66 bytes per 256 weights), row-major.
/// act: biased q8_K activations, block-major: act[b][col][292], qs bytes XOR 0x80.
/// fixoff/fixpos: CSR list of positions (0..255) where the original qs == -128,
///   indexed by b*cols+col (fixoff has nb*cols+1 entries).
/// y: output, y[row + col*ld].
#[no_mangle]
pub unsafe extern "C" fn wide_rows_v(
    variant: i32, n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize,
    fixoff: *const u32, fixpos: *const u16, y: *mut f32, ld: usize,
) {
    match variant {
        0 => wide::<4, 2>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        1 => wide::<2, 4>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        2 => wide::<2, 5>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        3 => wide::<3, 3>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        4 => wide::<1, 8>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        5 => wide::<2, 6>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        _ => wide::<4, 3>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
    }
}

#[no_mangle]
pub unsafe extern "C" fn wide_rows(
    n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize,
    fixoff: *const u32, fixpos: *const u16, y: *mut f32, ld: usize,
) {
    wide_rows_v(0, n, rows, p, act, cols, fixoff, fixpos, y, ld)
}

/// Generic exact projection through a stock GGML vec_dot (any quant type):
/// y[row + col*ld] = vec_dot(n, w_row, q_col) for rows in this call and all columns.
/// Each value is one independent stock call, so results do not depend on the batch.
#[no_mangle]
pub unsafe extern "C" fn vec_rows(
    dot: Dot, n: usize, rows: usize, p: *const u8, row_bytes: usize,
    q: *const u8, col_bytes: usize, cols: usize, y: *mut f32, ld: usize,
) {
    for r in 0..rows {
        let w = p.add(r * row_bytes);
        for col in 0..cols {
            dot(n as i32, y.add(r + col * ld), 0, w, 0, q.add(col * col_bytes), 0, 1);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// NIB format: the CPU's rows are converted once at load. Per 256-weight block (138 bytes):
//   [0..2) dx (f16), [2..10) scale k per 32-group (u8, = 2*(s>>28)+1), [10..138) 8 groups x 16 bytes,
//   byte i of group j = code(w[i]) | code(w[i+16]) << 4, code = level (|w| = 8, 25, 43 -> 0, 1, 2) | sign << 3.
// One pshufb turns 32 codes back into the exact signed weight bytes, so every integer lane, and therefore
// every float result, is identical to the IQ2_XXS path; decode drops from ~20 to ~5 uops per 32 weights.
const NIB: usize = 138;

#[inline(always)]
fn nib_code(w: i8) -> u8 {
    let a = (w as i32).unsigned_abs();
    let level = if a == 8 { 0 } else if a == 25 { 1 } else { 2 };
    level | if w < 0 { 8 } else { 0 }
}

/// Convert `rows` IQ2_XXS rows (nb blocks each) to NIB rows. Returns 0, or 1 if a magnitude is not 8/25/43.
#[no_mangle]
pub unsafe extern "C" fn iq2_to_nib(p: *const u8, rows: usize, nb: usize, out: *mut u8) -> i32 {
    let mut bad = 0;
    for r in 0..rows {
        for b in 0..nb {
            let x = p.add((r * nb + b) * 66);
            let o = out.add((r * nb + b) * NIB);
            *o = *x; *o.add(1) = *x.add(1);
            for j in 0..8 {
                let (m, sgn, k) = unpack(x.add(2 + 8 * j));
                let w: [i8; 32] = std::mem::transmute(_mm256_sign_epi8(m, sgn));
                let kv: [i16; 16] = std::mem::transmute(k);
                *o.add(2 + j) = kv[0] as u8;
                for i in 0..16 {
                    for &v in [w[i], w[i + 16]].iter() {
                        let a = (v as i32).unsigned_abs();
                        if a != 8 && a != 25 && a != 43 { bad = 1; }
                    }
                    *o.add(10 + 16 * j + i) = nib_code(w[i]) | (nib_code(w[i + 16]) << 4);
                }
            }
        }
    }
    bad
}

#[inline(always)]
unsafe fn decode_nib<const R: usize>(d: &mut Decoded, p: *const u8, nb: usize, rows: &[usize; MAXR], b: usize) {
    let bias = _mm256_set1_epi8(-128);
    let lut = _mm256_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0,
                               8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0);
    let low = _mm_set1_epi8(0x0f);
    for r in 0..R {
        let x = p.add((rows[r] * nb + b) * NIB);
        d.dx[r] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((x as *const u16).read_unaligned() as i32)));
        let mut corr = _mm256_setzero_si256();
        for j in 0..8 {
            let v = _mm_loadu_si128(x.add(10 + 16 * j).cast());
            let lo = _mm_and_si128(v, low);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), low);
            let w = _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo));
            let k = _mm256_set1_epi16(*x.add(2 + j) as i16);
            d.w[r][j] = w;
            d.k[r][j] = k;
            corr = _mm256_add_epi32(corr, _mm256_madd_epi16(_mm256_maddubs_epi16(bias, w), k));
        }
        d.corr[r] = corr;
    }
}

#[inline(never)]
unsafe fn wide_nib<const R: usize, const C: usize>(
    n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize,
    fixoff: *const u32, fixpos: *const u16, y: *mut f32, ld: usize,
) {
    if rows == 0 || cols == 0 { return; }
    let nb = n / 256;
    let mut accv = vec![_mm256_setzero_ps(); R * cols];
    let acc = accv.as_mut_ptr();
    let mut d: Decoded = std::mem::zeroed();
    let mut row = 0;
    while row < rows {
        let rr = (rows - row).min(R);
        let ids: [usize; MAXR] = std::array::from_fn(|r| row + r.min(rr - 1));
        for i in 0..R * cols { *acc.add(i) = _mm256_setzero_ps(); }
        for b in 0..nb {
            decode_nib::<R>(&mut d, p, nb, &ids, b);
            let ab = act.add(b * cols * 292);
            let mut c = 0;
            while c + C <= cols { tile::<R, C>(&d, ab, c, cols, b, fixoff, fixpos, acc); c += C; }
            while c < cols { tile::<R, 1>(&d, ab, c, cols, b, fixoff, fixpos, acc); c += 1; }
        }
        for r in 0..rr {
            for col in 0..cols { *y.add(row + r + col * ld) = finish(*acc.add(r * cols + col)); }
        }
        row += R;
    }
}

/// Same contract as wide_rows_v, with p in NIB format (138 bytes per block).
#[no_mangle]
pub unsafe extern "C" fn wide_nib_rows_v(
    variant: i32, n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize,
    fixoff: *const u32, fixpos: *const u16, y: *mut f32, ld: usize,
) {
    match variant {
        0 => wide_nib::<4, 2>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        1 => wide_nib::<2, 4>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        2 => wide_nib::<4, 3>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        3 => wide_nib::<3, 3>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
        _ => wide_nib::<2, 6>(n, rows, p, act, cols, fixoff, fixpos, y, ld),
    }
}

include!("ops.rs");
