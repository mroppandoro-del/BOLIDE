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
include!("ops.rs");
