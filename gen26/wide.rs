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
/// Activation block stride and qs offset in `act` (block-major [b][col][AS]): f32 d at 0, the 256 biased qs
/// bytes at QO, int16 bsums at QO+256. AS and QO are multiples of 32, so every 32-byte qs load is aligned
/// (the 292-byte q8_K layout put most of them across cache lines).
pub const AS: usize = 320;
pub const QO: usize = 32;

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
            let a = _mm256_loadu_si256(ab.add((c0 + cc) * AS + QO + 32 * j).cast());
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
        let dy = (ab.add(col * AS) as *const f32).read_unaligned();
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
            let ab = act.add(b * cols * AS);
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
/// act: biased q8_K activations, block-major: act[b][col][AS], qs bytes XOR 0x80 at offset QO.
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
            let ab = act.add(b * cols * AS);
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


// ---------------------------------------------------------------------------------------------
// Wide exact Q5_K x Q8_K (the 70B output projection on the CPU). Each row block is decoded once and reused
// for every column. Arithmetic per column equals ggml_vec_dot_q5_K_q8_K (AVX2), as kwide_q5k in kquant.cu
// (verified bit-exact): int lane k = sum_g scale_g * dot(q[g][4k..4k+3], a[g][4k..4k+3]);
// acc = fma(y.d*d, lane, acc); summs += (-y.d*dmin) * (float)(sum of 4 min products); hsum8(acc) + summs.
#[inline(always)]
unsafe fn q5k_scale_min(j: usize, s: *const u8) -> (i32, i32) {
    if j < 4 { ((*s.add(j) & 63) as i32, (*s.add(j + 4) & 63) as i32) }
    else {
        (((*s.add(j + 4) & 0xF) | ((*s.add(j - 4) >> 6) << 4)) as i32,
         ((*s.add(j + 4) >> 4) | ((*s.add(j) >> 6) << 4)) as i32)
    }
}

#[inline(always)]
unsafe fn hsum8(a: __m256) -> f32 {     // ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)), as hsum_float_8
    let x = _mm_add_ps(_mm256_extractf128_ps::<1>(a), _mm256_castps256_ps128(a));
    let y = _mm_add_ps(x, _mm_movehl_ps(x, x));
    _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)))
}

#[no_mangle]
pub unsafe extern "C" fn q5k_rows(n: usize, rows: usize, p: *const u8, q: *const u8, cols: usize, y: *mut f32, ld: usize) {
    let nb = n / 256;
    let mut acc = vec![_mm256_setzero_ps(); cols];
    let mut summs = vec![0f32; cols];
    let low = _mm256_set1_epi8(0x0f);
    let sixteen = _mm256_set1_epi8(16);
    for r in 0..rows {
        for c in 0..cols { acc[c] = _mm256_setzero_ps(); summs[c] = 0.0; }
        for b in 0..nb {
            let x = p.add((r * nb + b) * 176);
            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((x as *const u16).read_unaligned() as i32)));
            let dmin = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((x.add(2) as *const u16).read_unaligned() as i32)));
            let sc = x.add(4);
            let qh = _mm256_loadu_si256(x.add(16).cast());
            let mut wq = [_mm256_setzero_si256(); 8];
            let mut ks = [_mm256_setzero_si256(); 8];
            let mut mn = [0i32; 8];
            for g in 0..8 {
                let qs = _mm256_loadu_si256(x.add(48 + 32 * (g >> 1)).cast());
                let nib = if g & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16::<4>(qs), low) } else { _mm256_and_si256(qs, low) };
                let bit = _mm256_set1_epi8((1u8 << g) as i8);
                let h = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit), sixteen);
                wq[g] = _mm256_or_si256(nib, h);
                let (scv, mnv) = q5k_scale_min(g, sc);
                ks[g] = _mm256_set1_epi16(scv as i16);
                mn[g] = mnv;
            }
            for c in 0..cols {
                let qb = q.add((c * nb + b) * 292);
                let yd = (qb as *const f32).read_unaligned();
                let mut lanes = _mm256_setzero_si256();
                for g in 0..8 {
                    let a = _mm256_loadu_si256(qb.add(4 + 32 * g).cast());
                    lanes = _mm256_add_epi32(lanes, _mm256_madd_epi16(_mm256_maddubs_epi16(wq[g], a), ks[g]));
                }
                let deff = yd * d;
                acc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lanes), _mm256_set1_ps(deff), acc[c]);
                let bs = qb.add(260) as *const i16;
                let mut tot = 0i32;
                for m in 0..4 {
                    let s0 = bs.add(4 * m).read_unaligned() as i32 + bs.add(4 * m + 1).read_unaligned() as i32;
                    let s1 = bs.add(4 * m + 2).read_unaligned() as i32 + bs.add(4 * m + 3).read_unaligned() as i32;
                    tot += mn[2 * m] * s0 + mn[2 * m + 1] * s1;
                }
                let dm = -yd * dmin;
                summs[c] += dm * tot as f32;
            }
        }
        for c in 0..cols { *y.add(r + c * ld) = hsum8(acc[c]) + summs[c]; }
    }
}


// ---------------------------------------------------------------------------------------------
// Persistent CPU worker pool for the CPU row share: one call per matmul group, rows cut into small chunks
// taken from an atomic counter, so threads sharing a core (hyperthreads) or interrupted by the OS simply take
// fewer chunks instead of making the whole group wait. Results are identical: each row is computed by the
// same kernel whatever thread runs it.
use std::sync::atomic::{AtomicUsize, AtomicU64, Ordering};
use std::sync::{Mutex, Condvar, OnceLock};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShareTask { n: usize, rows: usize, p: *const u8, row_bytes: usize, y: *mut f32, ld: usize, kind: i32 }

#[derive(Clone, Copy)]
struct Job { tasks: *const ShareTask, ntasks: usize, chunk: usize, act: *const u8, q: *const u8, cols: usize,
             fixoff: *const u32, fixpos: *const u16, variant: i32, total: usize }
unsafe impl Send for Job {}

struct Pool { gen: Mutex<(u64, Option<Job>)>, cv: Condvar, next: AtomicUsize, done: AtomicUsize, fin: Mutex<u64>, fin_cv: Condvar, epoch: AtomicU64,
             active: AtomicUsize }
unsafe impl Sync for Pool {}
static POOL: OnceLock<&'static Pool> = OnceLock::new();

unsafe fn run_chunk(j: &Job, idx: usize) {
    // map a global chunk index to (task, row range)
    let mut k = idx;
    for t in 0..j.ntasks {
        let tk = &*j.tasks.add(t);
        let nch = (tk.rows + j.chunk - 1) / j.chunk;
        if k < nch {
            let lo = k * j.chunk; let hi = (lo + j.chunk).min(tk.rows);
            let p = tk.p.add(lo * tk.row_bytes); let y = tk.y.add(lo);
            match tk.kind {
                0 => wide_rows_v(j.variant, tk.n, hi - lo, p, j.act, j.cols, j.fixoff, j.fixpos, y, tk.ld),
                2 => q5k_rows(tk.n, hi - lo, p, j.q, j.cols, y, tk.ld),
                _ => {}
            }
            return;
        }
        k -= nch;
    }
}

fn worker(pool: &'static Pool) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut g = pool.gen.lock().unwrap();
            while g.0 == seen { g = pool.cv.wait(g).unwrap(); }
            seen = g.0;
            pool.active.fetch_add(1, Ordering::AcqRel);     // under the lock: the caller sees us before resetting
            g.1.unwrap()
        };
        work(pool, &job);
        pool.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn work(pool: &Pool, job: &Job) {
    loop {
        let i = pool.next.fetch_add(1, Ordering::AcqRel);
        if i >= job.total { break; }
        unsafe { run_chunk(job, i); }
        if pool.done.fetch_add(1, Ordering::AcqRel) + 1 == job.total {
            let mut f = pool.fin.lock().unwrap(); *f = pool.epoch.load(Ordering::Acquire); pool.fin_cv.notify_all();
        }
    }
}

/// Run every task's rows (kind 0: IQ2_XXS wide kernel on biased activations `act`; kind 2: Q5_K on raw q8 `q`)
/// on `threads` persistent workers plus the caller. `chunk` rows per work item. Blocks until all rows are done.
#[no_mangle]
pub unsafe extern "C" fn share_run(tasks: *const ShareTask, ntasks: usize, chunk: usize, act: *const u8, q: *const u8,
                                   cols: usize, fixoff: *const u32, fixpos: *const u16, variant: i32, threads: usize) {
    let pool: &'static Pool = *POOL.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool { gen: Mutex::new((0, None)), cv: Condvar::new(), next: AtomicUsize::new(0),
            done: AtomicUsize::new(0), fin: Mutex::new(0), fin_cv: Condvar::new(), epoch: AtomicU64::new(0), active: AtomicUsize::new(0) }));
        for _ in 0..threads.max(1) - 1 { std::thread::spawn(move || worker(p)); }
        p
    });
    let mut total = 0;
    for t in 0..ntasks { let tk = &*tasks.add(t); total += (tk.rows + chunk - 1) / chunk; }
    if total == 0 { return; }
    let job = Job { tasks, ntasks, chunk, act, q, cols, fixoff, fixpos, variant, total };
    let ep;
    {
        // no worker may still be inside the previous job when its counters are reset
        let mut g = pool.gen.lock().unwrap();
        while pool.active.load(Ordering::Acquire) != 0 { drop(g); std::thread::yield_now(); g = pool.gen.lock().unwrap(); }
        ep = pool.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        pool.next.store(0, Ordering::Release); pool.done.store(0, Ordering::Release);
        g.0 += 1; g.1 = Some(job);
    }
    pool.cv.notify_all();
    work(pool, &job);
    let mut f = pool.fin.lock().unwrap();
    while *f != ep { f = pool.fin_cv.wait(f).unwrap(); }
}

include!("ops.rs");
