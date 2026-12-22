// BOLIDE Gen 27: exact multi-column K-quant rows (Q4_K, Q5_K, Q6_K) on AVX2 + FMA, and the CPU side of a hybrid pass.
// Arithmetic: scalar.py. REF = 0: llama.cpp 49bfdde (MSVC), 1: b13602 (clang).
//
// A row block is decoded once (8 byte vectors, 8 scale vectors) and reused by every column, in tiles of up to 8 columns.
// Work is cut into (rows of a chunk) x (a few blocks) so the activations of the tile stay in L1; float accumulators are
// kept per (row, column) and blocks are visited in increasing order, so every value sees the same FMA chain as one
// stock vec_dot call.
//
// Activations `act` [b][col][AS]: f32 d at 0, 256 int8 at QO (plain signed; Gen 26 IQ2 used xor 0x80), 16 i16 bsums at QO+256.
//
// Checked by test_steps.py 1 and 4.
//   rustc --edition=2021 --crate-type cdylib -O -C target-cpu=haswell -C panic=abort kwide.rs -o ../../.deps/g27/kwide.dll
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};

pub const AS: usize = 320;
pub const QO: usize = 32;
const SCR: usize = 9;                       // scratch vectors per (block, column): 8 of maddubs(32, a), 1 of pair sums

struct D { w: [__m256i; 8], k: [__m256i; 8], mn: __m128i, sc16: __m256i, d: f32, dmin: f32 }

#[inline(always)]
unsafe fn h2f(p: *const u8) -> f32 { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32))) }

#[inline(always)]
const fn block(t: i32) -> usize { if t == 12 { 144 } else if t == 13 { 176 } else { 210 } }

#[inline(always)]
unsafe fn decode<const T: i32>(x: *const u8, o: &mut D) {
    let m4 = _mm256_set1_epi8(15);
    if T == 14 {
        let m3 = _mm256_set1_epi8(3);
        let sc = _mm_loadu_si128(x.add(192).cast());
        let s: [i8; 16] = std::mem::transmute(sc);
        for n in 0..2 {
            let a = _mm256_loadu_si256(x.add(64 * n).cast());
            let b = _mm256_loadu_si256(x.add(64 * n + 32).cast());
            let h = _mm256_loadu_si256(x.add(128 + 32 * n).cast());
            let hi = |v: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(v, m3));
            o.w[4 * n] = _mm256_or_si256(_mm256_and_si256(a, m4), hi(h));
            o.w[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(b, m4), hi(_mm256_srli_epi16::<2>(h)));
            o.w[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(a), m4), hi(_mm256_srli_epi16::<4>(h)));
            o.w[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(b), m4), hi(_mm256_srli_epi16::<6>(h)));
        }
        for g in 0..8 {                     // first 16 values: scale 2g, last 16: scale 2g + 1
            o.k[g] = _mm256_set_m128i(_mm_set1_epi16(s[2 * g + 1] as i16), _mm_set1_epi16(s[2 * g] as i16));
        }
        o.sc16 = _mm256_cvtepi8_epi16(sc);
        o.d = h2f(x.add(208));
        return;
    }
    o.d = h2f(x);
    o.dmin = h2f(x.add(2));
    let u = |i: usize| (x.add(4 + 4 * i) as *const u32).read_unaligned();
    let (s0, s1, s2) = (u(0), u(1), u(2));
    let sl = s0 & 0x3f3f3f3f;
    let sh = (s2 & 0x0f0f0f0f) | ((s0 >> 2) & 0x30303030);
    let ml = s1 & 0x3f3f3f3f;
    let mh = ((s2 >> 4) & 0x0f0f0f0f) | ((s1 >> 2) & 0x30303030);
    o.mn = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, mh as i32, ml as i32));
    let qs = x.add(if T == 12 { 16 } else { 48 });
    let qh = if T == 13 { _mm256_loadu_si256(x.add(16).cast()) } else { _mm256_setzero_si256() };
    for g in 0..8 {
        let v = _mm256_loadu_si256(qs.add(32 * (g >> 1)).cast());
        let mut w = if g & 1 == 0 { _mm256_and_si256(v, m4) } else { _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4) };
        if T == 13 {
            let bit = _mm256_set1_epi8((1u8 << g) as i8);
            w = _mm256_or_si256(w, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit), _mm256_set1_epi8(16)));
        }
        o.w[g] = w;
        let s = (if g < 4 { sl >> (8 * g) } else { sh >> (8 * (g - 4)) }) & 0xff;
        o.k[g] = _mm256_set1_epi16(s as i16);
    }
}

/// C columns of one decoded row block. `ab`: activations of this block, first column of the tile; `sc`: its scratch.
#[inline(always)]
unsafe fn tile<const T: i32, const REF: i32, const C: usize>(d: &D, ab: *const u8, sc: *const __m256i, acc: *mut __m256, aux: *mut __m128) {
    let mut l = [_mm256_setzero_si256(); C];
    for g in 0..8 {
        let (w, k) = (d.w[g], d.k[g]);
        for i in 0..C {
            let mut p = _mm256_maddubs_epi16(w, _mm256_load_si256(ab.add(i * AS + QO + 32 * g).cast()));
            if T == 14 && REF == 0 { p = _mm256_sub_epi16(p, *sc.add(i * SCR + g)); }
            l[i] = _mm256_add_epi32(l[i], _mm256_madd_epi16(p, k));
        }
    }
    for i in 0..C {
        let a = ab.add(i * AS);
        let yd = *(a as *const f32);
        if T == 14 && REF == 1 {
            let bs = _mm256_load_si256(a.add(QO + 256).cast());
            l[i] = _mm256_sub_epi32(l[i], _mm256_slli_epi32::<5>(_mm256_madd_epi16(bs, d.sc16)));
        }
        *acc.add(i) = _mm256_fmadd_ps(_mm256_set1_ps(yd * d.d), _mm256_cvtepi32_ps(l[i]), *acc.add(i));
        if T != 14 {
            let prod = _mm_madd_epi16(d.mn, _mm256_castsi256_si128(*sc.add(i * SCR + 8)));
            let dm = -yd * d.dmin;
            if T == 12 {
                *aux.add(i) = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), *aux.add(i));
            } else {
                let h = _mm_add_epi32(prod, _mm_shuffle_epi32::<0b01_00_11_10>(prod));
                let tot = _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32::<0b00_00_00_01>(h))) as f32;
                let s = _mm_cvtss_f32(*aux.add(i));
                *aux.add(i) = _mm_set_ss(if REF == 0 { s + dm * tot } else { dm.mul_add(tot, s) });
            }
        }
    }
}

#[inline(always)]
unsafe fn hsum8(a: __m256) -> f32 {
    let x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let y = _mm_add_ps(x, _mm_movehl_ps(x, x));
    _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)))
}

#[inline(never)]
unsafe fn rows_t<const T: i32, const REF: i32>(n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize, y: *mut f32, ld: usize) {
    let (nb, bs) = (n / 256, block(T));
    let bt = (20480 / (cols * AS)).clamp(1, nb.max(1));      // blocks per tile: about 20 KB of activations
    let mut acc = vec![_mm256_setzero_ps(); rows * cols];
    let mut aux = vec![_mm_setzero_ps(); rows * cols];
    let mut scr = vec![_mm256_setzero_si256(); bt * cols * SCR];
    let mut d: D = std::mem::zeroed();
    let m32 = _mm256_set1_epi8(32);
    let mut b0 = 0;
    while b0 < nb {
        let b1 = (b0 + bt).min(nb);
        if !(T == 14 && REF == 1) {
            for b in b0..b1 { for c in 0..cols {
                let a = act.add((b * cols + c) * AS + QO);
                let s = scr.as_mut_ptr().add(((b - b0) * cols + c) * SCR);
                if T == 14 { for g in 0..8 { *s.add(g) = _mm256_maddubs_epi16(m32, _mm256_load_si256(a.add(32 * g).cast())); } }
                else {
                    let q = _mm256_load_si256(a.add(256).cast());
                    *s.add(8) = _mm256_castsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q)));
                }
            } }
        }
        for r in 0..rows {
            let row = p.add(r * nb * bs);
            if r + 1 < rows {                                // the next row's segment is a jump the prefetcher misses
                let mut o = b0 * bs; while o < b1 * bs { _mm_prefetch::<_MM_HINT_T0>(row.add(nb * bs + o).cast()); o += 64; }
            }
            let (ra, rx) = (acc.as_mut_ptr().add(r * cols), aux.as_mut_ptr().add(r * cols));
            for b in b0..b1 {
                decode::<T>(row.add(b * bs), &mut d);
                let ab = act.add(b * cols * AS);
                let sc = scr.as_ptr().add((b - b0) * cols * SCR);
                let mut c = 0;
                macro_rules! t { ($n:literal) => {{ tile::<T, REF, $n>(&d, ab.add(c * AS), sc.add(c * SCR), ra.add(c), rx.add(c)); c += $n; }} }
                while cols - c >= 8 { t!(8); }
                match cols - c { 1 => t!(1), 2 => t!(2), 3 => t!(3), 4 => t!(4), 5 => t!(5), 6 => t!(6), 7 => t!(7), _ => {} }
                let _ = c;
            }
        }
        b0 = b1;
    }
    for r in 0..rows { for c in 0..cols {
        let mut v = hsum8(acc[r * cols + c]);
        let m = aux[r * cols + c];
        if T == 12 {
            let q = _mm_add_ps(m, _mm_movehl_ps(m, m));      // (m0+m2), (m1+m3)
            v += _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)));
        } else if T == 13 { v += _mm_cvtss_f32(m); }
        *y.add(r + c * ld) = v;
    } }
}

/// kind: GGML type id (12 Q4_K, 13 Q5_K, 14 Q6_K). p: raw GGUF rows. act: 32-byte aligned. y[row + col*ld].
#[no_mangle]
pub unsafe extern "C" fn kq_rows(kind: i32, reference: i32, n: usize, rows: usize, p: *const u8, act: *const u8, cols: usize, y: *mut f32, ld: usize) -> i32 {
    match (kind, reference) {
        (12, _) => rows_t::<12, 0>(n, rows, p, act, cols, y, ld),
        (13, 0) => rows_t::<13, 0>(n, rows, p, act, cols, y, ld),
        (13, _) => rows_t::<13, 1>(n, rows, p, act, cols, y, ld),
        (14, 0) => rows_t::<14, 0>(n, rows, p, act, cols, y, ld),
        (14, _) => rows_t::<14, 1>(n, rows, p, act, cols, y, ld),
        _ => return 1,
    }
    0
}

// ---- worker pool ---------------------------------------------------------------------------------------------------
// One matmul group of a 7B pass is a few hundred microseconds, and there are up to four per layer, so workers spin for
// a short while between groups before they sleep on the condition variable.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Task { kind: i32, n: usize, rows: usize, p: *const u8, row_bytes: usize, y: *mut f32, ld: usize }

#[derive(Clone, Copy)]
struct Job { tasks: *const Task, ntasks: usize, chunk: usize, act: *const u8, cols: usize, reference: i32, total: usize }
unsafe impl Send for Job {}

struct Pool { job: Mutex<Option<Job>>, cv: Condvar, gen: AtomicU64, next: AtomicUsize, done: AtomicUsize, active: AtomicUsize }
static POOL: OnceLock<&'static Pool> = OnceLock::new();
const SPIN: u32 = 60_000;                   // about 0.5 ms of `pause` on this CPU (estimate; tune)

unsafe fn run_chunk(j: &Job, mut k: usize) {
    for t in 0..j.ntasks {
        let tk = &*j.tasks.add(t);
        let nch = (tk.rows + j.chunk - 1) / j.chunk;
        if k < nch {
            let lo = k * j.chunk;
            kq_rows(tk.kind, j.reference, tk.n, (lo + j.chunk).min(tk.rows) - lo, tk.p.add(lo * tk.row_bytes), j.act, j.cols, tk.y.add(lo), tk.ld);
            return;
        }
        k -= nch;
    }
}

unsafe fn work(pool: &Pool, j: &Job) {
    loop {
        let i = pool.next.fetch_add(1, AcqRel);
        if i >= j.total { break; }
        run_chunk(j, i);
        pool.done.fetch_add(1, AcqRel);
    }
}

fn worker(pool: &'static Pool) {
    let mut seen = 0u64;
    loop {
        let mut n = 0;
        while pool.gen.load(Acquire) == seen && n < SPIN { std::hint::spin_loop(); n += 1; }
        let job = {
            let mut g = pool.job.lock().unwrap();
            while pool.gen.load(Acquire) == seen { g = pool.cv.wait(g).unwrap(); }
            seen = pool.gen.load(Acquire);
            pool.active.fetch_add(1, AcqRel);              // under the lock: the caller sees it before it resets counters
            g.unwrap()
        };
        unsafe { work(pool, &job); }
        pool.active.fetch_sub(1, AcqRel);
    }
}

/// Every row of every task on `threads` threads (caller included). All tasks share `act`. Returns when done.
#[no_mangle]
pub unsafe extern "C" fn kq_run(tasks: *const Task, ntasks: usize, chunk: usize, act: *const u8, cols: usize, reference: i32, threads: usize) {
    let pool: &'static Pool = *POOL.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool { job: Mutex::new(None), cv: Condvar::new(), gen: AtomicU64::new(0),
            next: AtomicUsize::new(0), done: AtomicUsize::new(0), active: AtomicUsize::new(0) }));
        for _ in 1..threads.max(1) { std::thread::spawn(move || worker(p)); }
        p
    });
    let total: usize = (0..ntasks).map(|t| ((*tasks.add(t)).rows + chunk - 1) / chunk).sum();
    if total == 0 { return; }
    let job = Job { tasks, ntasks, chunk, act, cols, reference, total };
    {
        let mut g = pool.job.lock().unwrap();
        while pool.active.load(Acquire) != 0 { drop(g); std::thread::yield_now(); g = pool.job.lock().unwrap(); }
        pool.next.store(0, Release);
        pool.done.store(0, Release);
        *g = Some(job);
        pool.gen.fetch_add(1, AcqRel);
    }
    pool.cv.notify_all();
    work(pool, &job);
    while pool.done.load(Acquire) != total { std::hint::spin_loop(); }
}
// A late worker that still sees `gen` of a finished job finds next >= total and leaves; the task array must therefore
// stay valid until the next kq_run or pass_run call (the Python side keeps a reference).

// ---- CPU side of one hybrid pass -------------------------------------------------------------------------------------
/// One group of matmuls on the same activations. Wait until *ready >= seq (GPU doorbell: activations are in host
/// memory), compute the CPU rows, then set *done = seq (the GPU's wait_flag kernel is polling it).
#[repr(C)]
pub struct Group { seq: i32, ntasks: i32, tasks: *const Task, act: *const u8 }

/// Times of the last pass for tuning: per group, ns since pass_run started at which the doorbell was seen and the rows were done.
static TRACE: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];
#[no_mangle]
pub extern "C" fn pass_trace() -> *const u64 { TRACE.as_ptr() as *const u64 }

/// Returns 0, or the seq of the group whose doorbell did not arrive within timeout_ms (or 1 past an abort request).
#[no_mangle]
pub unsafe extern "C" fn pass_run(groups: *const Group, ngroups: usize, ready: *const AtomicI32, done: *const AtomicI32,
                                  cols: usize, chunk: usize, reference: i32, threads: usize, timeout_ms: u64) -> i32 {
    let start = std::time::Instant::now();
    let mark = |i: usize| if i < 1024 { TRACE[i].store(start.elapsed().as_nanos() as u64, Relaxed) };
    for i in 0..ngroups {
        let g = &*groups.add(i);
        let mut n = 0u32;
        let mut t0: Option<std::time::Instant> = None;
        while (*ready).load(Acquire).wrapping_sub(g.seq) < 0 {
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            if n & 0xffff == 0 {
                let t = *t0.get_or_insert_with(std::time::Instant::now);
                if t.elapsed().as_millis() as u64 > timeout_ms { return g.seq; }
            }
        }
        mark(2 * i);
        kq_run(g.tasks, g.ntasks as usize, chunk, g.act, cols, reference, threads);
        (*done).store(g.seq, SeqCst);
        mark(2 * i + 1);
    }
    0
}
