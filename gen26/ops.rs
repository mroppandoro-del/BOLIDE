// Exact replicas of GGML CPU (llama.cpp 49bfdde) vector ops used by the Llama graph.
// Two build variants exist in the wild: AVX2+FMA (8-wide, fused) and SSE2 (4-wide,
// MADD128 = mul+add when __FMA__ is not defined). `v` selects: 0 = AVX2+FMA, 1 = SSE2 no-FMA,
// 2 = SSE2 with FMA.

#[inline(always)]
unsafe fn expf8(x: __m256) -> __m256 {
    let r = _mm256_set1_ps(f32::from_bits(0x4b400000)); // 0x1.8p23
    let z = _mm256_fmadd_ps(x, _mm256_set1_ps(f32::from_bits(0x3fb8aa3b)), r); // 0x1.715476p+0
    let n = _mm256_sub_ps(z, r);
    let b = _mm256_fnmadd_ps(n, _mm256_set1_ps(f32::from_bits(0x35bfbe8e)), // 0x1.7f7d1cp-20
        _mm256_fnmadd_ps(n, _mm256_set1_ps(f32::from_bits(0x3f317200)), x)); // 0x1.62e4p-1
    let e = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
    let k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1.0))));
    let c = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(_mm256_set1_ps(-0.0), n), _mm256_set1_ps(126.0)));
    let u = _mm256_mul_ps(b, b);
    let j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3c072010)), b, _mm256_set1_ps(f32::from_bits(0x3d2b9f17))), u,
            _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3e2aaf33)), b, _mm256_set1_ps(f32::from_bits(0x3efffedb)))),
        u, _mm256_mul_ps(_mm256_set1_ps(f32::from_bits(0x3f7ffff6)), b));
    if _mm256_movemask_ps(_mm256_castsi256_ps(c)) == 0 {
        return _mm256_fmadd_ps(j, k, k);
    }
    let g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(n, _mm256_setzero_ps())), _mm256_set1_epi32(0x82000000u32 as i32));
    let s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    let d = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(_mm256_set1_ps(-0.0), n), _mm256_set1_ps(192.0)));
    _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d), _mm256_or_ps(
            _mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
            _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))))
}

#[inline(always)]
unsafe fn madd4<const F: bool>(x: __m128, y: __m128, z: __m128) -> __m128 {
    if F { _mm_fmadd_ps(x, y, z) } else { _mm_add_ps(_mm_mul_ps(x, y), z) }
}
#[inline(always)]
unsafe fn nmadd4<const F: bool>(x: __m128, y: __m128, z: __m128) -> __m128 {
    if F { _mm_fnmadd_ps(x, y, z) } else { _mm_sub_ps(z, _mm_mul_ps(x, y)) }
}
#[inline(always)]
unsafe fn expf4<const F: bool>(x: __m128) -> __m128 {
    let r = _mm_set1_ps(f32::from_bits(0x4b400000));
    let z = madd4::<F>(x, _mm_set1_ps(f32::from_bits(0x3fb8aa3b)), r);
    let n = _mm_sub_ps(z, r);
    let b = nmadd4::<F>(n, _mm_set1_ps(f32::from_bits(0x35bfbe8e)), nmadd4::<F>(n, _mm_set1_ps(f32::from_bits(0x3f317200)), x));
    let e = _mm_slli_epi32::<23>(_mm_castps_si128(z));
    let k = _mm_castsi128_ps(_mm_add_epi32(e, _mm_castps_si128(_mm_set1_ps(1.0))));
    let c = _mm_castps_si128(_mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.0), n), _mm_set1_ps(126.0)));
    let u = _mm_mul_ps(b, b);
    let j = madd4::<F>(madd4::<F>(madd4::<F>(_mm_set1_ps(f32::from_bits(0x3c072010)), b, _mm_set1_ps(f32::from_bits(0x3d2b9f17))), u,
            madd4::<F>(_mm_set1_ps(f32::from_bits(0x3e2aaf33)), b, _mm_set1_ps(f32::from_bits(0x3efffedb)))),
        u, _mm_mul_ps(_mm_set1_ps(f32::from_bits(0x3f7ffff6)), b));
    if _mm_movemask_epi8(c) == 0 { return madd4::<F>(j, k, k); }
    let g = _mm_and_si128(_mm_castps_si128(_mm_cmple_ps(n, _mm_setzero_ps())), _mm_set1_epi32(0x82000000u32 as i32));
    let s1 = _mm_castsi128_ps(_mm_add_epi32(g, _mm_set1_epi32(0x7f000000)));
    let s2 = _mm_castsi128_ps(_mm_sub_epi32(e, g));
    let d = _mm_castps_si128(_mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.0), n), _mm_set1_ps(192.0)));
    _mm_or_ps(_mm_and_ps(_mm_castsi128_ps(d), _mm_mul_ps(s1, s1)),
        _mm_andnot_ps(_mm_castsi128_ps(d), _mm_or_ps(
            _mm_and_ps(_mm_castsi128_ps(c), _mm_mul_ps(madd4::<F>(s2, j, s2), s1)),
            _mm_andnot_ps(_mm_castsi128_ps(c), madd4::<F>(k, j, k)))))
}

extern "C" { fn expf(x: f32) -> f32; }

/// ggml_vec_soft_max_f32: y = exp(x - max), returns the double sum. Tail uses libm expf.
unsafe fn soft_max(v: i32, n: usize, y: *mut f32, x: *const f32, max: f32) -> f64 {
    let mut i = 0usize;
    let mut sum = 0f64;
    if v == 0 {
        while i + 7 < n {
            let val = expf8(_mm256_sub_ps(_mm256_loadu_ps(x.add(i)), _mm256_set1_ps(max)));
            _mm256_storeu_ps(y.add(i), val);
            let mut v2 = _mm_add_ps(_mm256_extractf128_ps::<1>(val), _mm256_castps256_ps128(val));
            v2 = _mm_add_ps(v2, _mm_movehl_ps(v2, v2));
            v2 = _mm_add_ss(v2, _mm_movehdup_ps(v2));
            sum += _mm_cvtss_f32(v2) as f64;
            i += 8;
        }
    } else {
        while i + 3 < n {
            let val = if v == 1 { expf4::<false>(_mm_sub_ps(_mm_loadu_ps(x.add(i)), _mm_set1_ps(max))) }
                      else { expf4::<true>(_mm_sub_ps(_mm_loadu_ps(x.add(i)), _mm_set1_ps(max))) };
            _mm_storeu_ps(y.add(i), val);
            let mut w = _mm_add_ps(val, _mm_movehl_ps(val, val));
            w = _mm_add_ss(w, _mm_movehdup_ps(w));
            sum += _mm_cvtss_f32(w) as f64;
            i += 4;
        }
    }
    while i < n {
        let val = expf(*x.add(i) - max);
        sum += val as f64;
        *y.add(i) = val;
        i += 1;
    }
    sum
}

/// Rows of ggml_compute_forward_soft_max_f32 after scale/mask: in place on x[rows][n].
/// wp = x*scale + mask (mask given as additive f32, may be -inf), then exp-normalize.
#[no_mangle]
pub unsafe extern "C" fn g_softmax_rows(v: i32, rows: usize, n: usize, x: *mut f32, scale: f32, mask: *const f32, mask_stride: usize) {
    let mut wp = vec![0f32; n];
    for r in 0..rows {
        let row = x.add(r * n);
        for i in 0..n { wp[i] = *row.add(i) * scale; }
        if !mask.is_null() {
            let m = mask.add(r * mask_stride);
            for i in 0..n { wp[i] += 1.0f32 * *m.add(i); }
        }
        let mut max = f32::NEG_INFINITY;
        for i in 0..n { max = if max > wp[i] { max } else { wp[i] }; }
        let sum = soft_max(v, n, row, wp.as_ptr(), max);
        let s = (1.0 / sum) as f32;
        for i in 0..n { *row.add(i) *= s; }
    }
}

/// ggml_vec_swiglu_f32: y = silu(x) * g.
#[no_mangle]
pub unsafe extern "C" fn g_swiglu(v: i32, n: usize, y: *mut f32, x: *const f32, g: *const f32) {
    let mut i = 0usize;
    if v == 0 {
        while i + 7 < n {
            let xv = _mm256_loadu_ps(x.add(i));
            let e = expf8(_mm256_sub_ps(_mm256_setzero_ps(), xv));
            let s = _mm256_div_ps(xv, _mm256_add_ps(_mm256_set1_ps(1.0), e));
            _mm256_storeu_ps(y.add(i), _mm256_mul_ps(s, _mm256_loadu_ps(g.add(i))));
            i += 8;
        }
    } else {
        while i + 3 < n {
            let xv = _mm_loadu_ps(x.add(i));
            let neg = _mm_sub_ps(_mm_setzero_ps(), xv);
            let e = if v == 1 { expf4::<false>(neg) } else { expf4::<true>(neg) };
            let s = _mm_div_ps(xv, _mm_add_ps(_mm_set1_ps(1.0), e));
            _mm_storeu_ps(y.add(i), _mm_mul_ps(s, _mm_loadu_ps(g.add(i))));
            i += 4;
        }
    }
    while i < n {
        let xv = *x.add(i);
        *y.add(i) = xv / (1.0 + expf(-xv)) * *g.add(i);
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// Exact single-token attention (llama.cpp decode path, non-flash, f16 KV), one column.
// kq[h][t] = vec_dot_f16(hd, K[row_t][h/g], f16(q[h])); softmax(scale, pad to 32 with -inf);
// out[h][d] = vec_dot_f16(Lp, V[h/g][d][rows...], f16(p[h])). Products of f16 values are exact
// in f32, so FMA vs mul+add does not matter; the summation order is reproduced exactly.
#[inline(always)]
unsafe fn h2f(x: u16) -> f32 { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x as i32))) }
#[inline(always)]
unsafe fn f2h(x: f32) -> u16 { _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }

#[inline(always)]
unsafe fn dot_f16_order(n: usize, a: &[f32], b: &[f32]) -> f32 {
    // n multiple of 32; a, b hold f16-exact values as f32.
    let mut s = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i < n {
        for j in 0..4 {
            let x = _mm256_loadu_ps(a.as_ptr().add(i + j * 8));
            let y = _mm256_loadu_ps(b.as_ptr().add(i + j * 8));
            s[j] = _mm256_add_ps(_mm256_mul_ps(x, y), s[j]);
        }
        i += 32;
    }
    s[0] = _mm256_add_ps(s[0], s[2]);
    s[1] = _mm256_add_ps(s[1], s[3]);
    s[0] = _mm256_add_ps(s[0], s[1]);
    let t0 = _mm_add_ps(_mm256_castps256_ps128(s[0]), _mm256_extractf128_ps::<1>(s[0]));
    let t1 = _mm_hadd_ps(t0, t0);
    _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
}

#[no_mangle]
pub unsafe extern "C" fn g_attn(
    n_head: usize, n_kv: usize, hd: usize, q: *const f32, kc: *const u16, vc: *const u16, ctx: usize,
    rows: *const i64, l: usize, scale: f32, out: *mut f32, threads: usize,
) {
    let g = n_head / n_kv;
    let lp = (l + 31) / 32 * 32;
    let rows = std::slice::from_raw_parts(rows, l);
    let per = (n_head + threads - 1) / threads;
    let (qp, kp, vp, op) = (q as usize, kc as usize, vc as usize, out as usize);
    std::thread::scope(|sc| {
        for t in 0..threads {
            let h0 = t * per;
            let h1 = (h0 + per).min(n_head);
            if h0 >= h1 { continue; }
            sc.spawn(move || {
                let (q, kc, vc, out) = (qp as *const f32, kp as *const u16, vp as *const u16, op as *mut f32);
                let mut qh = vec![0f32; hd];
                let mut kr = vec![0f32; hd];
                let mut kq = vec![0f32; lp];
                let mut mask = vec![0f32; lp];
                for i in l..lp { mask[i] = f32::NEG_INFINITY; }
                let mut pv = vec![0f32; lp];
                let mut vr = vec![0f32; lp];
                for h in h0..h1 {
                    let kvh = h / g;
                    for d in 0..hd { qh[d] = h2f(f2h(*q.add(h * hd + d))); }
                    for t in 0..lp {
                        if t < l {
                            let base = kc.add((rows[t] as usize * n_kv + kvh) * hd);
                            for d in 0..hd { kr[d] = h2f(*base.add(d)); }
                            kq[t] = dot_f16_order(hd, &kr, &qh);
                        } else { kq[t] = 0.0; }
                    }
                    g_softmax_rows(0, 1, lp, kq.as_mut_ptr(), scale, mask.as_ptr(), lp);
                    for t in 0..lp { pv[t] = h2f(f2h(kq[t])); }
                    for d in 0..hd {
                        let base = vc.add((kvh * hd + d) * ctx);
                        for t in 0..lp { vr[t] = if t < l { h2f(*base.add(rows[t] as usize)) } else { 0.0 }; }
                        *out.add(h * hd + d) = dot_f16_order(lp, &vr, &pv);
                    }
                }
            });
        }
    });
}

/// Batched exact attention: all columns of one layer in one call, threads over (column, head).
/// rows_flat holds each column's cache rows back to back; offs[i]..offs[i+1] delimits column i.
#[no_mangle]
pub unsafe extern "C" fn g_attn_batch(
    cols: usize, n_head: usize, n_kv: usize, hd: usize, q: *const f32, kc: *const u16, vc: *const u16, ctx: usize,
    rows_flat: *const i64, offs: *const i64, scale: f32, out: *mut f32, threads: usize,
) {
    let g = n_head / n_kv;
    let total = cols * n_head;
    let (qp, kp, vp, op, rp, fp) = (q as usize, kc as usize, vc as usize, out as usize, rows_flat as usize, offs as usize);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let next = &next;
            sc.spawn(move || {
                let (q, kc, vc, out, rf, of) = (qp as *const f32, kp as *const u16, vp as *const u16, op as *mut f32,
                                                rp as *const i64, fp as *const i64);
                let mut qh = vec![0f32; hd];
                let mut kr = vec![0f32; hd];
                let mut kq: Vec<f32> = Vec::new();
                let mut mask: Vec<f32> = Vec::new();
                let mut pv: Vec<f32> = Vec::new();
                let mut vr: Vec<f32> = Vec::new();
                loop {
                    let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if job >= total { break; }
                    let (i, h) = (job / n_head, job % n_head);
                    let (o0, o1) = (*of.add(i) as usize, *of.add(i + 1) as usize);
                    let l = o1 - o0;
                    let lp = (l + 31) / 32 * 32;
                    let rows = std::slice::from_raw_parts(rf.add(o0), l);
                    kq.resize(lp, 0.0); pv.resize(lp, 0.0); vr.resize(lp, 0.0);
                    mask.clear(); mask.resize(lp, 0.0);
                    for t in l..lp { mask[t] = f32::NEG_INFINITY; }
                    let kvh = h / g;
                    let qb = q.add((i * n_head + h) * hd);
                    for d in 0..hd { qh[d] = h2f(f2h(*qb.add(d))); }
                    for t in 0..lp {
                        if t < l {
                            let base = kc.add((rows[t] as usize * n_kv + kvh) * hd);
                            for d in 0..hd { kr[d] = h2f(*base.add(d)); }
                            kq[t] = dot_f16_order(hd, &kr, &qh);
                        } else { kq[t] = 0.0; }
                    }
                    g_softmax_rows(0, 1, lp, kq.as_mut_ptr(), scale, mask.as_ptr(), lp);
                    for t in 0..lp { pv[t] = h2f(f2h(kq[t])); }
                    let ob = out.add((i * n_head + h) * hd);
                    for d in 0..hd {
                        let base = vc.add((kvh * hd + d) * ctx);
                        for t in 0..lp { vr[t] = if t < l { h2f(*base.add(rows[t] as usize)) } else { 0.0 }; }
                        *ob.add(d) = dot_f16_order(lp, &vr, &pv);
                    }
                }
            });
        }
    });
}

/// Quantize many f32 rows with a stock GGML from_float (q8_K), in parallel.
#[no_mangle]
pub unsafe extern "C" fn g_quant_rows(qf: unsafe extern "C" fn(*const f32, *mut u8, i64), rows: usize, n: usize,
                                      x: *const f32, out: *mut u8, out_row: usize, threads: usize) {
    if threads <= 1 || rows * n < (1 << 21) {
        // small batches: thread start-up costs far more than the quantization itself
        for r in 0..rows { qf(x.add(r * n), out.add(r * out_row), n as i64); }
        return;
    }
    let (xp, op) = (x as usize, out as usize);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads.min(rows.max(1)) {
            let next = &next;
            sc.spawn(move || loop {
                let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if r >= rows { break; }
                qf((xp as *const f32).add(r * n), (op as *mut u8).add(r * out_row), n as i64);
            });
        }
    });
}
