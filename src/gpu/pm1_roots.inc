/* Copyright 2026 Erik Branger.
   This file is part of gpuecm2, distributed under the GNU Lesser General Public
   License, version 3 or later. See COPYING.LESSER and COPYING.

   P-1 stage 2 roots, included by roots.cu inside its per-size anonymous
   namespace (it uses the helpers there: the constants layout, the
   fixed-base window, batch_inverse, ...).

   The roots are V_{f(v)} = x^f(v) + x^-f(v) for the arguments v of the same
   progression plans as for ECM (host/roots_plan.h). Along a progression the
   exponents f(t + n D) are a polynomial of degree S in n, so two
   multiplicative difference tables give them with S products each per step:
   Y_i = x^(Delta^i f(t + n D)) and Z_i = 1/Y_i, one step Y_i *= Y_{i+1},
   Z_i *= Z_{i+1} (i < S), the root Y_0 + Z_0. The tables start from the
   fixed-base exponentiations x^|c| (a table of x^(j 2^(6 t)), no squarings
   per exponent), one batch inversion, and an exchange of Y and Z for the
   negative coefficients c. No inversion per root: a root costs 2 S products,
   a fifth of an Edwards step's. */

/* constants: C_N (n), C_ONE (R mod n) and C_PX (x R mod n) of the layout of
   upload_consts, so that batch_inverse and its kernels can be used as they
   are */

/* T[t*WTAB] = x^(2^(WIN t)) for t0 <= t < t1 (one instance per curve, i.e.
   per thread block; a launch with t0 > 0 continues from entry t0 - 1) */
template <uint32_t TPI, uint32_t BITS>
__global__ void k_pm1_chain(const cgbn_mem_t<BITS> *cur, uint32_t np0, int t0, int t1, size_t ntab,
                            cgbn_mem_t<BITS> *T) {
  typedef K<TPI, BITS> KT;
  cur += (size_t)blockIdx.x * C_COUNT;
  T += blockIdx.x * ntab;
  typename KT::ctx_t ctx(cgbn_no_checks);
  typename KT::Env E(ctx, &cur[C_N], np0);
  typename KT::bn_t q;
  if (t0 == 0) cgbn_load(E.env, q, mp(&cur[C_PX]));
  else cgbn_load(E.env, q, &T[(size_t)(t0 - 1) * WTAB]);
  for (int t = t0; t < t1; t++) {
    if (t > 0)
      for (int i = 0; i < WIN; i++) E.mul(q, q, q);
    cgbn_store(E.env, &T[(size_t)t * WTAB], q);
  }
}

/* round r of the table: T[t*WTAB + j-1] = x^((j - h) 2^(WIN t)) x^(h 2^(WIN t))
   for j = h+1 .. min(2h, WTAB), h = 2^r */
template <uint32_t TPI, uint32_t BITS>
__global__ void k_pm1_table_round(const cgbn_mem_t<BITS> *cur, uint32_t np0, int W, int h, size_t ntab,
                                  size_t ncurves, cgbn_mem_t<BITS> *T) {
  typedef K<TPI, BITS> KT;
  const int jn = (2 * h < WTAB ? 2 * h : WTAB) - h;
  const size_t inst0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / TPI, per = (size_t)W * jn;
  if (inst0 >= per * ncurves) return;
  const size_t cv = inst0 / per, inst = inst0 - cv * per;
  cur += cv * C_COUNT;
  const int t = (int)(inst / jn), j = h + 1 + (int)(inst % jn);
  typename KT::ctx_t ctx(cgbn_no_checks);
  typename KT::Env E(ctx, &cur[C_N], np0);
  typename KT::bn_t a, b;
  const size_t base = cv * ntab + (size_t)t * WTAB;
  cgbn_load(E.env, a, &T[base + (j - h) - 1]);
  cgbn_load(E.env, b, &T[base + h - 1]);
  E.mul(a, a, b);
  cgbn_store(E.env, &T[base + j - 1], a);
}

/* Y[c*count + i] = x_c^|scal_i| with curve c's table (at c*ntab): one product
   per nonzero window digit. This launch: outputs o0 .. o0+n-1, windows
   t0 .. t1-1 (a launch with t0 > 0 continues from the partial products in Y) */
template <uint32_t TPI, uint32_t BITS>
__global__ void k_pm1_pow_tab(const cgbn_mem_t<BITS> *cur, uint32_t np0, const uint32_t *scal, int swords,
                              const int32_t *nbits, size_t count, size_t ncurves, size_t ntab, size_t o0, size_t n,
                              int t0, int t1, const cgbn_mem_t<BITS> *T, cgbn_mem_t<BITS> *Y) {
  typedef K<TPI, BITS> KT;
  const size_t loc = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / TPI, out = o0 + loc;
  if (loc >= n || out >= count * ncurves) return;
  const size_t cv = out / count, inst = out - cv * count;
  cur += cv * C_COUNT;
  T += cv * ntab;
  const int32_t nb = nbits[inst];
  const int bits = nb < 0 ? -nb : nb;
  if (t0 > 0 && t0 * WIN >= bits) return;  // done in an earlier launch
  typename KT::ctx_t ctx(cgbn_no_checks);
  typename KT::Env E(ctx, &cur[C_N], np0);
  typename KT::bn_t r, q;
  if (t0 == 0) cgbn_load(E.env, r, mp(&cur[C_ONE]));
  else cgbn_load(E.env, r, &Y[out]);
  const uint32_t *s = scal + inst * swords;
  for (int t = t0; t < t1 && t * WIN < bits; t++) {
    const int b0 = t * WIN, w0 = b0 >> 5, sh = b0 & 31;
    uint64_t two = s[w0] | (w0 + 1 < swords ? (uint64_t)s[w0 + 1] << 32 : 0);
    const int dg = (int)((two >> sh) & WTAB);
    if (!dg) continue;
    cgbn_load(E.env, q, mp(&T[(size_t)t * WTAB + dg - 1]));
    E.mul(r, r, q);
  }
  cgbn_store(E.env, &Y[out], r);
}

/* exchange Y[i] and Z[i] where the coefficient is negative (one thread per word) */
template <uint32_t BITS>
__global__ void k_pm1_sign(const int32_t *nbits, size_t count, size_t ncurves, cgbn_mem_t<BITS> *Y,
                           cgbn_mem_t<BITS> *Z) {
  constexpr size_t WORDS = BITS / 32;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * ncurves * WORDS) return;
  const size_t i = t / WORDS, w = t - i * WORDS;
  if (nbits[i % count] >= 0) return;
  const uint32_t a = Y[i]._limbs[w];
  Y[i]._limbs[w] = Z[i]._limbs[w];
  Z[i]._limbs[w] = a;
}

/* Step n of all progressions of all curves: one group of TPI threads per
   entry i < S of a progression's tables (index (c*nprog + p)*(S+1) + i),
   Y_i *= Y_{i+1}, Z_i *= Z_{i+1}, reading the tables before the step (R*)
   and writing those after it (W*; entry S is constant and present in both).
   Before the step, the root Y_0 + Z_0 is output to slot sl (as in k_step:
   position sl % blen of block sl / blen in a ring of nring blocks, curve c's
   values at c*blen of a block), Montgomery form. */
template <uint32_t TPI, uint32_t BITS>
__global__ void k_pm1_step(const cgbn_mem_t<BITS> *cur, uint32_t np0, const cgbn_mem_t<BITS> *RY,
                           const cgbn_mem_t<BITS> *RZ, cgbn_mem_t<BITS> *WY, cgbn_mem_t<BITS> *WZ, int S, size_t nprog,
                           size_t ncurves, size_t n, const int32_t *slot, const int64_t *sbase, int64_t sinc,
                           size_t count, size_t blen, size_t nring, cgbn_mem_t<BITS> *OS) {
  typedef K<TPI, BITS> KT;
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / TPI;
  if (e >= nprog * S * ncurves) return;
  const size_t cp = e / S;  // c*nprog + p
  const int i = (int)(e - cp * S);
  const size_t cv = cp / nprog, p = cp - cv * nprog;
  const size_t base = cp * (S + 1) + i;
  cur += cv * C_COUNT;
  typename KT::ctx_t ctx(cgbn_no_checks);
  typename KT::Env E(ctx, &cur[C_N], np0);
  typename KT::bn_t a, b;
  cgbn_load(E.env, a, mp(&RY[base]));
  if (i == 0) {
    int64_t sl = slot ? (int64_t)slot[n * nprog + p] : sbase[p] + (int64_t)n * sinc;
    if (!slot && sl >= (int64_t)count) sl = -1;
    if (sl >= 0) {
      const size_t blk = (size_t)sl / blen, o = ((blk % nring) * ncurves + cv) * blen + ((size_t)sl - blk * blen);
      cgbn_load(E.env, b, mp(&RZ[base]));
      E.add(b, a, b);
      cgbn_store(E.env, &OS[o], b);
    }
  }
  cgbn_load(E.env, b, mp(&RY[base + 1]));
  E.mul(a, a, b);
  cgbn_store(E.env, &WY[base], a);
  cgbn_load(E.env, a, mp(&RZ[base]));
  cgbn_load(E.env, b, mp(&RZ[base + 1]));
  E.mul(a, a, b);
  cgbn_store(E.env, &WZ[base], a);
}

/* out limbs (32-bit, limb-major, ld) := the roots of a block (Montgomery
   form in OS) as canonical residues; blen values per curve, the first len
   used; output entry c*blen + i */
template <uint32_t TPI, uint32_t BITS>
__global__ void k_pm1_extract(const cgbn_mem_t<BITS> *cur, uint32_t np0, const cgbn_mem_t<BITS> *OS, size_t blen,
                              size_t len, size_t ncurves, uint32_t *out, size_t ld, int nl) {
  typedef K<TPI, BITS> KT;
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / TPI;
  if (i >= blen * ncurves || i % blen >= len) return;
  cur += (i / blen) * C_COUNT;
  typename KT::ctx_t ctx(cgbn_no_checks);
  typename KT::Env E(ctx, &cur[C_N], np0);
  typename KT::bn_t x;
  cgbn_load(E.env, x, mp(&OS[i]));
  E.from_mont(x, x);
  const bool lead = (threadIdx.x % TPI) == 0;
  for (int j = 0; j < nl; j++) {
    uint32_t w = cgbn_extract_bits_ui32(E.env, x, 32 * j, 32);
    if (lead) out[(size_t)j * ld + i] = w;
  }
}

template <uint32_t TPI, uint32_t BITS>
struct Pm1ImplT : RootGenerator::Impl {
  typedef cgbn_mem_t<BITS> mem_t;
  Z n;
  uint32_t np0 = 0;
  cudaStream_t s = 0;
  size_t nc = 1, ntab = 0, maxbits = 0;
  mem_t *cur = nullptr, *T = nullptr;
  /* the plan being run: the tables (two copies of Y and Z) and the output ring */
  const RootPlanGPU *pl = nullptr;
  size_t next = 0, step = 0;
  mem_t *Y0 = nullptr, *Z0 = nullptr, *Y1 = nullptr, *Z1 = nullptr, *OS = nullptr;
  int pending = ROOTS_OK;  // (not reached: a failed inversion of the tables, reported by next_block)
  Z pending_factor;

  ~Pm1ImplT() override {
    free_plan();
    dfree(cur, s);
    dfree(T, s);
  }
  void free_plan() {
    for (void *p : std::initializer_list<void *>{Y0, Z0, Y1, Z1, OS}) dfree(p, s);
    Y0 = Z0 = Y1 = Z1 = OS = nullptr;
    pl = nullptr;
  }

  int init(const Pm1Residue *X, size_t count, size_t maxbits_, mpz_t factor, size_t *failed, cudaStream_t s_) {
    s = s_;
    nc = count;
    maxbits = std::max<size_t>(maxbits_, 1);
    mpz_set(n, X[0].n);
    np0 = np0_of(n);
    Z R, t;
    mpz_set_ui(R, 1);
    mpz_mul_2exp(R, R, BITS);
    mpz_mod(R, R, n);
    std::vector<mem_t> h(C_COUNT * count);
    for (auto &m : h) for (auto &w : m._limbs) w = 0;
    for (size_t c = 0; c < count; c++) {
      mpz_gcd(t, X[c].x, n);
      if (mpz_cmp_ui(t, 1) != 0) {  // x not invertible (x = 0 gives n)
        mpz_set(factor, t);
        *failed = c;
        return ROOTS_FACTOR;
      }
      mem_t *hc = h.data() + c * C_COUNT;
      to_mem(hc[C_N], n.get());
      to_mem(hc[C_ONE], R.get());
      mpz_mul(t, X[c].x, R);
      mpz_mod(t, t, n);
      to_mem(hc[C_PX], t.get());
    }
    cur = dmalloc<mem_t>(h.size(), s);
    CUDA_CHECK(cudaMemcpyAsync(cur, h.data(), sizeof(mem_t) * h.size(), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    /* fixed-base tables of x^(j 2^(WIN t)) */
    const int W = (int)((maxbits + WIN - 1) / WIN);
    ntab = (size_t)W * WTAB;
    T = dmalloc<mem_t>(ntab * nc, s);
    for (int t0 = 0, cw = chain_windows(BITS) * 2; t0 < W; t0 += cw) {  // (squarings: about half an Edwards doubling)
      k_pm1_chain<chain_tpi(BITS), BITS><<<(unsigned)nc, chain_tpi(BITS), 0, s>>>(cur, np0, t0, std::min(W, t0 + cw),
                                                                                  ntab, T);
      CUDA_CHECK(cudaGetLastError());
    }
    for (int hh = 1; hh < WTAB; hh *= 2) {
      const int jn = std::min(2 * hh, WTAB) - hh;
      k_pm1_table_round<TPI, BITS><<<grid_for((size_t)W * jn * nc, TPI), BLOCK, 0, s>>>(cur, np0, W, hh, ntab, nc, T);
      CUDA_CHECK(cudaGetLastError());
    }
    return ROOTS_OK;
  }

  int start(const RootPlanGPU &plan) override {
    free_plan();
    next = step = 0;
    pending = ROOTS_OK;
    if (plan.count == 0) return ROOTS_OK;
    if (plan.scalar_bits > maxbits) {
      fprintf(stderr, "RootGenerator: plan needs %zu-bit scalars, table has %zu\n", plan.scalar_bits, maxbits);
      return ROOTS_ERROR;
    }
    pl = &plan;
    const size_t nfd = plan.nprog * (plan.S + 1), all = nfd * nc;
    Y0 = dmalloc<mem_t>(all, s);
    Z0 = dmalloc<mem_t>(all, s);
    {  /* in launches of at most mul_units(BITS) instance-windows (k_scalar_mul_tab's
          limit; a product here costs less than a mixed addition) */
      const int W = (int)((plan.scalar_bits + WIN - 1) / WIN);
      const size_t units = mul_units(BITS) * 4;
      const int kw = (int)std::min<size_t>(W, std::max<size_t>(1, units / all));
      const size_t per = kw > 1 || all <= units ? all : units;
      for (int t0 = 0; t0 < W; t0 += kw)
        for (size_t o0 = 0; o0 < all; o0 += per) {
          const size_t cnt = std::min(per, all - o0);
          k_pm1_pow_tab<TPI, BITS><<<grid_for(cnt, TPI), BLOCK, 0, s>>>(cur, np0, plan.scal, plan.swords, plan.nbits,
                                                                        nfd, nc, ntab, o0, cnt, t0,
                                                                        std::min(W, t0 + kw), T, Y0);
          CUDA_CHECK(cudaGetLastError());
        }
    }
    /* Z = 1/Y (x is invertible, so are its powers), then Y <-> Z where the
       coefficient is negative */
    pending = batch_inverse<TPI, BITS>(cur, np0, n, Y0, all, Z0, pending_factor.get(), s);
    if (pending != ROOTS_OK) return ROOTS_OK;  // reported by next_block
    {
      const size_t words = all * (BITS / 32);
      k_pm1_sign<BITS><<<(unsigned)((words + 255) / 256), 256, 0, s>>>(plan.nbits, nfd, nc, Y0, Z0);
      CUDA_CHECK(cudaGetLastError());
    }
    /* the steps alternate between two copies of the tables */
    Y1 = dmalloc<mem_t>(all, s);
    Z1 = dmalloc<mem_t>(all, s);
    CUDA_CHECK(cudaMemcpyAsync(Y1, Y0, sizeof(mem_t) * all, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(Z1, Z0, sizeof(mem_t) * all, cudaMemcpyDeviceToDevice, s));
    OS = dmalloc<mem_t>(plan.nring * plan.blen * nc, s);
    return ROOTS_OK;
  }

  int next_block(const RnsContext &ctx, uint32_t *out, mpz_t factor) override {
    if (!pl || next >= pl->nblocks) return ROOTS_ERROR;
    if (pending != ROOTS_OK) {
      const int r = pending;
      mpz_set(factor, pending_factor.get());
      free_plan();
      return r;
    }
    const RootPlanGPU &P = *pl;
    const size_t b = next++;
    const unsigned nblk = grid_for(P.nprog * P.S * nc, TPI);
    for (; step <= P.last_step[b] && step < P.steps; step++) {
      if (step & 1)
        k_pm1_step<TPI, BITS><<<nblk, BLOCK, 0, s>>>(cur, np0, Y1, Z1, Y0, Z0, P.S, P.nprog, nc, step, P.slot, P.base,
                                                     P.inc, P.count, P.blen, P.nring, OS);
      else
        k_pm1_step<TPI, BITS><<<nblk, BLOCK, 0, s>>>(cur, np0, Y0, Z0, Y1, Z1, P.S, P.nprog, nc, step, P.slot, P.base,
                                                     P.inc, P.count, P.blen, P.nring, OS);
      CUDA_CHECK(cudaGetLastError());
    }
    const size_t len = std::min(P.blen, P.count - b * P.blen), off = (b % P.nring) * P.blen * nc;
    k_pm1_extract<TPI, BITS><<<grid_for(P.blen * nc, TPI), BLOCK, 0, s>>>(cur, np0, OS + off, P.blen, len, nc, out,
                                                                          P.blen * nc, ctx.nlimbs());
    CUDA_CHECK(cudaGetLastError());
    if (next == P.nblocks) free_plan();
    return ROOTS_OK;
  }
};

template <uint32_t TPI, uint32_t BITS>
void make_pm1_impl(RootGenerator::Impl **impl, int *ret, const Pm1Residue *X, size_t count, size_t maxbits,
                   mpz_t factor, size_t *failed, cudaStream_t s) {
  Pm1ImplT<TPI, BITS> *p = new Pm1ImplT<TPI, BITS>();
  *ret = p->init(X, count, maxbits, factor, failed, s);
  *impl = p;
}

template <uint32_t TPI, uint32_t BITS>
void pm1_step_capacity(size_t *out) {
  int dev = 0, sms = 0, blocks = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_pm1_step<TPI, BITS>, BLOCK, 0));
  *out = (size_t)sms * std::max(blocks, 1) * (BLOCK / TPI);
}
