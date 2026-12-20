/* Copyright 2026 Erik Branger.
   This file is part of gpuecm2, distributed under the GNU Lesser General Public
   License, version 3 or later. See COPYING.LESSER and COPYING.

   P-1 stage 2 engine tests that need no GMP-ECM binary:
   1. the product over all pairs of roots, prod (g_j - f_i) with the roots
      x^f(v) + x^-f(v) computed on the CPU (mpz_powm) from the arguments of
      GMP-ECM's parameters, equals the engine's (several Brent-Suyama
      polynomials, both storages, a batch, k > 1, a B2min);
   2. the self-check passes, gives the same values, and catches injected
      faults;
   3. numbers N = p r with p - 1 = 2 s q, s B1-smooth and q a prime in
      [B2min, B2], give the factor p after stage 1 (x = 3^E(B1)) on the CPU:
      for q near both ends of the range and in between; q well above B2 is
      not found.
   Usage: test_pm1 [--quick] */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <gmp.h>

#include "api/stage2.h"
#include "gpu/cgbn_sizes.h"
#include "host/params.h"
#include "host/roots_plan.h"
#include "random_number.h"

static int failures = 0;

static void check(bool ok, const char *what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  fflush(stdout);
  failures += !ok;
}

static void set_env(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

static unsigned long gcd_ul(unsigned long a, unsigned long b) {
  while (b) { unsigned long t = a % b; a = b; b = t; }
  return a;
}

/* x^f(v) + x^-f(v) mod n */
static void root_of(mpz_t out, const mpz_t x, const mpz_t n, int S, const mpz_t v) {
  Z k, y, yi;
  if (S < 0) dickson(k, v, (unsigned)-S, -1);
  else mpz_pow_ui(k, v, (unsigned long)S);
  mpz_abs(k, k);
  mpz_powm(y, x, k, n);
  mpz_invert(yi, y, n);
  mpz_add(out, y, yi);
  mpz_mod(out, out, n);
}

/* the roots of F and G for GMP-ECM's parameters (in plan order: increasing
   arguments), and prod_{i,j} (g_j - f_i) and prod_j (g_j - f_0) */
static void cpu_products(const Stage2Params &sp, const mpz_t n, const mpz_t x, mpz_t full, mpz_t first) {
  std::vector<Z> F, G;
  Z v;
  for (unsigned long j = 1; F.size() < sp.dF; j += 6)
    if (gcd_ul(j, sp.d1) == 1) {
      mpz_set_ui(v, j);
      mpz_mul_ui(v, v, sp.d2);
      F.emplace_back();
      root_of(F.back(), x, n, sp.S, v);
    }
  Z i;
  mpz_set(i, sp.i0);
  while (G.size() < sp.k * sp.dF) {
    if (sp.d2 == 1 || mpz_fdiv_ui(i, sp.d2) != 0) {
      mpz_mul_ui(v, i, sp.d1);
      G.emplace_back();
      root_of(G.back(), x, n, sp.S, v);
    }
    mpz_add_ui(i, i, 1);
  }
  Z t;
  mpz_set_ui(full, 1);
  mpz_set_ui(first, 1);
  for (const Z &g : G) {
    for (size_t a = 0; a < F.size(); a++) {
      mpz_sub(t, g, F[a]);
      mpz_mul(full, full, t);
      mpz_mod(full, full, n);
      if (a == 0) {
        mpz_mul(first, first, t);
        mpz_mod(first, first, n);
      }
    }
  }
}

static void random_modulus(mpz_t n, gmp_randstate_t rs, int bits) {
  Z p, q;
  random_hard_number(p.get(), rs, bits / 2);
  random_hard_number(q.get(), rs, bits - bits / 2);
  mpz_mul(n, p, q);
}

/* 1 and 2: products against the CPU, batch, self-check, faults, storages */
static void products_case(int bits, double B1, int S, const char *b2min, const char *b2, unsigned long kreq) {
  gmp_randstate_t rs;
  gmp_randinit_default(rs);
  gmp_randseed_ui(rs, 1000 + bits + 7 * (S + 40));
  Z n;
  random_modulus(n, rs, bits);
  Stage2Request req;
  req.B1 = B1;
  req.S = S;
  req.pm1 = true;
  req.k = kreq;
  if (b2) mpz_set_str(req.B2.get(), b2, 10);
  if (b2min) mpz_set_str(req.B2min.get(), b2min, 10);
  Stage2Params sp;
  std::string err;
  char what[300];
  if (!compute_stage2_params(sp, req, n, &err)) { check(false, err.c_str()); return; }
  snprintf(what, sizeof what, "%d-bit N, B1=%.0f, B2=%s-%s, dF=%lu, k=%lu, d1=%lu, d2=%lu, S=%d", bits, B1,
           mpz_get_str(nullptr, 10, sp.B2min), mpz_get_str(nullptr, 10, sp.B2), sp.dF, sp.k, sp.d1, sp.d2, sp.S);
  const std::string tag = what;
  std::vector<Pm1Residue> X(3);
  for (Pm1Residue &r : X) {
    mpz_set(r.n, n);
    mpz_urandomm(r.x, rs, n);
  }
  std::vector<Z> full(X.size()), first(X.size());
  for (size_t c = 0; c < X.size(); c++) cpu_products(sp, n, X[c].x, full[c], first[c]);
  for (int rns = 0; rns < 2; rns++) {
    stage2_set_rns_store(rns != 0);
    Stage2Engine eng(n, sp);
    if (!eng.ok()) {
      check(false, eng.error().c_str());
      continue;
    }
    const char *st = rns ? " [rns]" : "";
    /* one at a time, plain and with the self-check */
    bool ok = true;
    for (size_t c = 0; c < X.size(); c++) {
      Stage2Outcome o = eng.run_pm1(X[c], false, false);
      ok &= o.status == 0 && o.have_full && mpz_cmp(o.full_product, full[c]) == 0 && o.have_first &&
            mpz_cmp(o.first_value, first[c]) == 0;
    }
    snprintf(what, sizeof what, "%s%s: products equal the CPU's", tag.c_str(), st);
    check(ok, what);
    ok = true;
    for (size_t c = 0; c < X.size(); c++) {
      Stage2Outcome o = eng.run_pm1(X[c], true, true);
      ok &= o.status == 0 && !o.check_failed && mpz_cmp(o.full_product, full[c]) == 0;
    }
    snprintf(what, sizeof what, "%s%s: self-check passes (timed run), same products", tag.c_str(), st);
    check(ok, what);
    /* a batch */
    std::vector<Stage2Outcome> b = eng.run_batch_pm1(X.data(), X.size(), false, rns == 1);
    ok = b.size() == X.size();
    for (size_t c = 0; ok && c < X.size(); c++)
      ok &= b[c].status == 0 && !b[c].check_failed && mpz_cmp(b[c].full_product, full[c]) == 0 &&
            mpz_cmp(b[c].first_value, first[c]) == 0;
    snprintf(what, sizeof what, "%s%s: a batch of %zu gives the same products", tag.c_str(), st, X.size());
    check(ok, what);
    for (const char *fault : {"1", "2", "3"}) {
      set_env("GPUECM2_INJECT_FAULT", fault);
      Stage2Outcome o = eng.run_pm1(X[0], false, true);
      set_env("GPUECM2_INJECT_FAULT", nullptr);
      snprintf(what, sizeof what, "%d-bit N%s: P-1, injected fault %s is caught", bits, st, fault);
      check(o.status == -1 && o.check_failed, what);
    }
  }
  stage2_set_rns_store_auto();
  /* the low levels mod n */
  for (const char *zl : {"0", "6"}) {
    set_env("GPUECM2_ZN_LEVELS", zl);
    Stage2Engine eng(n, sp);
    set_env("GPUECM2_ZN_LEVELS", nullptr);
    std::vector<Stage2Outcome> b = eng.run_batch_pm1(X.data(), X.size(), false, false);
    bool ok = eng.ok();
    for (size_t c = 0; ok && c < X.size(); c++) ok &= mpz_cmp(b[c].full_product, full[c]) == 0;
    snprintf(what, sizeof what, "%s: %s levels mod n give the same products", tag.c_str(), zl);
    check(ok, what);
  }
  gmp_randclear(rs);
}

/* E(B1) = prod of the prime powers <= B1 */
static void stage1_exponent(mpz_t E, double B1) {
  mpz_set_ui(E, 1);
  Z p;
  mpz_set_ui(p, 2);
  while (mpz_cmp_d(p, B1) <= 0) {
    const unsigned long q = mpz_get_ui(p);
    double pk = (double)q;
    while (pk * q <= B1) pk *= q;
    Z t;
    mpz_set_d(t, pk);
    mpz_mul(E, E, t);
    mpz_nextprime(p, p);
  }
}

/* a prime p = 2 s q + 1 with s a product of random primes below B1 (and
   about sbits bits) */
static void smooth_prime(mpz_t p, const mpz_t q, double B1, int sbits, gmp_randstate_t rs) {
  Z s, t;
  for (;;) {
    mpz_set_ui(s, 2);
    while ((int)mpz_sizeinbase(s, 2) < sbits) {
      mpz_set_ui(t, 3 + gmp_urandomm_ui(rs, (unsigned long)B1 - 3));
      mpz_nextprime(t, t);
      if (mpz_cmp_d(t, B1) > 0 || mpz_divisible_p(s, t)) continue;  // (squarefree: E has each prime once above sqrt(B1))
      mpz_mul(s, s, t);
    }
    mpz_mul(p, s, q);
    mpz_add_ui(p, p, 1);
    if (mpz_probab_prime_p(p, 30)) return;
  }
}

/* 3: constructed factors */
static void factor_case(int bits, double B1, int S, const char *b2) {
  gmp_randstate_t rs;
  gmp_randinit_default(rs);
  gmp_randseed_ui(rs, 5000 + bits);
  Stage2Request req;
  req.B1 = B1;
  req.S = S;
  req.pm1 = true;
  if (b2) mpz_set_str(req.B2.get(), b2, 10);
  Z E, n0;
  stage1_exponent(E, B1);
  random_modulus(n0, rs, bits);  // only for the parameters (they depend on the size through the NTT rule)
  Stage2Params sp;
  std::string err;
  if (!compute_stage2_params(sp, req, n0, &err)) { check(false, err.c_str()); return; }
  /* the q to try: the first primes above B2min, a few in between, the last
     primes up to B2, and (not covered) primes well above B2 */
  std::vector<std::pair<Z, bool>> qs;
  Z q, t;
  mpz_set(q, sp.B2min);
  for (int i = 0; i < 3; i++) { mpz_nextprime(q, q); qs.push_back({q, true}); }
  for (int i = 1; i <= 4; i++) {
    mpz_sub(t, sp.B2, sp.B2min);
    mpz_mul_ui(t, t, (unsigned long)i);
    mpz_fdiv_q_ui(t, t, 5);
    mpz_add(t, t, sp.B2min);
    mpz_nextprime(q, t);
    qs.push_back({q, true});
  }
  mpz_set(q, sp.B2);
  mpz_add_ui(q, q, 1);
  for (int i = 0; i < 3; i++) {
    do mpz_sub_ui(q, q, 1); while (!mpz_probab_prime_p(q, 30));
    qs.push_back({q, true});
  }
  mpz_mul_ui(q, sp.B2, 3);
  for (int i = 0; i < 2; i++) { mpz_nextprime(q, q); qs.push_back({q, false}); }
  std::vector<Pm1Residue> X;
  std::vector<Z> P;
  for (auto &qq : qs) {
    Z p, r;
    smooth_prime(p, qq.first, B1, 40, rs);
    random_hard_number(r.get(), rs, bits - (int)mpz_sizeinbase(p, 2));
    X.emplace_back();
    mpz_mul(X.back().n, p, r);
    mpz_set_ui(t, 3);
    mpz_powm(X.back().x, t, E, X.back().n);
    P.push_back(p);
  }
  char what[300];
  for (size_t i = 0; i < X.size(); i++) {
    Stage2Params spi;
    if (!compute_stage2_params(spi, req, X[i].n, &err)) { check(false, err.c_str()); continue; }
    Stage2Engine eng(X[i].n, spi);
    Stage2Outcome o = eng.run_pm1(X[i], false, i == 0);
    const bool want = qs[i].second;
    const bool found = o.status == 2 && mpz_cmp(o.factor, P[i]) == 0;
    snprintf(what, sizeof what, "%d-bit N, B1=%.0f, B2=%s, S=%d: p-1 = 2 s q, q = %s %s", (int)mpz_sizeinbase(X[i].n, 2),
             B1, mpz_get_str(nullptr, 10, spi.B2), spi.S, mpz_get_str(nullptr, 10, qs[i].first),
             want ? "found" : "(above B2) not found");
    check(want ? found : o.status == 0, what);
  }
  /* the same as one batch (different n: one at a time; here a batch of the
     same n, the residue of a factor case and random residues) */
  {
    Stage2Params spi;
    compute_stage2_params(spi, req, X[4].n, &err);
    Stage2Engine eng(X[4].n, spi);
    std::vector<Pm1Residue> B(4);
    for (size_t c = 0; c < B.size(); c++) {
      mpz_set(B[c].n, X[4].n);
      if (c == 2) mpz_set(B[c].x, X[4].x);
      else mpz_urandomm(B[c].x, rs, X[4].n);
    }
    std::vector<Stage2Outcome> o = eng.run_batch_pm1(B.data(), B.size(), false, false);
    bool ok = o.size() == 4;
    for (size_t c = 0; ok && c < 4; c++) ok &= c == 2 ? o[c].status == 2 && mpz_cmp(o[c].factor, P[4]) == 0 : o[c].status == 0;
    snprintf(what, sizeof what, "%d-bit N: a batch of 4 with one P-1 hit finds it in the right residue",
             (int)mpz_sizeinbase(X[4].n, 2));
    check(ok, what);
  }
  gmp_randclear(rs);
}

int main(int argc, char **argv) {
  const bool quick = argc > 1 && strcmp(argv[1], "--quick") == 0;
  products_case(400, 1e4, 1, nullptr, nullptr, 0);
  products_case(400, 1e4, 2, nullptr, nullptr, 0);
  products_case(520, 1e4, -3, nullptr, nullptr, 0);
  products_case(700, 2e4, -6, "300000", "2000000", 3);
  if (!quick) {
    products_case(1000, 1e4, -12, nullptr, nullptr, 0);
    products_case(1100, 5e3, 5, nullptr, nullptr, 5);
    if (GPUECM2_MAX_BITS >= 2100) products_case(2100, 3e3, -4, nullptr, nullptr, 0);
  }
  factor_case(400, 1e4, 1, nullptr);
  factor_case(600, 3e4, -6, nullptr);
  if (!quick) factor_case(1000, 1e5, 0, "50000000");
  printf("%s (%d failures)\n", failures ? "FAIL" : "OK", failures);
  return failures != 0;
}
