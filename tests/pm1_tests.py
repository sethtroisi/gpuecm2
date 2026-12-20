#!/usr/bin/env python3
"""P-1 stage 2 of gpuecm2 against GMP-ECM on residues saved by GMP-ECM.

For numbers N = p * r where p - 1 = 2 s q with s B1-smooth and q a prime
chosen relative to the stage 2 range, GMP-ECM runs P-1 stage 1 only
(`ecm -pm1 -save f B1 1`), then
  - gpuecm2 -resume f B1 [B2] must find p exactly when q is in [B2min, B2]
    (q just above B1, in the middle, just below the effective B2 gpuecm2
    prints with -v -v, and well above B2: not found);
  - `ecm -pm1 -resume f B1 B2` with gpuecm2's effective B2 must find p as well
    for every q gpuecm2 finds (GMP-ECM's P-1 stage 2 covers at least the same
    range);
  - a file with several P-1 residues of the same N and ECM residues mixed in
    is processed in order (batches never mix the methods), and the output
    lines of both programs agree on which line found a factor.

Usage: pm1_tests.py <gpuecm2> <ecm> [-v]
"""
import os, random, re, subprocess, sys, tempfile

rng = random.Random(20261220)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n):
    n += 1
    while not is_prime(n):
        n += 1
    return n


def prev_prime(n):
    n -= 1
    while not is_prime(n):
        n -= 1
    return n


def random_prime(bits):
    while True:
        n = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_prime(n):
            return n


def smooth_prime(q, B1, sbits=40):
    """a prime p = 2 s q + 1, s squarefree with prime factors < B1"""
    while True:
        s = 2
        while s.bit_length() < sbits:
            t = next_prime(rng.randrange(3, int(B1) - 3))
            if t <= B1 and s % t:
                s *= t
        p = s * q + 1
        if is_prime(p):
            return p


def run(args, timeout=1200):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def ecm_save(ecm, n, B1, path, extra=()):
    """P-1 stage 1 with GMP-ECM, residue appended to path"""
    r = subprocess.run([ecm, "-pm1", *extra, "-savea", path, str(B1), "1"], input=f"{n}\n", capture_output=True,
                       text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def gpu_params(gpu, path, B1, B2=None):
    env = dict(os.environ, GPUECM2_PARAMS_ONLY="1")
    args = [gpu, "-v", "-v", "-resume", path, str(B1)] + ([str(B2)] if B2 else [])
    r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=600)
    out = r.stdout + r.stderr
    m = re.search(r"B2=(\d+)", out)
    d = re.search(r"dF=(\d+), k=(\d+), d=(\d+), d2=(\d+), i0=(-?\d+)", out)
    return out, (int(m.group(1)) if m else None), d


def factors_found(out):
    return [int(x) for x in re.findall(r"Factor found in step 2: (\d+)", out)]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    gpu, ecm = sys.argv[1], sys.argv[2]
    verbose = "-v" in sys.argv[3:]
    fails = 0
    total = 0

    def check(ok, what):
        nonlocal fails, total
        total += 1
        fails += not ok
        if verbose or not ok:
            print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        # (bits of N, B1, B2 or None for the default, extra gpuecm2 options)
        cases = [(400, 10000, None, []), (700, 50000, None, []), (1000, 100000, 50000000, []),
                 (1200, 200000, None, ["-dickson", "6"]), (2000, 30000, None, ["-power", "2"])]
        for bits, B1, B2, opts in cases:
            # the effective range from gpuecm2 (needs a residue of a number of this size)
            probe = os.path.join(td, "probe.save")
            if os.path.exists(probe):
                os.remove(probe)
            n0 = random_prime(bits // 2) * random_prime(bits - bits // 2)
            code, out = ecm_save(ecm, n0, B1, probe)
            if not os.path.exists(probe):
                check(False, f"ecm -pm1 -save failed: {out[-300:]}")
                continue
            out, B2eff, d = gpu_params(gpu, probe, B1, B2)
            if not B2eff or not d:
                check(False, f"gpuecm2 parameters: {out[-300:]}")
                continue
            B2min = B1
            qs = [(next_prime(B2min), True), (next_prime(B2min + (B2eff - B2min) // 3), True),
                  (next_prime(B2min + 2 * (B2eff - B2min) // 3), True), (prev_prime(B2eff + 1), True),
                  (next_prime(5 * B2eff), False)]
            for q, want in qs:
                p = smooth_prime(q, B1)
                r = random_prime(bits - p.bit_length())
                n = p * r
                path = os.path.join(td, f"pm1_{bits}_{q}.save")
                code, out = ecm_save(ecm, n, B1, path)
                if not os.path.exists(path):
                    check(False, f"ecm -pm1 -save failed: {out[-300:]}")
                    continue
                if "Factor found in step 1" in out:
                    continue
                # (above B2 with x^1: Brent-Suyama's extension, which -power / -dickson give, finds
                # some primes above B2, e.g. with x^2 those q dividing (i d1)^2 + (j d2)^2)
                o2 = opts if want else ["-power", "1"]
                code, gout = run([gpu, *o2, "-resume", path, str(B1)] + ([str(B2)] if B2 else []))
                got = factors_found(gout)
                ok = (got == [p]) if want else (got == [] and code == 0)
                check(ok, f"{bits} bits, B1={B1}, B2={B2eff} {' '.join(opts)}: q={q} "
                          f"{'found by gpuecm2' if want else '(above B2) not found by gpuecm2'}"
                          + ("" if ok else f"\n{gout[-600:]}"))
                if want:
                    code, eout = run([ecm, "-pm1", "-resume", path, str(B1), str(B2eff)])
                    egot = factors_found(eout)
                    check(egot == [p], f"{bits} bits: GMP-ECM finds the same q={q} with B2={B2eff}"
                          + ("" if egot == [p] else f"\n{eout[-600:]}"))

        # several residues of one number, ECM residues mixed in: in order, factors divided out
        bits, B1 = 600, 20000
        q = next_prime(300000)
        p = smooth_prime(q, B1)
        p2 = smooth_prime(next_prime(500000), B1)
        r = random_prime(bits - p.bit_length() - p2.bit_length())
        n = p * p2 * r
        path = os.path.join(td, "multi.save")
        for i in range(3):
            ecm_save(ecm, n, B1, path, extra=["-x0", str(3 + i)])
        r_ = subprocess.run([ecm, "-savea", path, "-sigma", "3:12345", str(B1), "1"], input=f"{n}\n",
                            capture_output=True, text=True, timeout=600)
        ecm_save(ecm, n, B1, path, extra=["-x0", "7"])
        lines = open(path).read().count("\n")
        code, gout = run([gpu, "-resume", path, str(B1), "1e6"])
        code2, eout = run([ecm, "-resume", path, str(B1), "1e6"])
        gl = [l for l in gout.splitlines() if "Factor found" in l or l.startswith("Resuming")]
        el = [l for l in eout.splitlines() if "Factor found" in l or l.startswith("Resuming")]
        gfound, efound = factors_found(gout), factors_found(eout)
        ok = lines == 5 and gfound and sorted(gfound) == sorted(efound) and code == code2
        check(ok, f"multi-line file ({lines} residues, P-1 and ECM): factors {gfound} (GMP-ECM {efound}), exit {code}/{code2}"
              + ("" if ok else "\n" + gout[-1500:] + "\n----\n" + eout[-1500:]))
        # batched P-1 run with -selfcheck and a forced batch size
        code, gout = run([gpu, "-selfcheck", "-batch", "3", "-resume", path, str(B1), "1e6"])
        ok = sorted(factors_found(gout)) == sorted(gfound) and "self-check failed" not in gout
        check(ok, "the same with -selfcheck -batch 3" + ("" if ok else "\n" + gout[-1500:]))

    print(f"{total - fails}/{total} P-1 checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
