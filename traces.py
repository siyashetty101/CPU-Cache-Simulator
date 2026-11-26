"""
traces.py - Benchmark memory-address trace generators (SLO3.4)

Every generator returns a list of byte addresses (4-byte integer elements).

Application kernels
  matmul_naive     : C = A x B with i-j-k loops (column walk through B)
  matmul_tiled     : same product, blocked into TxT tiles (better locality)
  vecadd_conflict  : C[i] = A[i] + B[i] with arrays placed 16 KB apart, so
                     the three streams collide in small low-associativity caches

Synthetic patterns
  sequential       : repeated linear scan of an array (spatial locality)
  strided          : fixed large stride (stresses conflicts + block size)
  random           : uniformly random accesses (worst case locality)
"""

import random

ELEM = 4  # bytes per element (int32)


def sequential(n_bytes=64 * 1024, passes=4):
    return [a for _ in range(passes) for a in range(0, n_bytes, ELEM)]


def strided(array_bytes=32 * 1024, stride=128, repeats=200):
    return [a for _ in range(repeats) for a in range(0, array_bytes, stride)]


def random_access(region=32 * 1024, n=100_000, seed=42):
    rng = random.Random(seed)                      # fixed seed -> reproducible
    return [rng.randrange(0, region // ELEM) * ELEM for _ in range(n)]


def matmul_naive(N=32):
    A, B, C = 0, N * N * ELEM, 2 * N * N * ELEM
    t = []
    for i in range(N):
        for j in range(N):
            for k in range(N):
                t.append(A + (i * N + k) * ELEM)   # read A[i][k]  (row walk)
                t.append(B + (k * N + j) * ELEM)   # read B[k][j]  (column walk)
            t.append(C + (i * N + j) * ELEM)       # write C[i][j]
    return t


def matmul_tiled(N=32, T=8):
    A, B, C = 0, N * N * ELEM, 2 * N * N * ELEM
    t = []
    for ii in range(0, N, T):
        for jj in range(0, N, T):
            for kk in range(0, N, T):
                for i in range(ii, ii + T):
                    for j in range(jj, jj + T):
                        for k in range(kk, kk + T):
                            t.append(A + (i * N + k) * ELEM)
                            t.append(B + (k * N + j) * ELEM)
                            t.append(C + (i * N + j) * ELEM)   # partial-sum update
    return t


def vecadd_conflict(n=2048, gap=16 * 1024, passes=8):
    A, B, C = 0, gap, 2 * gap
    t = []
    for _ in range(passes):
        for i in range(n):
            t.append(A + i * ELEM)
            t.append(B + i * ELEM)
            t.append(C + i * ELEM)
    return t


BENCHMARKS = {
    "sequential": sequential,
    "strided": strided,
    "random": random_access,
    "matmul_naive": matmul_naive,
    "matmul_tiled": matmul_tiled,
    "vecadd_conflict": vecadd_conflict,
}

_cache = {}


def get_trace(name):
    """Generate (once) and return the trace for a benchmark name."""
    if name not in _cache:
        _cache[name] = BENCHMARKS[name]()
    return _cache[name]


if __name__ == "__main__":
    for n in BENCHMARKS:
        t = get_trace(n)
        print(f"{n:16s} {len(t):8d} accesses, max address {max(t):#x}")
