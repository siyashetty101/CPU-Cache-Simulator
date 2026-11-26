"""
tests.py - Hand-verified test cases (evidence for the report)

Run:  python tests.py
Each test lists the hand calculation in its comment, then asserts that the
simulator agrees.
"""

import random
from cache import Cache
from vmem import simulate_page_replacement, VirtualMemory, to_page_refs
import traces

passed = 0


def check(name, cond, detail=""):
    global passed
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    assert cond, f"{name} failed {detail}"
    passed += 1


# ---- T1: direct-mapped, 64 B cache, 16 B blocks -> 4 sets (offset 4b, index 2b)
# addr: 0 M | 4 H (same block) | 16 M | 64 M (set 0, evicts block 0) | 0 M | 16 H
c = Cache(64, 16, 1)
res = [c.access(a) for a in [0, 4, 16, 64, 0, 16]]
check("T1 direct-mapped sequence", res == [False, True, False, False, False, True],
      f"-> {c.hits} hits, {c.misses} misses")

# ---- T2: 2-way, 64 B, 16 B blocks -> 2 sets. Blocks 0, 32, 64 all map to set 0.
# Trace 0,32,0,64,32,0
#   LRU : M M H M M M -> 1 hit  | FIFO: M M H M H M -> 2 hits
c = Cache(64, 16, 2, "LRU").run([0, 32, 0, 64, 32, 0])
check("T2a 2-way LRU", (c.hits, c.misses) == (1, 5), f"-> {c.hits}H/{c.misses}M")
c = Cache(64, 16, 2, "FIFO").run([0, 32, 0, 64, 32, 0])
check("T2b 2-way FIFO", (c.hits, c.misses) == (2, 4), f"-> {c.hits}H/{c.misses}M")

# ---- T3: fully associative, 4 blocks, LRU. Trace 0,16,32,48,0,64,16
#   M M M M H M(evict 16) M  -> 1 hit, 6 misses
c = Cache(64, 16, 0).run([0, 16, 32, 48, 0, 64, 16])
check("T3 fully associative LRU", (c.hits, c.misses) == (1, 6), f"-> {c.hits}H/{c.misses}M")
check("T3b num_sets is 1", c.num_sets == 1)

# ---- T4: address split. 1 KB, 32 B block, 2-way -> 16 sets: offset 5b, index 4b
# 0x1234 = 4660 -> offset 20, block 145, index 145 % 16 = 1, tag 145 // 16 = 9
c = Cache(1024, 32, 2)
check("T4 address split", c.split(0x1234) == (9, 1, 20), f"-> {c.split(0x1234)}")

# ---- T5: AMAT. miss ratio 0.1 -> 1 + 0.1 x 100 = 11 cycles
c = Cache(64, 16, 1, hit_time=1, miss_penalty=100)
c.accesses, c.hits, c.misses = 100, 90, 10
check("T5 AMAT formula", abs(c.amat - 11.0) < 1e-9, f"-> {c.amat}")

# ---- T6: sequential 4-byte reads over data far larger than the cache,
# 32 B blocks -> 1 miss per 8 accesses -> hit ratio exactly 7/8
c = Cache(1024, 32, 4).run(range(0, 64 * 1024, 4))
check("T6 spatial locality 7/8", abs(c.hit_ratio - 0.875) < 1e-12, f"-> {c.hit_ratio}")

# ---- T7: 3C classification must add up to total misses on every benchmark
for name in ("matmul_naive", "vecadd_conflict", "strided"):
    c = Cache(4096, 32, 1, classify=True).run(traces.get_trace(name))
    check(f"T7 3C sums to misses ({name})",
          c.compulsory + c.capacity + c.conflict == c.misses,
          f"-> {c.compulsory}+{c.capacity}+{c.conflict}={c.misses}")

# ---- T8: direct-mapped conflict. 2 blocks 1 KB apart ping-pong in a 1 KB DM cache:
# every access misses, but a 2-way cache of same size hits after the first two.
ping = [0, 1024] * 50
dm = Cache(1024, 32, 1).run(ping)
tw = Cache(1024, 32, 2).run(ping)
check("T8 conflict misses DM vs 2-way", dm.hits == 0 and tw.hits == 98,
      f"-> DM {dm.hits} hits, 2-way {tw.hits} hits")

# ---- T9: Belady's anomaly string. FIFO: 3 frames=9 faults, 4 frames=10 faults
belady = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
f3 = simulate_page_replacement(belady, 3, "FIFO")
f4 = simulate_page_replacement(belady, 4, "FIFO")
check("T9 Belady anomaly (FIFO)", (f3, f4) == (9, 10), f"-> 3 frames {f3}, 4 frames {f4}")

# ---- T10: textbook string, 3 frames: FIFO 15, LRU 12, OPT 9
tb = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]
r = {p: simulate_page_replacement(tb, 3, p) for p in ("FIFO", "LRU", "OPT")}
check("T10 textbook FIFO/LRU/OPT", r == {"FIFO": 15, "LRU": 12, "OPT": 9}, f"-> {r}")

# ---- T11: OPT never worse than LRU/FIFO; LRU monotonic in frames
refs = to_page_refs(traces.get_trace("matmul_naive"), 256)
prev = None
ok = True
for fr in (4, 8, 16, 32):
    o = simulate_page_replacement(refs, fr, "OPT")
    l = simulate_page_replacement(refs, fr, "LRU")
    ff = simulate_page_replacement(refs, fr, "FIFO")
    ok &= o <= l and o <= ff
    if prev is not None:
        ok &= l <= prev
    prev = l
check("T11 OPT <= LRU,FIFO and LRU improves with frames", ok)

# ---- T12: VirtualMemory fault count equals the reference-string simulator
rng = random.Random(1)
addrs = [rng.randrange(0, 64 * 256) for _ in range(5000)]
for pol in ("FIFO", "LRU"):
    vm = VirtualMemory(page_size=256, num_frames=8, policy=pol).run(addrs)
    ref = simulate_page_replacement(to_page_refs(addrs, 256), 8, pol)
    check(f"T12 VirtualMemory == simulator ({pol})", vm.page_faults == ref,
          f"-> {vm.page_faults} faults")

# ---- T13: address translation. page 256 B, first touch of page 5 -> frame 0
vm = VirtualMemory(page_size=256, num_frames=2, policy="LRU", tlb_entries=2)
pa, ev = vm.translate(5 * 256 + 17)
check("T13 translation + page fault", (pa, ev) == (17, "PAGE FAULT"), f"-> {pa}, {ev}")
pa, ev = vm.translate(5 * 256 + 99)
check("T13b TLB hit", (pa, ev) == (99, "TLB HIT"), f"-> {pa}, {ev}")

print(f"\nAll {passed} checks passed.")
