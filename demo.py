"""
demo.py - Short live demo for the viva / presentation.

Run:  python demo.py
Shows (1) a per-access hit/miss table with tag|index|offset,
      (2) the same trace on direct / 2-way / fully-associative caches,
      (3) demand paging with address translation and a TLB.
"""

from cache import Cache
from vmem import VirtualMemory


def show(cache, trace):
    print(f"\n{cache}")
    print(f"{'addr':>6} {'binary':>14} {'tag':>4} {'idx':>4} {'off':>4}  result")
    for a in trace:
        r = cache.access_verbose(a)
        print(f"{a:>6} {a:>14b} {r['tag']:>4} {r['index']:>4} {r['offset']:>4}  {r['result']}")
    print(f"hits={cache.hits} misses={cache.misses} hit ratio={cache.hit_ratio:.2f} "
          f"AMAT={cache.amat:.1f} cycles")


trace = [0, 4, 16, 64, 0, 16, 32, 96, 0]

print("=" * 66)
print("PART 1 - same trace, three mapping techniques (64 B cache, 16 B blocks)")
print("=" * 66)
show(Cache(64, 16, 1), trace)     # direct-mapped
show(Cache(64, 16, 2), trace)     # 2-way set associative
show(Cache(64, 16, 0), trace)     # fully associative

print("\n" + "=" * 66)
print("PART 2 - virtual memory: 256 B pages, 2 frames, LRU, 2-entry TLB")
print("=" * 66)
vm = VirtualMemory(page_size=256, num_frames=2, policy="LRU", tlb_entries=2)
print(f"{'virtual':>8} {'-> physical':>12}  event")
for va in [10, 20, 300, 310, 600, 15, 700, 305]:
    pa, ev = vm.translate(va)
    print(f"{va:>8} {pa:>12}  {ev}")
print(vm.stats())
