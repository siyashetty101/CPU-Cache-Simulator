"""
cache.py - Configurable CPU cache simulator (SLO3.1, SLO3.2)

Supports
  * Direct-mapped        -> associativity = 1
  * N-way set-associative -> associativity = N
  * Fully associative     -> associativity = 0  (or == number of blocks)
  * Replacement policies  -> LRU, FIFO
  * Metrics               -> hit ratio, miss ratio, AMAT
  * Optional 3C miss classification (compulsory / capacity / conflict)

Address layout (byte addresses):

        | ........ TAG ........ | ..... INDEX ..... | .... OFFSET .... |
                                   log2(num_sets)       log2(block_size)

Only tags are stored (no data) because we only care about hits and misses.
Reads and writes are treated identically (no write policy is modelled).
"""

from collections import OrderedDict
import math


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


class Cache:
    def __init__(self, cache_size, block_size, associativity=1, policy="LRU",
                 hit_time=1.0, miss_penalty=100.0, classify=False):
        """
        cache_size    : total capacity in bytes (power of 2)
        block_size    : block / line size in bytes (power of 2)
        associativity : 1 = direct-mapped, N = N-way, 0 = fully associative
        policy        : "LRU" or "FIFO"
        hit_time      : cache hit time in cycles
        miss_penalty  : extra cycles on a miss
        classify      : if True, split misses into compulsory/capacity/conflict
        """
        if not (_is_pow2(cache_size) and _is_pow2(block_size)):
            raise ValueError("cache_size and block_size must be powers of 2")
        if block_size > cache_size:
            raise ValueError("block_size cannot exceed cache_size")
        policy = policy.upper()
        if policy not in ("LRU", "FIFO"):
            raise ValueError("policy must be LRU or FIFO")

        self.cache_size = cache_size
        self.block_size = block_size
        self.num_blocks = cache_size // block_size
        if associativity in (0, None, "full"):
            associativity = self.num_blocks
        if not _is_pow2(associativity) or associativity > self.num_blocks:
            raise ValueError("associativity must be a power of 2 and <= number of blocks")

        self.associativity = associativity
        self.num_sets = self.num_blocks // associativity
        self.policy = policy
        self.hit_time = hit_time
        self.miss_penalty = miss_penalty
        self.classify = classify

        self.offset_bits = int(math.log2(block_size))
        self.index_bits = int(math.log2(self.num_sets))

        # one OrderedDict per set: key = tag, order = replacement order
        # (first item = next victim)
        self.sets = [OrderedDict() for _ in range(self.num_sets)]
        self.reset_stats()

        if classify:
            self._seen = set()                # every block ever touched
            self._shadow = OrderedDict()      # fully-associative LRU of same size

    # ------------------------------------------------------------------ stats
    def reset_stats(self):
        self.accesses = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.compulsory = 0
        self.capacity = 0
        self.conflict = 0

    @property
    def hit_ratio(self):
        return self.hits / self.accesses if self.accesses else 0.0

    @property
    def miss_ratio(self):
        return self.misses / self.accesses if self.accesses else 0.0

    @property
    def amat(self):
        """Average Memory Access Time = hit time + miss ratio x miss penalty."""
        return self.hit_time + self.miss_ratio * self.miss_penalty

    def stats(self):
        d = {
            "cache_size": self.cache_size, "block_size": self.block_size,
            "associativity": self.associativity, "num_sets": self.num_sets,
            "policy": self.policy, "accesses": self.accesses,
            "hits": self.hits, "misses": self.misses,
            "evictions": self.evictions,
            "hit_ratio": self.hit_ratio, "miss_ratio": self.miss_ratio,
            "amat": self.amat,
        }
        if self.classify:
            d.update(compulsory=self.compulsory, capacity=self.capacity,
                     conflict=self.conflict)
        return d

    # --------------------------------------------------------------- address
    def split(self, addr):
        """Return (tag, index, offset) for a byte address."""
        offset = addr & (self.block_size - 1)
        block = addr >> self.offset_bits
        index = block & (self.num_sets - 1)
        tag = block >> self.index_bits
        return tag, index, offset

    # ---------------------------------------------------------------- access
    def access(self, addr):
        """Simulate one memory access. Returns True on hit, False on miss."""
        block = addr >> self.offset_bits
        index = block & (self.num_sets - 1)
        tag = block >> self.index_bits
        s = self.sets[index]
        self.accesses += 1

        if self.classify:                       # shadow fully-associative LRU cache
            shadow_hit = block in self._shadow
            if shadow_hit:
                self._shadow.move_to_end(block)
            else:
                if len(self._shadow) >= self.num_blocks:
                    self._shadow.popitem(last=False)
                self._shadow[block] = None

        if tag in s:                            # ---- HIT
            self.hits += 1
            if self.policy == "LRU":
                s.move_to_end(tag)              # most recently used goes last
            return True

        self.misses += 1                        # ---- MISS
        if self.classify:
            if block not in self._seen:
                self.compulsory += 1
            elif not shadow_hit:
                self.capacity += 1
            else:
                self.conflict += 1
            self._seen.add(block)

        if len(s) >= self.associativity:        # set full -> evict first item
            s.popitem(last=False)
            self.evictions += 1
        s[tag] = None
        return False

    def run(self, trace):
        for addr in trace:
            self.access(addr)
        return self

    def access_verbose(self, addr):
        """Like access() but also returns the address breakdown (for demos)."""
        tag, index, offset = self.split(addr)
        hit = self.access(addr)
        return {"addr": addr, "tag": tag, "index": index, "offset": offset,
                "result": "HIT" if hit else "MISS"}

    def __repr__(self):
        kind = ("direct-mapped" if self.associativity == 1 else
                "fully associative" if self.num_sets == 1 else
                f"{self.associativity}-way set-associative")
        return (f"Cache({self.cache_size}B, {self.block_size}B blocks, {kind}, "
                f"{self.num_sets} sets, {self.policy})")


if __name__ == "__main__":
    c = Cache(1024, 32, 2)
    print(c)
    c.run(range(0, 4096, 4))
    print(c.stats())
