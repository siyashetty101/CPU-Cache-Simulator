# Cache Performance Analyzer (COA Project III)

A Python cache simulator with direct / set-associative / fully-associative mapping,
LRU and FIFO replacement, AMAT computation, six benchmark workloads, a paging and
virtual-memory simulator, and an experiment suite that produces graphs and CSVs.

## Setup
```
pip install matplotlib
python tests.py          # 19 hand-checked tests (should end with "All 19 checks passed")
python demo.py           # short live demo for viva
python experiments.py    # all sweeps, graphs and CSVs -> results/  (about 1 minute)
```
Python 3.8+ is enough. Only `matplotlib` is needed.

## Files
| File | Purpose | SLO |
|---|---|---|
| `cache.py` | `Cache` class: tag/index/offset split, mapping, LRU/FIFO, hit/miss/AMAT, 3C miss classification | 3.1, 3.2 |
| `traces.py` | Benchmark address-trace generators (3 kernels + 3 synthetic patterns) | 3.4 |
| `vmem.py` | Page replacement (FIFO/LRU/OPT) and `VirtualMemory` with page table + TLB | 3.5 |
| `experiments.py` | Runs every sweep, writes graphs and CSVs, picks the recommended configuration | 3.3, 3.6 |
| `tests.py` | Hand-verified test cases | evidence |
| `demo.py` | Printed per-access walkthrough for the presentation | demo |
| `results/` | Graphs (`g*.png`), CSVs, `summary.txt`, test and demo output | deliverables |

## Using the cache class
```python
from cache import Cache
c = Cache(cache_size=8192, block_size=32, associativity=4, policy="LRU")
for addr in my_trace:
    c.access(addr)
print(c.hit_ratio, c.miss_ratio, c.amat)
```
`associativity=1` is direct-mapped, `0` is fully associative.

## Notes and limitations
* Reads and writes are treated the same (no write-back / write-through modelling).
* Only tags are stored, not data, since only hit/miss behaviour is needed.
* Traces are generated from loop address patterns of the kernels, not captured from real binaries.
* The "cost model" AMAT in `experiments.py` uses assumed constants (stated in the file header); the
  "simple" AMAT uses hit time 1 and miss penalty 100 cycles.
* Random seed is fixed (42), so every run reproduces the same numbers.
