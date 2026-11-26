"""
experiments.py - Runs every experiment, writes CSVs + graphs into results/
(SLO3.3, SLO3.4, SLO3.5, SLO3.6)

Run:  python experiments.py        (takes about 2-3 minutes)

AMAT models
  simple : hit_time = 1 cycle, miss_penalty = 100 cycles (assignment formula)
  model  : illustrative hardware-cost model so bigger/more-associative caches
           are not "free":
              hit_time     = 1 + 0.10*log2(size/1KB) + 0.10*log2(assoc)   cycles
              miss_penalty = 80 + block_size/8                            cycles
           (the constants are assumptions, not measurements)
"""

import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import traces
from cache import Cache
from vmem import simulate_page_replacement, to_page_refs, VirtualMemory

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

KB = 1024
BENCH = ["sequential", "strided", "random", "matmul_naive", "matmul_tiled", "vecadd_conflict"]
LABEL = {"sequential": "Sequential scan", "strided": "Strided (128 B)",
         "random": "Random", "matmul_naive": "Matmul (naive)",
         "matmul_tiled": "Matmul (tiled)", "vecadd_conflict": "Vector add (conflicting)"}
MARK = dict(zip(BENCH, "osd^vP"))
APPS = ["matmul_naive", "matmul_tiled", "vecadd_conflict"]   # real kernels used for the recommendation

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


# ------------------------------------------------------------------ core
ALL = {}   # (bench, size, block, assoc, policy) -> result dict


def hit_time_model(size, assoc, num_blocks):
    a = num_blocks if assoc == 0 else assoc
    return 1 + 0.10 * math.log2(size / KB) + 0.10 * math.log2(a)


def miss_penalty_model(block):
    return 80 + block / 8


def run(bench, size, block, assoc, policy="LRU"):
    key = (bench, size, block, assoc, policy)
    if key not in ALL:
        c = Cache(size, block, assoc, policy)
        for a in traces.get_trace(bench):
            c.access(a)
        ht = hit_time_model(size, assoc, c.num_blocks)
        mp = miss_penalty_model(block)
        ALL[key] = {
            "benchmark": bench, "cache_size": size, "block_size": block,
            "associativity": c.associativity, "policy": policy,
            "accesses": c.accesses, "hits": c.hits, "misses": c.misses,
            "hit_ratio": c.hit_ratio, "miss_ratio": c.miss_ratio,
            "amat_simple": 1 + c.miss_ratio * 100,
            "amat_model": ht + c.miss_ratio * mp,
        }
    return ALL[key]


def save(fig, name):
    path = os.path.join(RES, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("  saved", name)


def line_plot(xs, series, xlabel, ylabel, title, name, xticklabels=None, logx=True, ylim=None):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for b in BENCH:
        ax.plot(xs, series[b], marker=MARK[b], label=LABEL[b])
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(xticklabels or [str(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8)
    save(fig, name)


# ================================================== Experiment 1: cache size
def exp_cache_size():
    print("Exp 1: hit ratio vs cache size (4-way, 32 B blocks, LRU)")
    sizes = [1, 2, 4, 8, 16, 32, 64]
    ser = {b: [run(b, s * KB, 32, 4)["hit_ratio"] for s in sizes] for b in BENCH}
    line_plot(sizes, ser, "Cache size (KB)", "Hit ratio",
              "Hit ratio vs cache size (4-way, 32 B blocks)",
              "g1_hit_vs_cache_size.png", [f"{s}" for s in sizes], ylim=(0, 1.02))
    return sizes, ser


# ================================================== Experiment 2: block size
def exp_block_size():
    print("Exp 2: hit ratio vs block size (8 KB, 4-way, LRU)")
    blocks = [8, 16, 32, 64, 128, 256]
    ser = {b: [run(b, 8 * KB, bl, 4)["hit_ratio"] for bl in blocks] for b in BENCH}
    line_plot(blocks, ser, "Block size (bytes)", "Hit ratio",
              "Hit ratio vs block size (8 KB, 4-way)", "g2_hit_vs_block_size.png",
              ylim=(0, 1.02))
    return blocks, ser



# ============================ Experiment 2b: cache pollution with big blocks
def exp_block_pollution():
    print("Exp 2b: block-size 'pollution' effect (tiled matmul, small caches)")
    blocks = [8, 16, 32, 64, 128, 256]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for size in (512, 1024, 2048, 8192):
        vals = [run("matmul_tiled", size, bl, min(4, size // bl))["hit_ratio"] for bl in blocks]
        label = f"{size} B" if size < 1024 else f"{size // KB} KB"
        ax.plot(blocks, vals, marker="o", label=f"{label} cache")
    ax.set_xscale("log", base=2); ax.set_xticks(blocks); ax.set_xticklabels(blocks)
    ax.minorticks_off()
    ax.set_xlabel("Block size (bytes)"); ax.set_ylabel("Hit ratio")
    ax.set_title("Cache pollution: tiled matmul, small caches (up to 4-way)")
    ax.legend(fontsize=8)
    save(fig, "g2b_block_pollution.png")

# ================================================== Experiment 3: mapping
def exp_mapping():
    print("Exp 3: mapping techniques (8 KB, 32 B blocks, LRU)")
    configs = [("Direct", 1), ("2-way", 2), ("4-way", 4), ("8-way", 8), ("Fully assoc.", 0)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.16
    table = {}
    for ci, (nm, a) in enumerate(configs):
        vals = [run(b, 8 * KB, 32, a)["hit_ratio"] for b in BENCH]
        table[nm] = vals
        ax.bar([i + (ci - 2) * w for i in range(len(BENCH))], vals, w, label=nm)
    ax.set_xticks(range(len(BENCH)))
    ax.set_xticklabels([LABEL[b].replace(" (", "\n(") for b in BENCH], fontsize=8)
    ax.set_ylabel("Hit ratio"); ax.set_ylim(0, 1.08)
    ax.set_title("Mapping technique comparison (8 KB cache, 32 B blocks)")
    ax.legend(ncol=5, fontsize=8, loc="upper center")
    save(fig, "g3_mapping_comparison.png")
    return table


# ================================================== Experiment 4: AMAT
def exp_amat():
    print("Exp 4: AMAT vs cache size (4-way, 32 B blocks)")
    sizes = [1, 2, 4, 8, 16, 32, 64]
    simple = {b: [run(b, s * KB, 32, 4)["amat_simple"] for s in sizes] for b in BENCH}
    model = {b: [run(b, s * KB, 32, 4)["amat_model"] for s in sizes] for b in BENCH}
    line_plot(sizes, simple, "Cache size (KB)", "AMAT (cycles)",
              "AMAT vs cache size - simple model (hit 1, penalty 100)",
              "g4a_amat_simple.png", [str(s) for s in sizes])
    line_plot(sizes, model, "Cache size (KB)", "AMAT (cycles)",
              "AMAT vs cache size - cost model (size-dependent hit time)",
              "g4b_amat_model.png", [str(s) for s in sizes])
    return sizes, simple, model


# ================================================== Experiment 5: LRU vs FIFO
def exp_policy():
    print("Exp 5: LRU vs FIFO (1 KB, 32 B blocks, 2-way)")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    w = 0.38
    lru = [run(b, 1 * KB, 32, 2, "LRU")["hit_ratio"] for b in BENCH]
    fifo = [run(b, 1 * KB, 32, 2, "FIFO")["hit_ratio"] for b in BENCH]
    ax.bar([i - w / 2 for i in range(len(BENCH))], lru, w, label="LRU")
    ax.bar([i + w / 2 for i in range(len(BENCH))], fifo, w, label="FIFO")
    ax.set_xticks(range(len(BENCH)))
    ax.set_xticklabels([LABEL[b].replace(" (", "\n(") for b in BENCH], fontsize=8)
    ax.set_ylabel("Hit ratio"); ax.set_ylim(0, 1.05)
    ax.set_title("Replacement policy: LRU vs FIFO (1 KB, 2-way, 32 B blocks)")
    ax.legend()
    save(fig, "g5_lru_vs_fifo.png")
    return lru, fifo


# ================================================== Experiment 6: 3C misses
def exp_3c():
    print("Exp 6: 3C miss breakdown (4 KB direct-mapped, 32 B blocks)")
    rows = []
    for b in BENCH:
        c = Cache(4 * KB, 32, 1, classify=True)
        c.run(traces.get_trace(b))
        n = c.accesses
        rows.append((b, c.compulsory / n, c.capacity / n, c.conflict / n))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = range(len(rows))
    comp = [r[1] for r in rows]; cap = [r[2] for r in rows]; con = [r[3] for r in rows]
    ax.bar(xs, comp, label="Compulsory")
    ax.bar(xs, cap, bottom=comp, label="Capacity")
    ax.bar(xs, con, bottom=[a + b for a, b in zip(comp, cap)], label="Conflict")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABEL[r[0]].replace(" (", "\n(") for r in rows], fontsize=8)
    ax.set_ylabel("Misses as fraction of all accesses")
    ax.set_title("Miss classification (4 KB direct-mapped, 32 B blocks)")
    ax.legend()
    save(fig, "g6_miss_breakdown.png")
    return rows


# ================================================== Experiment 7: heatmap
def exp_heatmap():
    print("Exp 7: heatmap size x block (matmul naive, 4-way)")
    sizes = [1, 2, 4, 8, 16, 32]
    blocks = [16, 32, 64, 128]
    data = [[run("matmul_naive", s * KB, bl, 4)["hit_ratio"] for bl in blocks] for s in sizes]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    im = ax.imshow(data, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto", origin="lower")
    ax.grid(False)
    ax.set_xticks(range(len(blocks))); ax.set_xticklabels(blocks)
    ax.set_yticks(range(len(sizes))); ax.set_yticklabels([f"{s} KB" for s in sizes])
    ax.set_xlabel("Block size (bytes)"); ax.set_ylabel("Cache size")
    ax.set_title("Hit ratio heatmap - naive matmul (4-way)")
    for i in range(len(sizes)):
        for j in range(len(blocks)):
            ax.text(j, i, f"{data[i][j]:.3f}", ha="center", va="center",
                    color="white" if data[i][j] < 0.8 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Hit ratio")
    save(fig, "g7_heatmap_matmul.png")


# ================================================== Experiment 8: recommend
def exp_recommend():
    print("Exp 8: configuration search for recommendation")
    sizes = [1, 2, 4, 8, 16, 32, 64]
    blocks = [16, 32, 64, 128]
    assocs = [1, 2, 4, 8]
    rows = []
    for s in sizes:
        for bl in blocks:
            for a in assocs:
                vals = [run(b, s * KB, bl, a) for b in APPS]
                rows.append({
                    "cache_kb": s, "block": bl, "assoc": a,
                    "avg_hit_ratio": sum(v["hit_ratio"] for v in vals) / len(vals),
                    "avg_amat_model": sum(v["amat_model"] for v in vals) / len(vals),
                })
    rows.sort(key=lambda r: r["avg_amat_model"])
    with open(os.path.join(RES, "recommendation_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    best_by_size = {}
    for r in rows:
        best_by_size.setdefault(r["cache_kb"], r)
    # AMAT vs size using the best config at each size
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ss = sorted(best_by_size)
    ax.plot(ss, [best_by_size[s]["avg_amat_model"] for s in ss], marker="o")
    for s in ss:
        r = best_by_size[s]
        ax.annotate(f"{r['assoc']}-way\n{r['block']}B", (s, r["avg_amat_model"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
    ax.set_xscale("log", base=2); ax.set_xticks(ss); ax.set_xticklabels([str(s) for s in ss])
    ax.minorticks_off()
    ax.set_xlabel("Cache size (KB)"); ax.set_ylabel("Average AMAT over 3 application kernels (cycles)")
    ax.set_title("Best configuration at each cache size (cost model)")
    ax.margins(y=0.2)
    save(fig, "g8_best_config_per_size.png")
    return rows, best_by_size


# ================================================== Experiment 9: paging
def exp_paging():
    print("Exp 9: paging / virtual memory")
    page = 256
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (nm, tr) in zip(axes, [("Matmul (naive)", traces.get_trace("matmul_naive")),
                                   ("Random", traces.get_trace("random"))]):
        refs = to_page_refs(tr, page)
        frames = [2, 4, 8, 12, 16, 18, 20, 24, 32, 48] if nm.startswith("Matmul") else \
                 [2, 4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128]
        for pol in ("FIFO", "LRU", "OPT"):
            fr = [simulate_page_replacement(refs, f, pol) / len(tr) for f in frames]
            out[(nm, pol)] = list(zip(frames, [x * len(tr) for x in fr]))
            ax.plot(frames, fr, marker="o", label=pol)
        ax.set_xlabel("Physical frames (256 B pages)")
        ax.set_ylabel("Page-fault rate (faults / memory access)")
        ax.set_title(f"Page faults vs frames - {nm}")
        ax.set_yscale("log")
        ax.legend()
    save(fig, "g9_page_faults_vs_frames.png")

    # Belady's anomaly
    s = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
    fr = [1, 2, 3, 4, 5, 6]
    fifo = [simulate_page_replacement(s, f, "FIFO") for f in fr]
    lru = [simulate_page_replacement(s, f, "LRU") for f in fr]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(fr, fifo, marker="o", label="FIFO (anomaly at 3 -> 4)")
    ax.plot(fr, lru, marker="s", label="LRU")
    ax.set_xlabel("Number of frames"); ax.set_ylabel("Page faults")
    ax.set_title("Belady's anomaly: 1,2,3,4,1,2,5,1,2,3,4,5")
    ax.legend()
    save(fig, "g10_belady_anomaly.png")
    out["belady"] = (fr, fifo, lru)

    # TLB / page size effect for naive matmul with 16 frames' worth of memory (4 KB)
    rows = []
    for ps in (64, 128, 256, 512, 1024):
        for pol in ("FIFO", "LRU"):
            vm = VirtualMemory(page_size=ps, num_frames=4096 // ps, policy=pol,
                               tlb_entries=8).run(traces.get_trace("matmul_naive"))
            st = vm.stats(); st.update(page_size=ps, frames=4096 // ps, policy=pol)
            rows.append(st)
    out["vm_rows"] = rows
    return out


# ================================================== CSV dumps
def dump_csvs(paging):
    rows = sorted(ALL.values(), key=lambda r: (r["benchmark"], r["cache_size"],
                                               r["block_size"], r["associativity"], r["policy"]))
    with open(os.path.join(RES, "cache_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"  cache_results.csv ({len(rows)} rows)")

    with open(os.path.join(RES, "paging_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trace", "policy", "frames", "page_faults"])
        for (nm, pol), pts in [(k, v) for k, v in paging.items() if isinstance(k, tuple)]:
            for fr, fl in pts:
                w.writerow([nm, pol, fr, int(round(fl))])
    with open(os.path.join(RES, "vm_tlb_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paging["vm_rows"][0].keys()))
        w.writeheader(); w.writerows(paging["vm_rows"])


def main():
    print("Generating traces...")
    for b in BENCH:
        print(f"  {b:16s} {len(traces.get_trace(b)):7d} accesses")
    exp_cache_size(); exp_block_size(); exp_block_pollution(); exp_mapping(); exp_amat(); exp_policy()
    exp_3c(); exp_heatmap()
    rows, best = exp_recommend()
    paging = exp_paging()
    dump_csvs(paging)

    # human-readable summary
    with open(os.path.join(RES, "summary.txt"), "w") as f:
        f.write("TOP 10 CONFIGURATIONS (lowest average AMAT over matmul naive/tiled + vecadd, cost model)\n")
        for r in rows[:10]:
            f.write(f"  {r['cache_kb']:3d} KB  {r['block']:3d} B  {r['assoc']}-way   "
                    f"AMAT {r['avg_amat_model']:.3f}  hit {r['avg_hit_ratio']:.4f}\n")
        top = rows[0]
        knee = min((r for r in rows if r["avg_amat_model"] <= 1.10 * top["avg_amat_model"]),
                   key=lambda r: (r["cache_kb"], r["avg_amat_model"]))
        f.write(f"\nKNEE (smallest cache within 10% of best AMAT): {knee['cache_kb']} KB, "
                f"{knee['assoc']}-way, {knee['block']} B blocks, AMAT {knee['avg_amat_model']:.3f}, "
                f"hit {knee['avg_hit_ratio']:.4f}\n")
        f.write("\nBEST CONFIG PER CACHE SIZE\n")
        for s, r in sorted(best.items()):
            f.write(f"  {s:3d} KB -> {r['assoc']}-way, {r['block']} B blocks, "
                    f"AMAT {r['avg_amat_model']:.3f}, hit {r['avg_hit_ratio']:.4f}\n")
    print("Done. See results/summary.txt")


if __name__ == "__main__":
    main()
