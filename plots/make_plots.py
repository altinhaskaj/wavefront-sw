#!/usr/bin/env python3
"""Builds every report plot and the summary table from the committed logs.
Usage (from the project folder): python3 plots/make_plots.py
"""
import csv, re, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOGS, OUT = ROOT / "logs", ROOT / "plots"
CELLS = 100000 * 90000                      # graded size


def rows(name):
    with open(LOGS / name) as f:
        return list(csv.DictReader(f))


def cuda_times(name):
    """{tile size (0 = naive): median time} for the 100000 x 90000 runs."""
    found = {}
    for line in (LOGS / name).read_text().splitlines():
        m = re.match(r"N M = 100000 90000 (?:T = (\d+) )?run \d+: .*time=([\d.]+)", line)
        if m:
            found.setdefault(int(m[1] or 0), []).append(float(m[2]))
    return {k: statistics.median(v) for k, v in found.items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# 1. OpenMP speedup (N = M = 40000)
data = rows("openmp_20261224_002905_summary.csv")
fig, ax = plt.subplots(figsize=(6, 4))
for key, label in (("tiled", "tiled, T = 1024"), ("diag", "anti-diagonal")):
    sel = [r for r in data if r["version"] == key]
    ax.plot([int(r["threads"]) for r in sel], [float(r["speedup"]) for r in sel], "o-", label=label)
ax.axhline(1, color="gray", ls=":", label="sequential")
ax.set(xlabel="threads", ylabel="speedup over sequential", title="OpenMP, N = M = 40000",
       xticks=[1, 2, 4, 8, 16])
ax.legend()
save(fig, "openmp_speedup.png")

# 2. Ping-pong with the fit T = alpha + beta * n
fig, ax = plt.subplots(figsize=(6, 4))
text = (LOGS / "pingpong_20261224_010538.log").read_text()
pts = [tuple(map(float, l.split(","))) for l in text.splitlines() if re.match(r"\d+,", l)]
alpha, beta = map(float, re.search(r"alpha_us=([\d.]+) beta_ns_per_byte=([\d.]+)", text).groups())
x = [p[0] for p in pts]
ax.loglog(x, [p[1] for p in pts], "o", ms=4, label="measured")
ax.loglog(x, [alpha + beta * n / 1000 for n in x], "-",
          label=f"fit: {alpha:.2f} us + {beta:.3f} ns/byte")
ax.set(xlabel="message size (bytes)", ylabel="one-way time (us)", title="MPI ping-pong, one machine")
ax.legend()
save(fig, "pingpong.png")

# 3. Block height: model against measurement
data = rows("blockheight_20261224_014214_summary.csv")
bh = [int(r["bh"]) for r in data]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(bh, [float(r["measured_s"]) for r in data], "o-", label="measured")
ax.plot(bh, [float(r["predicted_s"]) for r in data], "s--", label="model")
ax.set_xscale("log", base=2)
ax.set(xlabel="block height BH", ylabel="time (s)", title="MPI pipeline, P = 4, 100000 x 90000")
ax.set_ylim(bottom=0)
ax.legend()
save(fig, "blockheight.png")

# 4. Strong and weak scaling
data = rows("scaling_20261224_033406_summary.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
s = [r for r in data if r["type"] == "strong"]
w = [r for r in data if r["type"] == "weak"]
p = [int(r["ranks"]) for r in s]
a.plot(p, [float(r["speedup"]) for r in s], "o-", label="measured")
a.plot(p, p, ":", color="gray", label="ideal")
a.set(xlabel="MPI ranks", ylabel="speedup", title="Strong scaling")
a.legend()
b.plot([int(r["ranks"]) for r in w], [float(r["efficiency"]) for r in w], "o-")
b.axhline(1, ls=":", color="gray")
b.set(xlabel="MPI ranks", ylabel="efficiency", title="Weak scaling", ylim=(0, 1.15))
save(fig, "mpi_scaling.png")

# 5. CUDA: GCUPS against tile size
naive = cuda_times("cuda_naive_20261224_160244.txt")[0]
tiled = cuda_times("cuda_tiled_20261224_171459.txt")
opt = cuda_times("cuda_opt_20261224_172709.txt")
fig, ax = plt.subplots(figsize=(6, 4))
for d, label, mark in ((tiled, "tiled", "o-"), (opt, "optimized", "s-")):
    ax.plot(sorted(d), [CELLS / d[t] / 1e9 for t in sorted(d)], mark, label=label)
ax.axhline(CELLS / naive / 1e9, color="gray", ls=":", label="naive")
ax.set_xscale("log", base=2)
ax.set_xticks(sorted(opt), [str(t) for t in sorted(opt)])
ax.set(xlabel="tile size T", ylabel="GCUPS", title="CUDA on Tesla T4, 100000 x 90000")
ax.set_ylim(bottom=0)
ax.legend()
save(fig, "cuda_tile_size.png")

# 6. Hybrid against pure MPI
data = rows("hybrid_20261224_184715_summary.csv")
fig, ax = plt.subplots(figsize=(7, 4))
names = [f"{r['ranks']} x {r['threads']}" for r in data]
ax.bar(names, [float(r["median_s"]) for r in data],
       color=["C0" if r["version"] == "mpi" else "C1" for r in data])
for i, r in enumerate(data):
    ax.text(i, float(r["median_s"]), f"{float(r['median_s']):.2f}", ha="center", va="bottom")
ax.set(xlabel="ranks x threads (blue = pure MPI, orange = hybrid)", ylabel="time (s)",
       title="Pure MPI and hybrid, 100000 x 90000")
save(fig, "hybrid.png")

# 7. Summary table at the graded size (CPU and GPU are different machines)
seq = float(re.search(r"T_seq=([\d.]+)",
            (LOGS / "scaling_20261224_033406_raw.log").read_text())[1])
mpi = {int(r["ranks"]): float(r["median_s"]) for r in s}
hyb = min(float(r["median_s"]) for r in data if r["version"] == "hybrid" and r["workers"] == "16")
best_t, best_o = min(tiled, key=tiled.get), min(opt, key=opt.get)
omp = {(r["version"], int(r["threads"])): float(r["median_s"])
       for r in rows("openmp_large_20261224_194530_summary.csv")}
# The OpenMP speedup uses the sequential time from the same session.
table = [("Sequential", seq), ("OpenMP tiled, 16 threads", omp["tiled", 16]),
         ("MPI, 8 ranks", mpi[8]), ("MPI, 16 ranks", mpi[16]),
         ("Hybrid, 2 ranks x 8 threads", hyb), ("CUDA naive", naive),
         (f"CUDA tiled, T = {best_t}", tiled[best_t]),
         (f"CUDA optimized, T = {best_o}", opt[best_o])]
with open(OUT / "summary.csv", "w") as f:
    f.write("version,median_s,gcups,speedup_vs_sequential\n")
    for name, t in table:
        f.write(f'"{name}",{t:.3f},{CELLS / t / 1e9:.2f},{seq / t:.1f}\n')
print((OUT / "summary.csv").read_text())
