"""
Generate benchmark figures for the HPC InSAR pipeline report.

Produces six plots saved to results/figures/:
  1. worker_scaling.png   — wall time + parallel efficiency vs. CPU count
  2. backends.png         — numpy / numba / gpu bar chart
  3. schedulers.png       — multiprocessing vs. Dask schedulers
  4. multinode.png        — SLURM array vs. Dask distributed
  5. profile_breakdown.png — top functions by self-time from cProfile
  6. validation.png       — backend-equivalence + coherence histogram

Author: Eshanta Mishra (GitHub: @eshntmshra)

"""

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

BENCH = Path("results/bench")
OUT   = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

# ---------- helpers ----------------------------------------------------------

def last_run(csv_path):
    """Return the last (deduplicated) row per run_name from a CSV."""
    df = pd.read_csv(csv_path)
    return df.groupby("run_name", sort=False).last().reset_index()


def savefig(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved {path}")
    plt.close(fig)


def annotate_bars(ax, bars, values, fmt="{:.1f}s", dy=1.5):
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + dy,
                fmt.format(v), ha="center", va="bottom", fontsize=10)


# ---------- 1. worker scaling ------------------------------------------------

def plot_worker_scaling():
    df = pd.read_csv(BENCH / "workers/all.csv")
    df["cores"] = df["run_name"].str.extract(r"n(\d+)").astype(int)
    df = df.sort_values("cores").reset_index(drop=True)

    t_base = df.loc[df["cores"] == 1, "duration_sec"].values[0]
    df["speedup"]    = t_base / df["duration_sec"]
    df["efficiency"] = df["speedup"] / df["cores"]

    fig, (ax_t, ax_e) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)

    # top: wall time + ideal 1/N curve
    ideal_time = t_base / df["cores"]
    ax_t.plot(df["cores"], df["duration_sec"], "o-", color="steelblue", label="Measured")
    ax_t.plot(df["cores"], ideal_time, ":", color="gray", label="Ideal (t₁/N)")
    ax_t.set_ylabel("Wall time (s)")
    ax_t.set_yscale("log")
    ax_t.legend(loc="upper right")
    ax_t.set_title("Strong scaling — multilook stage (numpy backend, single node)")
    ax_t.grid(alpha=0.3, which="both")

    # bottom: parallel efficiency
    ax_e.plot(df["cores"], df["efficiency"], "s-", color="coral", label="Efficiency")
    ax_e.axhline(1.0, ls=":", color="gray", label="Ideal (1.0)")
    ax_e.set_xlabel("CPU workers")
    ax_e.set_ylabel("Parallel efficiency")
    ax_e.set_ylim(0, 1.1)
    ax_e.legend(loc="upper right")
    ax_e.grid(alpha=0.3)
    for x, y in zip(df["cores"], df["efficiency"]):
        ax_e.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                      xytext=(0, 6), ha="center", fontsize=8)

    ax_e.set_xscale("log", base=2)
    ax_e.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax_e.set_xticks(df["cores"])

    fig.tight_layout()
    savefig(fig, "worker_scaling.png")


# ---------- 2. backend comparison --------------------------------------------

def plot_backends():
    df = last_run(BENCH / "backends/all.csv")
    order  = ["backend-numpy", "backend-numba", "backend-gpu"]
    labels = ["NumPy\n(8 CPUs)", "Numba JIT\n(8 CPUs)", "GPU CuPy\n(1 CPU + GPU)"]
    colors = ["steelblue", "seagreen", "darkorange"]

    times = [df.loc[df["run_name"] == r, "duration_sec"].values[0] for r in order]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, times, color=colors, width=0.5, edgecolor="white")
    annotate_bars(ax, bars, times)

    ax.set_ylabel("Wall time (s)")
    ax.set_title("Multilook backend comparison")
    ax.set_ylim(0, max(times) * 1.18)
    ax.text(0.5, -0.22,
            "Note: GPU run uses cpus=1 (single process owns the device); "
            "CPU backends use cpus=8.",
            transform=ax.transAxes, ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    savefig(fig, "backends.png")


# ---------- 3. scheduler comparison ------------------------------------------

def plot_schedulers():
    df = last_run(BENCH / "schedulers/all.csv")
    order  = ["sched-mp", "sched-dask-processes", "sched-dask-threads"]
    labels = ["multiprocessing\n(Pool)", "Dask\n(processes)", "Dask\n(threads)"]
    colors = ["steelblue", "mediumpurple", "orchid"]

    times = [df.loc[df["run_name"] == r, "duration_sec"].values[0] for r in order]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, times, color=colors, width=0.5, edgecolor="white")
    annotate_bars(ax, bars, times)

    ax.set_ylabel("Wall time (s)")
    ax.set_title("Scheduler comparison (Numba backend, 8 CPUs)")
    ax.set_ylim(0, max(times) * 1.15)
    fig.tight_layout()
    savefig(fig, "schedulers.png")


# ---------- 4. multi-node comparison -----------------------------------------

def _parse_iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def plot_multinode():
    t1 = json.loads((BENCH / "multinode_array/task1.json").read_text())
    t2 = json.loads((BENCH / "multinode_array/task2.json").read_text())
    starts   = [_parse_iso(t1["started_at_utc"]),  _parse_iso(t2["started_at_utc"])]
    finishes = [_parse_iso(t1["finished_at_utc"]), _parse_iso(t2["finished_at_utc"])]
    slurm_wall = (max(finishes) - min(starts)).total_seconds()

    dask_wall = json.loads((BENCH / "multinode_dask/run.json").read_text())["total_duration_sec"]

    labels = ["SLURM array\n(2 × 32 CPUs)", "Dask distributed\n(2 nodes)"]
    times  = [slurm_wall, dask_wall]
    colors = ["steelblue", "mediumpurple"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, times, color=colors, width=0.4, edgecolor="white")
    annotate_bars(ax, bars, times, dy=0.8)

    ax.set_ylabel("Wall time (s)")
    ax.set_title("Multi-node strategies (Numba backend, 2 nodes)")
    ax.set_ylim(0, max(times) * 1.15)
    fig.tight_layout()
    savefig(fig, "multinode.png")


# ---------- 5. profile breakdown ---------------------------------------------

PROFILE_RE = re.compile(
    r"^\s*(\d+(?:/\d+)?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.+)$"
)


def _categorize(label):
    s = label.lower()
    if "h5py" in s or "_hl/dataset" in s:
        return "HDF5 read", "tab:red"
    if "multilook" in s or "nanmean" in s or "_replace_nan" in s \
       or "fromnumeric" in s or "ufunc" in s or "numpy.array" in s:
        return "Multilook compute", "tab:blue"
    if "save_envi" in s or "save_geotiff" in s or "atomic_write" in s \
       or "rasterio" in s or "_write_aux" in s or "_pretty_xml" in s:
        return "Output write", "tab:green"
    return "Other", "tab:gray"


def plot_profile_breakdown():
    path = Path("results/profile.txt")
    if not path.exists():
        print(f"  skipped profile_breakdown (no {path})")
        return

    text = path.read_text()
    total_match = re.search(r"in\s+([\d.]+)\s+seconds", text)
    total = float(total_match.group(1)) if total_match else None

    rows = []
    for line in text.splitlines():
        m = PROFILE_RE.match(line)
        if not m:
            continue
        ncalls, tottime, _, cumtime, _, label = m.groups()
        # short label: take basename + function for readability
        short = re.sub(r".*/site-packages/", "", label)
        short = re.sub(r".*/hpc-prj/src/",  "", short)
        rows.append({
            "label": short,
            "tottime": float(tottime),
            "cumtime": float(cumtime),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print("  skipped profile_breakdown (could not parse profile.txt)")
        return

    df = df.sort_values("tottime", ascending=False).head(10).iloc[::-1]
    df[["category", "color"]] = df["label"].apply(
        lambda s: pd.Series(_categorize(s)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(df["label"], df["tottime"], color=df["color"], edgecolor="white")

    for y, t in enumerate(df["tottime"]):
        ax.text(t + 0.05, y, f"{t:.2f}s", va="center", fontsize=9)

    title = "Top 10 functions by self-time (cProfile, single pair)"
    if total:
        title += f"  —  total: {total:.2f} s"
    ax.set_xlabel("Self time (s)")
    ax.set_title(title)
    ax.set_xlim(0, df["tottime"].max() * 1.18)

    # legend with unique categories
    seen = {}
    for cat, col in zip(df["category"], df["color"]):
        seen.setdefault(cat, col)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in seen.items()]
    ax.legend(handles=handles, loc="lower right")

    fig.tight_layout()
    savefig(fig, "profile_breakdown.png")


# ---------- 6. validation ----------------------------------------------------

def _coherence_from_envi(cor_path):
    """Read an ENVI float32 coherence file using its .hdr for dimensions."""
    hdr = cor_path.with_suffix(cor_path.suffix + ".hdr")
    if not hdr.exists():
        return None
    txt = hdr.read_text().lower()
    samples = int(re.search(r"samples\s*=\s*(\d+)", txt).group(1))
    lines   = int(re.search(r"lines\s*=\s*(\d+)",   txt).group(1))
    arr = np.fromfile(cor_path, dtype=np.float32).reshape(lines, samples)
    return arr


def plot_validation():
    # left panel: backend equivalence on a synthetic array
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax_l, ax_r = axes

    sys.path.insert(0, str(Path("src").resolve()))
    try:
        from process_pairs import multilook_numpy
        rng = np.random.default_rng(0)
        a = rng.standard_normal((2000, 4000)).astype(np.float32)
        a.ravel()[rng.choice(a.size, size=a.size // 50, replace=False)] = np.nan

        ml_np = multilook_numpy(a, 20, 80)
        try:
            from process_pairs import multilook_numba
            ml_nb = multilook_numba(a, 20, 80)
            diff = np.abs(ml_np - ml_nb)
            finite = diff[np.isfinite(diff)]
            ax_l.hist(finite, bins=60, color="steelblue", edgecolor="white")
            ax_l.set_yscale("log")
            ax_l.set_xlabel("|numpy − numba|")
            ax_l.set_ylabel("Count (log)")
            ax_l.set_title(f"Backend equivalence (synthetic 2000×4000)\n"
                           f"max |Δ| = {finite.max():.2e}")
        except Exception as e:
            ax_l.text(0.5, 0.5, f"Numba unavailable\n({e.__class__.__name__})",
                      ha="center", va="center", transform=ax_l.transAxes)
            ax_l.set_axis_off()
    except Exception as e:
        ax_l.text(0.5, 0.5, f"Could not import multilook\n({e.__class__.__name__})",
                  ha="center", va="center", transform=ax_l.transAxes)
        ax_l.set_axis_off()

    # right panel: coherence histogram from an actual output
    cor_dir = Path("results/bench/ifg_backends/ifg")
    cor_files = sorted(cor_dir.glob("*.cor")) if cor_dir.exists() else []
    if cor_files:
        cor = _coherence_from_envi(cor_files[0])
        if cor is not None:
            vals = cor[np.isfinite(cor)]
            vals = vals[(vals >= 0) & (vals <= 1)]
            ax_r.hist(vals, bins=60, color="seagreen", edgecolor="white")
            ax_r.set_xlabel("Coherence")
            ax_r.set_ylabel("Pixel count")
            ax_r.set_title(f"Coherence distribution\n{cor_files[0].name}")
            ax_r.set_xlim(0, 1)
        else:
            ax_r.text(0.5, 0.5, "No .hdr alongside .cor", ha="center",
                      va="center", transform=ax_r.transAxes)
            ax_r.set_axis_off()
    else:
        ax_r.text(0.5, 0.5, "No coherence outputs found", ha="center",
                  va="center", transform=ax_r.transAxes)
        ax_r.set_axis_off()

    fig.suptitle("Validation", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "validation.png")


# ---------- main -------------------------------------------------------------

if __name__ == "__main__":
    print("Generating figures...")
    plot_worker_scaling()
    plot_backends()
    plot_schedulers()
    plot_multinode()
    plot_profile_breakdown()
    plot_validation()
    print(f"Done. Figures in {OUT}/")
