# InSAR HPC Pipeline

Sentinel-1 interferogram processing pipeline with multiple HPC backends for performance comparison (HPC course final project, PHYS 5V48.002).

The pipeline has three stages:

1. **Stitch** burst SLCs into per-date mosaics (`stitch.py`)
2. **Pair** dates into interferogram pairs (`pairs.py`)
3. **Process** pairs into multilooked interferograms + coherence (`process_pairs.py`)

`process_pairs.py` selects between three multilook kernels (`numpy`, `numba`, `gpu`) and can dispatch pairs through either Python multiprocessing or Dask.

## Dependencies

Python 3.12+, plus:

```bash
pip install numpy h5py rasterio

# Optional backends:
pip install numba       # for --backend numba
pip install cupy        # for --backend gpu (requires CUDA)
pip install dask[distributed]  # for --use-dask
pip install matplotlib pandas  # for plot_results.py
```

## Quick Start

```bash
# 1. Stitch burst SLCs into per-date mosaics
python src/stitch.py \
  --input-dir data \
  --output-dir results/stitched \
  --workers 8

# 2. Generate interferogram pairs
python src/pairs.py \
  --mode connection \
  --slc-dir results/stitched \
  --pairs-file results/pairs.txt \
  --connection-level 5

# 3. Process interferograms (numpy baseline)
python src/process_pairs.py \
  --pairs-file results/pairs.txt \
  --output-dir results/ifg \
  --backend numpy \
  --cpus 8
```

## Backends

```bash
# NumPy baseline
python src/process_pairs.py --pairs-file results/pairs.txt --output-dir results/ifg_numpy --backend numpy --cpus 8

# Numba JIT (parallel prange)
python src/process_pairs.py --pairs-file results/pairs.txt --output-dir results/ifg_numba --backend numba --cpus 8

# GPU (CuPy) — keep --cpus low to avoid GPU contention
python src/process_pairs.py --pairs-file results/pairs.txt --output-dir results/ifg_gpu --backend gpu --cpus 1

# Dask scheduler (any backend)
python src/process_pairs.py --pairs-file results/pairs.txt --output-dir results/ifg_dask \
  --backend numpy --use-dask --dask-scheduler processes --dask-workers 8

# Dask distributed (multi-node)
python src/process_pairs.py --pairs-file results/pairs.txt --output-dir results/ifg_dask \
  --backend numpy --use-dask --dask-address tcp://scheduler:8786
```

## Pair Generation Modes

```bash
# Connection level: each date pairs with the next N dates
python src/pairs.py --mode connection --slc-dir results/stitched \
  --pairs-file results/pairs.txt --connection-level 5

# Event spanning: pre-event dates paired with post-event dates
python src/pairs.py --mode event --slc-dir results/stitched \
  --pairs-file results/pairs.txt \
  --date-range 2026-01-01 2026-04-01 \
  --event-period 2026-02-15 2026-03-01

# Date range: all possible pairs between two dates
python src/pairs.py --mode daterange --slc-dir results/stitched \
  --pairs-file results/pairs.txt \
  --date-range 2026-01-01 2026-04-01
```

## Benchmarking

`benchmark.py` runs the pipeline stages in-process and writes per-stage timings.

```bash
# Full pipeline benchmark
python src/benchmark.py \
  --stitch-input-dir data \
  --stitch-output-dir results/stitched \
  --pairs-mode connection \
  --pairs-slc-dir results/stitched \
  --pairs-file results/pairs.txt \
  --connection-level 5 \
  --process-output-dir results/ifg \
  --backend numpy \
  --cpus 8 \
  --run-name numpy_8cpu \
  --metrics-json results/bench/run_numpy.json \
  --metrics-csv results/bench/stages.csv

# Skip stitch/pairs (already done), benchmark just processing
python src/benchmark.py \
  --skip-stitch --skip-pairs \
  --pairs-file results/pairs.txt \
  --process-output-dir results/ifg_numba \
  --backend numba \
  --cpus 8 \
  --run-name numba_8cpu \
  --metrics-json results/bench/run_numba.json \
  --metrics-csv results/bench/stages.csv

# Skip all stages (just validate config)
python src/benchmark.py --dry-run \
  --stitch-input-dir data --stitch-output-dir results/stitched \
  --pairs-file results/pairs.txt --process-output-dir results/ifg \
  --backend numpy --metrics-json /dev/null
```

`--skip-stitch`, `--skip-pairs`, `--skip-process` can be combined freely to isolate individual stages. `--stitch-workers` controls stitch parallelism (default: 20). `--dry-run` prints the resolved config and exits without running anything.

## Helper Scripts

```bash
# cProfile a single pair (numpy backend) and dump top functions
python src/profile_run.py \
  --pairs-file results/pairs.txt \
  --output-dir results/profile \
  --top 20 --save-txt results/bench/profile.txt

# Generate report figures from results/bench/*.json and stages.csv
python src/plot_results.py
```

## SLURM Job Array

```bash
#!/bin/bash
#SBATCH --job-name=insar
#SBATCH --array=1-4
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00

python src/process_pairs.py \
  --pairs-file results/pairs.txt \
  --output-dir results/ifg \
  --backend numpy
# --batch-id, --total-batches, --cpus auto-detect from SLURM env vars
```

## Processing Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--az-ml` | 20 | Azimuth multilook factor |
| `--r-ml` | 80 | Range multilook factor |
| `--chunk-size` | 500 | Lines per chunk (controls memory usage) |
| `--water-mask` | None | GeoTIFF where 255 = water (masked to NaN) |
| `--geom-file` | None | Geometry GeoTIFF for crop alignment |

## Conventions

- **HDF5 schema:** inputs expose `/data/VV`, `/data/x_coordinates`, `/data/y_coordinates`, `/data/x_spacing`, `/data/y_spacing`.
- **Pairs file:** tab-separated `<slc1_path>\t<slc2_path>\t<output_name>`.
- **Idempotent:** a pair is skipped if all its outputs already exist.
- **Atomic writes:** outputs go through `.tmp` files then rename.
