"""
Benchmark harness for the InSAR pipeline.

Runs the stitch -> pairs -> process pipeline, times each stage,
and writes results to JSON (and optionally CSV) for comparison.

Unlike the old harness, this imports and calls functions directly
instead of shelling out via subprocess.

Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from stitch import run_stitch
from pairs import run_pairs
from process_pairs import run_process_pairs


def parse_arguments():
    p = argparse.ArgumentParser(description="Benchmark the InSAR pipeline")

    p.add_argument("--run-name", default=None, help="Label for this run")
    p.add_argument("--metrics-json", required=True, help="Output JSON path")
    p.add_argument("--metrics-csv", default=None, help="Append per-stage rows to CSV")
    p.add_argument("--dry-run", action="store_true", help="Print config and exit")

    # Stage skipping
    p.add_argument("--skip-stitch", action="store_true")
    p.add_argument("--skip-pairs", action="store_true")
    p.add_argument("--skip-process", action="store_true")

    # Stitch args
    p.add_argument("--stitch-input-dir", default=None)
    p.add_argument("--stitch-output-dir", default=None)
    p.add_argument("--stitch-workers", type=int, default=20)

    # Pairs args
    p.add_argument("--pairs-mode", choices=["connection", "event", "daterange"], default="connection")
    p.add_argument("--pairs-slc-dir", default=None)
    p.add_argument("--pairs-file", default=None)
    p.add_argument("--connection-level", type=int, default=None)
    p.add_argument("--date-range", nargs=2, default=None, metavar=("START", "END"))
    p.add_argument("--event-period", nargs=2, default=None, metavar=("START", "END"))

    # Process args
    p.add_argument("--process-output-dir", default=None)
    p.add_argument("--backend", choices=["numpy", "numba", "gpu"], default="numpy")
    p.add_argument("--use-dask", action="store_true")
    p.add_argument("--dask-scheduler", choices=["threads", "processes", "synchronous"], default="processes")
    p.add_argument("--dask-workers", type=int, default=None)
    p.add_argument("--dask-address", default=None,
                   help="External Dask scheduler address for multi-node runs")
    p.add_argument("--water-mask", default=None)
    p.add_argument("--geom-file", default=None)
    p.add_argument("--az-ml", type=int, default=20)
    p.add_argument("--r-ml", type=int, default=80)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--cpus", type=int, default=None)

    return p.parse_args()


def _time_stage(name, fn):
    """Run fn(), return (result, stage_record)."""
    t0 = time.perf_counter()
    try:
        result = fn()
        duration = time.perf_counter() - t0
        return result, {"stage": name, "duration_sec": duration, "success": True}
    except Exception as e:
        duration = time.perf_counter() - t0
        return None, {"stage": name, "duration_sec": duration, "success": False, "error": str(e)}


def main():
    args = parse_arguments()

    if args.skip_stitch and args.skip_pairs and args.skip_process:
        print("All stages skipped — nothing to do.")
        return

    run_name = args.run_name or f"bench-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    started = datetime.now(timezone.utc).isoformat()
    t_total = time.perf_counter()

    stages = []

    # --- Stage 1: Stitch ---
    if not args.skip_stitch:
        if not args.stitch_input_dir or not args.stitch_output_dir:
            raise ValueError("Stitch stage requires --stitch-input-dir and --stitch-output-dir")
        _, rec = _time_stage("stitch", lambda: run_stitch(
            args.stitch_input_dir, args.stitch_output_dir, args.stitch_workers,
        ))
        stages.append(rec)
        if not rec["success"]:
            print(f"Stitch failed: {rec.get('error')}")

    # --- Stage 2: Pairs ---
    if not args.skip_pairs:
        if not args.pairs_slc_dir or not args.pairs_file:
            raise ValueError("Pairs stage requires --pairs-slc-dir and --pairs-file")
        _, rec = _time_stage("pairs", lambda: run_pairs(
            mode=args.pairs_mode, slc_dir=args.pairs_slc_dir,
            pairs_file=args.pairs_file, connection_level=args.connection_level,
            date_range=args.date_range, event_period=args.event_period,
        ))
        stages.append(rec)
        if not rec["success"]:
            print(f"Pairs failed: {rec.get('error')}")

    # --- Stage 3: Process ---
    if not args.skip_process:
        if not args.pairs_file or not args.process_output_dir:
            raise ValueError("Process stage requires --pairs-file and --process-output-dir")
        _, rec = _time_stage("process", lambda: run_process_pairs(
            pairs_file=args.pairs_file, output_dir=args.process_output_dir,
            backend=args.backend, use_dask=args.use_dask,
            dask_scheduler=args.dask_scheduler, dask_workers=args.dask_workers,
            dask_address=args.dask_address,
            water_mask_path=args.water_mask, geom_file=args.geom_file,
            az_ml=args.az_ml, r_ml=args.r_ml, chunk_size=args.chunk_size,
            cpus=args.cpus,
        ))
        stages.append(rec)
        if not rec["success"]:
            print(f"Process failed: {rec.get('error')}")

    total_time = time.perf_counter() - t_total
    finished = datetime.now(timezone.utc).isoformat()

    record = {
        "run_name": run_name,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "host": platform.node(),
        "python_version": sys.version,
        "total_duration_sec": total_time,
        "success": all(s["success"] for s in stages),
        "config": {
            "backend": args.backend,
            "use_dask": args.use_dask,
            "az_ml": args.az_ml,
            "r_ml": args.r_ml,
            "chunk_size": args.chunk_size,
            "cpus": args.cpus,
        },
        "stages": stages,
    }

    # Write JSON
    out = Path(args.metrics_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(record, f, indent=2)

    # Write CSV (append)
    if args.metrics_csv:
        csv_path = Path(args.metrics_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["run_name", "stage", "duration_sec", "success", "backend"]
        new_file = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            for s in stages:
                w.writerow({
                    "run_name": run_name,
                    "stage": s["stage"],
                    "duration_sec": f"{s['duration_sec']:.4f}",
                    "success": s["success"],
                    "backend": args.backend,
                })

    # Print summary
    print("=" * 60)
    print(f"Run: {run_name}  |  Backend: {args.backend}  |  Total: {total_time:.2f}s")
    for s in stages:
        status = "OK" if s["success"] else "FAIL"
        print(f"  {s['stage']:8s} {s['duration_sec']:8.2f}s  [{status}]")
    print(f"Metrics: {out}")
    print("=" * 60)


if __name__ == "__main__":
    main()
