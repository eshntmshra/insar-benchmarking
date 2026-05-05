"""
Process interferogram pairs: compute interferograms and coherence.

Supports multiple compute backends for HPC performance comparison:
  numpy  - Pure NumPy (baseline)
  numba  - Numba JIT-compiled kernels
  gpu    - CuPy GPU acceleration

Supports two parallelism strategies:
  multiprocessing  - Python multiprocessing pool (default)
  dask             - Dask distributed scheduler (--use-dask)

Outputs ENVI binary (.int, .cor) formats.
Supports SLURM job array batching.

Author: Eshanta Mishra (GitHub: @eshntmshra)
"""

import argparse
from dataclasses import dataclass
from functools import partial
import glob
import logging
import multiprocessing as mp
import os
import re
import time
from typing import Optional, Tuple
from xml.dom import minidom
from xml.etree.ElementTree import Element, SubElement, tostring

import h5py
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS

from pairs_manifest import read_pairs_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional backend imports
# ---------------------------------------------------------------------------

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    prange = range

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except Exception:
    cp = None
    CUPY_AVAILABLE = False


# ===================================================================
# MULTILOOK BACKENDS
# ===================================================================
# The multilook operation is the compute-intensive kernel that benefits
# from HPC acceleration. Each backend implements the same operation:
# block-average a 2D array by (az_ml x r_ml) factors, ignoring NaNs.

def multilook_numpy(data, az_ml, r_ml):
    """Multilook by reshape + nanmean. This is the baseline."""
    ny = data.shape[0] // az_ml
    nx = data.shape[1] // r_ml
    trimmed = data[: ny * az_ml, : nx * r_ml]
    return np.nanmean(trimmed.reshape(ny, az_ml, nx, r_ml), axis=(1, 3))


# --- Numba backend ---
# Numba @njit compiles these to machine code with parallel loop execution.
# Separate kernels for float vs complex because Numba needs explicit types.

if NUMBA_AVAILABLE:

    @njit(cache=True, parallel=True)
    def _ml_float_numba(data, az_ml, r_ml):
        ny = data.shape[0] // az_ml
        nx = data.shape[1] // r_ml
        out = np.empty((ny, nx), dtype=np.float32)
        for oy in prange(ny):
            for ox in range(nx):
                s, c = 0.0, 0
                for ay in range(az_ml):
                    for rx in range(r_ml):
                        v = data[oy * az_ml + ay, ox * r_ml + rx]
                        if not np.isnan(v):
                            s += v
                            c += 1
                out[oy, ox] = s / c if c > 0 else np.nan
        return out

    @njit(cache=True, parallel=True)
    def _ml_complex_numba(data, az_ml, r_ml):
        ny = data.shape[0] // az_ml
        nx = data.shape[1] // r_ml
        out = np.empty((ny, nx), dtype=np.complex64)
        for oy in prange(ny):
            for ox in range(nx):
                sr, si, c = 0.0, 0.0, 0
                for ay in range(az_ml):
                    for rx in range(r_ml):
                        v = data[oy * az_ml + ay, ox * r_ml + rx]
                        if not (np.isnan(v.real) or np.isnan(v.imag)):
                            sr += v.real
                            si += v.imag
                            c += 1
                out[oy, ox] = complex(sr / c, si / c) if c > 0 else np.nan + 1j * np.nan
        return out


def multilook_numba(data, az_ml, r_ml):
    """Multilook using Numba JIT-compiled parallel loops."""
    if np.iscomplexobj(data):
        return _ml_complex_numba(data.astype(np.complex64), az_ml, r_ml)
    return _ml_float_numba(data.astype(np.float32), az_ml, r_ml)


def multilook_gpu(data, az_ml, r_ml):
    """Multilook on GPU using CuPy (same reshape trick as NumPy)."""
    gpu_data = cp.asarray(data)
    ny = gpu_data.shape[0] // az_ml
    nx = gpu_data.shape[1] // r_ml
    trimmed = gpu_data[: ny * az_ml, : nx * r_ml]
    result = cp.nanmean(trimmed.reshape(ny, az_ml, nx, r_ml), axis=(1, 3))
    return cp.asnumpy(result)


def _get_multilook_fn(backend):
    """Return the multilook function for the given backend."""
    if backend == "numba":
        if not NUMBA_AVAILABLE:
            raise ImportError("Numba backend requested but 'numba' is not installed")
        return multilook_numba
    if backend == "gpu":
        if not CUPY_AVAILABLE:
            raise ImportError("GPU backend requested but 'cupy' is not installed")
        return multilook_gpu
    return multilook_numpy


# ===================================================================
# SPATIAL HELPERS
# ===================================================================

def extract_spatial_info(h5_file):
    """Extract spatial metadata from an open HDF5 file."""
    x_coords = h5_file["/data/x_coordinates"][:]
    y_coords = h5_file["/data/y_coordinates"][:]
    x_spacing = float(h5_file["/data/x_spacing"][()])
    y_spacing = float(h5_file["/data/y_spacing"][()])

    proj_wkt = None
    epsg = None
    if "/data/projection" in h5_file:
        raw = h5_file["/data/projection"][()]
        if np.issubdtype(type(raw), np.integer) or isinstance(raw, int):
            epsg = int(raw)
        elif isinstance(raw, (bytes, str)):
            wkt_str = raw.decode() if isinstance(raw, bytes) else raw
            try:
                crs = CRS.from_wkt(wkt_str)
                epsg = crs.to_epsg()
                proj_wkt = wkt_str
            except Exception:
                pass
        if epsg is not None and proj_wkt is None:
            try:
                proj_wkt = CRS.from_epsg(epsg).to_wkt()
            except Exception:
                pass

    return dict(
        x_first=float(x_coords[0]),
        y_first=float(y_coords[0]),
        x_step=x_spacing,
        y_step=y_spacing,
        proj_wkt=proj_wkt,
        epsg=epsg,
    )


def get_bbox_from_geom_file(geom_file):
    """Read bounding box and dimensions from an existing geometry GeoTIFF."""
    with rasterio.open(geom_file) as src:
        b = src.bounds
        return b.left, b.bottom, b.right, b.top, src.width, src.height, src.transform.a, abs(src.transform.e)


def bbox_to_slc_indices(xmin, ymin, xmax, ymax, si):
    """Convert UTM bbox to row/col indices in the SLC grid."""
    col_start = int(round((xmin - si["x_first"]) / si["x_step"]))
    col_end = int(round((xmax - si["x_first"]) / si["x_step"]))
    row_start = int(round((si["y_first"] - ymax) / abs(si["y_step"])))
    row_end = int(round((si["y_first"] - ymin) / abs(si["y_step"])))
    return row_start, row_end, col_start, col_end


# ===================================================================
# FILE I/O (ENVI + GeoTIFF)
# ===================================================================

ENVI_DTYPE = {"complex64": 6, "float32": 4, "uint16": 12}


def atomic_write_group(final_paths, write_func):
    """Write files atomically via .tmp intermediaries."""
    tmp_paths = [p + ".tmp" for p in final_paths]
    try:
        write_func(tmp_paths)
        for tmp, final in zip(tmp_paths, final_paths):
            os.rename(tmp, final)
    except BaseException:
        for tmp in tmp_paths:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        raise


def cleanup_stale_tmp(directory):
    """Remove leftover .tmp files from previous interrupted runs."""
    for tmp in glob.glob(os.path.join(directory, "*.tmp")):
        try:
            os.remove(tmp)
        except OSError:
            pass


def _build_map_info(si):
    return (
        f"{{UTM, 1, 1, {si['x_first']:.1f}, {si['y_first']:.1f}, "
        f"{abs(si['x_step']):.1f}, {abs(si['y_step']):.1f}, "
        f"10, North,WGS-84}}"
    )


def _pretty_xml(root):
    return minidom.parseString(tostring(root, encoding="unicode")).toprettyxml(indent="  ")


def _write_envi_hdr(path, description, samples, lines, dtype_code, map_info, wkt, nodata, unit=None):
    clean_wkt = wkt.strip().strip("{}") if wkt else ""
    content = [
        "ENVI",
        f"description = {{{description}}}",
        f"samples = {samples}",
        f"lines   = {lines}",
        "bands   = 1",
        "header offset = 0",
        "file type = ENVI Standard",
        f"data type = {dtype_code}",
        "interleave = bsq",
        "byte order = 0",
        f"map info = {map_info}",
        f"coordinate system string = {{{clean_wkt}}}",
        "band names = {",
        "Band 1}",
        f"data ignore value = {nodata}",
    ]
    if unit:
        content.append(f"unit = {unit}")
    with open(path, "w") as f:
        f.write("\n".join(content) + "\n")


def _write_aux_xml(path, description, samples, lines, dtype_code, map_info, wkt, nodata, is_geotiff=False, unit=None):
    clean_wkt = wkt.strip().strip("{}") if wkt else ""
    nodata_int = int(nodata) if nodata == int(nodata) else nodata

    root = Element("PAMDataset")

    if not is_geotiff:
        meta = SubElement(root, "Metadata")
        SubElement(meta, "MDI", key="bands").text = "1"
        SubElement(meta, "MDI", key="Band_1").text = "Band 1"
        SubElement(meta, "MDI", key="band_names").text = "Band 1"
        SubElement(meta, "MDI", key="byte_order").text = "0"
        SubElement(meta, "MDI", key="coordinate_system_string").text = clean_wkt
        SubElement(meta, "MDI", key="data_ignore_value").text = str(nodata_int)
        SubElement(meta, "MDI", key="data_type").text = str(dtype_code)
        SubElement(meta, "MDI", key="description").text = description
        SubElement(meta, "MDI", key="file_type").text = "ENVI Standard"
        SubElement(meta, "MDI", key="header_offset").text = "0"
        SubElement(meta, "MDI", key="interleave").text = "bsq"
        SubElement(meta, "MDI", key="lines").text = str(lines)
        SubElement(meta, "MDI", key="map_info").text = map_info
        SubElement(meta, "MDI", key="samples").text = str(samples)

    envi = SubElement(root, "Metadata", domain="ENVI")
    if is_geotiff:
        SubElement(envi, "MDI", key="description").text = f"{{{description}}}"
    SubElement(envi, "MDI", key="samples").text = str(samples)
    SubElement(envi, "MDI", key="lines").text = str(lines)
    SubElement(envi, "MDI", key="bands").text = "1"
    SubElement(envi, "MDI", key="header_offset").text = "0"
    SubElement(envi, "MDI", key="file_type").text = "ENVI Standard"
    SubElement(envi, "MDI", key="data_type").text = str(dtype_code)
    SubElement(envi, "MDI", key="interleave").text = "bsq"
    SubElement(envi, "MDI", key="byte_order").text = "0"
    if is_geotiff:
        SubElement(envi, "MDI", key="map_info").text = f"{{{map_info[1:-1]}}}"
        SubElement(envi, "MDI", key="coordinate_system_string").text = f"{{{clean_wkt}}}"
        SubElement(envi, "MDI", key="band_names").text = "{Band 1}"
        SubElement(envi, "MDI", key="data_ignore_value").text = str(nodata_int)

    if is_geotiff:
        meta2 = SubElement(root, "Metadata")
        SubElement(meta2, "MDI", key="Band_1").text = "Band 1"

    img = SubElement(root, "Metadata", domain="IMAGE_STRUCTURE")
    SubElement(img, "MDI", key="INTERLEAVE").text = "BAND"

    band = SubElement(root, "PAMRasterBand", band="1")
    SubElement(band, "NoDataValue").text = f"{float(nodata):.14E}"
    if unit:
        SubElement(band, "UnitType").text = unit

    with open(path, "w") as f:
        f.write(_pretty_xml(root))


def save_envi_binary(data_path, hdr_path, aux_path, data, si, dtype_str, nodata):
    """Save data as raw ENVI binary + .hdr + .aux.xml."""
    lines, samples = data.shape
    map_info = _build_map_info(si)
    wkt = si["proj_wkt"] or ""
    code = ENVI_DTYPE[dtype_str]

    out = data.astype(dtype_str, copy=True)
    if dtype_str == "complex64":
        out[np.isnan(np.real(out)) | np.isnan(np.imag(out))] = nodata
    else:
        out[np.isnan(out)] = nodata
    out.tofile(data_path)

    _write_envi_hdr(hdr_path, data_path, samples, lines, code, map_info, wkt, nodata)
    _write_aux_xml(aux_path, data_path, samples, lines, code, map_info, wkt, nodata)


def save_geotiff(tif_path, hdr_path, aux_path, data, si, description, dtype_str, nodata):
    """Save data as GeoTIFF + .hdr + .aux.xml."""
    lines, samples = data.shape
    map_info = _build_map_info(si)
    wkt = si["proj_wkt"] or ""
    code = ENVI_DTYPE[dtype_str]

    transform = from_origin(
        si["x_first"] - abs(si["x_step"]) / 2,
        si["y_first"] + abs(si["y_step"]) / 2,
        abs(si["x_step"]),
        abs(si["y_step"]),
    )

    crs = None
    if si["proj_wkt"]:
        try:
            crs = CRS.from_wkt(si["proj_wkt"])
        except Exception:
            if si["epsg"]:
                crs = CRS.from_epsg(si["epsg"])
    elif si["epsg"]:
        crs = CRS.from_epsg(si["epsg"])

    rio_dtype = rasterio.float32
    out = data.astype("float32", copy=True)
    out[np.isnan(out)] = nodata

    with rasterio.open(
        tif_path, "w", driver="GTiff",
        height=lines, width=samples, count=1,
        dtype=rio_dtype, crs=crs, transform=transform, nodata=nodata,
    ) as dst:
        dst.write(out, 1)

    ignore_val = 0
    _write_envi_hdr(hdr_path, description, samples, lines, code, map_info, wkt, ignore_val)
    _write_aux_xml(aux_path, description, samples, lines, code, map_info, wkt, nodata, is_geotiff=True)


# ===================================================================
# CORE INTERFEROGRAM PROCESSING
# ===================================================================

@dataclass(frozen=True)
class PairTask:
    f1_path: str
    f2_path: str
    output_dir: str
    water_mask: Optional[np.ndarray]
    az_ml: int
    r_ml: int
    chunk_size: int
    bbox_utm: Optional[Tuple[float, float, float, float]]
    geom_shape: Optional[Tuple[int, int]]


def process_single_pair(task, backend="numpy"):
    """
    Process one interferogram pair:
      1. Read SLC data from HDF5 (chunked to limit memory)
      2. Compute interferogram: S1 * conj(S2), then multilook
      3. Compute coherence from multilooked terms
      4. Apply water mask
      5. Write outputs (ENVI + GeoTIFF)
    """
    multilook = _get_multilook_fn(backend)

    date1 = re.search(r"(\d{8})", os.path.basename(task.f1_path)).group(1)
    date2 = re.search(r"(\d{8})", os.path.basename(task.f2_path)).group(1)
    pair_name = f"{date1}_{date2}"

    logger.info(f"Processing ({backend}): {date1} -> {date2}")
    t0 = time.time()

    ifg_dir = os.path.join(task.output_dir, "ifg")
    int_path = os.path.join(ifg_dir, f"{pair_name}.int")
    cor_path = os.path.join(ifg_dir, f"{pair_name}.cor")
    cor_tif_path = os.path.join(ifg_dir, f"{pair_name}.cor.tif")

    try:
        # Skip if all outputs exist
        if all(os.path.exists(p) for p in [int_path, cor_path, cor_tif_path]):
            logger.info(f"Skipping {pair_name} (all files exist)")
            return {"success": True, "time": 0.0, "skipped": True}

        os.makedirs(ifg_dir, exist_ok=True)

        with h5py.File(task.f1_path, "r") as h5_1, h5py.File(task.f2_path, "r") as h5_2:
            n_rows_full, n_cols_full = h5_1["/data/VV"].shape
            si = extract_spatial_info(h5_1)

            # Determine crop region
            if task.bbox_utm is not None:
                xmin, ymin, xmax, ymax = task.bbox_utm
                row_start, row_end, col_start, col_end = bbox_to_slc_indices(xmin, ymin, xmax, ymax, si)
                row_start = max(0, row_start)
                row_end = min(n_rows_full, row_end)
                col_start = max(0, col_start)
                col_end = min(n_cols_full, col_end)
                si = dict(si)
                si["x_first"] = si["x_first"] + col_start * si["x_step"]
                si["y_first"] = si["y_first"] + row_start * si["y_step"]
            else:
                row_start, row_end = 0, n_rows_full
                col_start, col_end = 0, n_cols_full

            n_rows = row_end - row_start
            n_cols = col_end - col_start
            ml_rows = n_rows // task.az_ml
            ml_cols = n_cols // task.r_ml

            # Match geometry file shape if provided
            if task.geom_shape is not None:
                geom_h, geom_w = task.geom_shape
                if ml_rows != geom_h or ml_cols != geom_w:
                    row_end = row_start + geom_h * task.az_ml
                    col_end = col_start + geom_w * task.r_ml
                    n_rows = row_end - row_start
                    n_cols = col_end - col_start
                    ml_rows, ml_cols = geom_h, geom_w

            # Accumulate multilooked results chunk by chunk
            ifg_ml = np.zeros((ml_rows, ml_cols), dtype=np.complex64)
            den_s1_ml = np.zeros((ml_rows, ml_cols), dtype=np.float32)
            den_s2_ml = np.zeros((ml_rows, ml_cols), dtype=np.float32)

            for chunk_start in range(row_start, row_end, task.chunk_size):
                chunk_end = min(chunk_start + task.chunk_size, row_end)
                if chunk_end - chunk_start < task.az_ml:
                    break

                s1 = h5_1["/data/VV"][chunk_start:chunk_end, col_start:col_end]
                s2 = h5_2["/data/VV"][chunk_start:chunk_end, col_start:col_end]

                # Core computation: interferogram and power terms
                ifg_chunk = s1 * np.conj(s2)
                pow_s1 = np.real(s1 * np.conj(s1))
                pow_s2 = np.real(s2 * np.conj(s2))

                # Multilook each term using the selected backend
                ifg_ml_c = multilook(ifg_chunk, task.az_ml, task.r_ml).astype(np.complex64)
                den_s1_c = multilook(pow_s1, task.az_ml, task.r_ml).astype(np.float32)
                den_s2_c = multilook(pow_s2, task.az_ml, task.r_ml).astype(np.float32)

                s_ml = (chunk_start - row_start) // task.az_ml
                e_ml = s_ml + ifg_ml_c.shape[0]
                ifg_ml[s_ml:e_ml, :] = ifg_ml_c
                den_s1_ml[s_ml:e_ml, :] = den_s1_c
                den_s2_ml[s_ml:e_ml, :] = den_s2_c

        # Coherence = |ifg| / sqrt(power1 * power2)
        coherence = np.clip(
            np.abs(ifg_ml) / (np.sqrt(den_s1_ml * den_s2_ml) + 1e-10), 0, 1
        ).astype(np.float32)

        # Apply water mask (pixel value 255 = water -> NaN)
        if task.water_mask is not None:
            if task.bbox_utm is not None:
                wm_crop = task.water_mask[row_start:row_end, col_start:col_end]
            else:
                wm_crop = task.water_mask
            wm_ml = multilook_numpy((wm_crop == 255).astype(np.float32), task.az_ml, task.r_ml) > 0
            ifg_ml[wm_ml] = np.nan
            coherence[wm_ml] = np.nan

        # Scale spatial info for multilooked pixel spacing
        si_ml = dict(si)
        si_ml["x_step"] = si["x_step"] * task.r_ml
        si_ml["y_step"] = si["y_step"] * task.az_ml

        # Save interferogram (.int) as ENVI binary
        atomic_write_group(
            [int_path, int_path + ".hdr", int_path + ".aux.xml"],
            lambda tmp: save_envi_binary(tmp[0], tmp[1], tmp[2], ifg_ml.astype(np.complex64), si_ml, "complex64", 0),
        )

        # Save coherence (.cor) as ENVI binary
        atomic_write_group(
            [cor_path, cor_path + ".hdr", cor_path + ".aux.xml"],
            lambda tmp: save_envi_binary(tmp[0], tmp[1], tmp[2], coherence, si_ml, "float32", 0),
        )

        # Save coherence as GeoTIFF too
        cor_tif_hdr = cor_tif_path.replace(".tif", ".hdr")
        atomic_write_group(
            [cor_tif_path, cor_tif_hdr, cor_tif_path + ".aux.xml"],
            lambda tmp: save_geotiff(tmp[0], tmp[1], tmp[2], coherence, si_ml, cor_tif_path, "float32", 0),
        )

        elapsed = time.time() - t0
        logger.info(f"Completed {pair_name} in {elapsed:.1f}s")
        return {"success": True, "time": elapsed, "skipped": False}

    except Exception as e:
        logger.error(f"Failed {pair_name}: {e}")
        return {"success": False, "time": time.time() - t0, "error": str(e)}


# ===================================================================
# PIPELINE RUNNER
# ===================================================================

def run_process_pairs(pairs_file, output_dir, backend="numpy", use_dask=False,
                      dask_scheduler="processes", dask_workers=None, dask_address=None,
                      water_mask_path=None, geom_file=None,
                      az_ml=20, r_ml=80, chunk_size=500, cpus=None,
                      batch_id=None, total_batches=None):
    """
    Run the interferogram processing pipeline.
    Returns list of result dicts.
    """
    # Resolve SLURM defaults
    bid = batch_id if batch_id is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))
    tot = total_batches if total_batches is not None else int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    num_cpus = cpus if cpus is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", mp.cpu_count()))

    logger.info("=" * 60)
    logger.info(f"Backend: {backend} | Dask: {use_dask} | CPUs: {num_cpus}")
    logger.info(f"Multilook: az={az_ml}, r={r_ml} | Chunk: {chunk_size}")
    logger.info("=" * 60)

    # Load optional inputs
    bbox_utm = geom_shape = None
    if geom_file:
        xmin, ymin, xmax, ymax, w, h, _, _ = get_bbox_from_geom_file(geom_file)
        bbox_utm = (xmin, ymin, xmax, ymax)
        geom_shape = (h, w)
        logger.info(f"Geometry crop: {h}x{w} from {geom_file}")

    water_mask = None
    if water_mask_path:
        with rasterio.open(water_mask_path) as src:
            water_mask = src.read(1)

    # Read and batch-split pairs
    all_pairs = read_pairs_manifest(pairs_file)
    logger.info(f"Total pairs: {len(all_pairs)}")

    per_batch = len(all_pairs) // tot
    start = (bid - 1) * per_batch
    end = len(all_pairs) if bid == tot else start + per_batch
    batch = all_pairs[start:end]
    logger.info(f"Batch {bid}/{tot}: pairs {start + 1}-{end} ({len(batch)} pairs)")

    # Clean up stale .tmp files before starting workers (avoid race conditions)
    ifg_dir = os.path.join(output_dir, "ifg")
    os.makedirs(ifg_dir, exist_ok=True)
    cleanup_stale_tmp(ifg_dir)

    # Build task list
    tasks = [
        PairTask(
            f1_path=p.primary_path, f2_path=p.secondary_path,
            output_dir=output_dir, water_mask=water_mask,
            az_ml=az_ml, r_ml=r_ml, chunk_size=chunk_size,
            bbox_utm=bbox_utm, geom_shape=geom_shape,
        )
        for p in batch
    ]

    # Dispatch
    t0 = time.time()
    if use_dask:
        from dask import compute, delayed
        jobs = [delayed(process_single_pair)(t, backend) for t in tasks]
        if dask_address:
            from dask.distributed import Client
            client = Client(dask_address)
            n_workers = len(client.scheduler_info()["workers"])
            logger.info(f"Dask distributed: connected to {dask_address} ({n_workers} workers)")
            try:
                results = list(compute(*jobs))
            finally:
                client.close()
        else:
            n_workers = dask_workers or num_cpus
            logger.info(f"Dask scheduler: {dask_scheduler}, workers: {n_workers}")
            results = list(compute(*jobs, scheduler=dask_scheduler, num_workers=n_workers))
    else:
        work = partial(process_single_pair, backend=backend)
        with mp.Pool(processes=num_cpus) as pool:
            results = pool.map(work, tasks)

    total_time = time.time() - t0

    ok = [r for r in results if r["success"] and not r.get("skipped")]
    skipped = [r for r in results if r["success"] and r.get("skipped")]
    failed = [r for r in results if not r["success"]]

    logger.info("=" * 60)
    logger.info(f"Done in {total_time:.1f}s — OK: {len(ok)}, Skipped: {len(skipped)}, Failed: {len(failed)}")
    if failed:
        for r in failed[:5]:
            logger.warning(f"  {r.get('error', 'Unknown')}")
    logger.info("=" * 60)

    return results


# ===================================================================
# CLI
# ===================================================================

def parse_arguments():
    p = argparse.ArgumentParser(description="Process interferogram pairs with selectable HPC backend")

    p.add_argument("--pairs-file", required=True, help="Tab-separated pairs file")
    p.add_argument("--output-dir", required=True, help="Root output directory")
    p.add_argument("--backend", choices=["numpy", "numba", "gpu"], default="numpy",
                   help="Compute backend (default: numpy)")
    p.add_argument("--use-dask", action="store_true", help="Use Dask scheduler instead of multiprocessing")
    p.add_argument("--dask-scheduler", choices=["threads", "processes", "synchronous"], default="processes")
    p.add_argument("--dask-workers", type=int, default=None)
    p.add_argument("--dask-address", default=None,
                   help="Connect to an external Dask scheduler (e.g. tcp://host:8786) for multi-node runs")

    p.add_argument("--water-mask", default=None, help="Water mask GeoTIFF (255=water)")
    p.add_argument("--geom-file", default=None, help="Geometry GeoTIFF for crop alignment")
    p.add_argument("--az-ml", type=int, default=20, help="Azimuth multilook factor")
    p.add_argument("--r-ml", type=int, default=80, help="Range multilook factor")
    p.add_argument("--chunk-size", type=int, default=500, help="Lines per chunk")
    p.add_argument("--cpus", type=int, default=None, help="CPUs (default: SLURM or all)")
    p.add_argument("--batch-id", type=int, default=None)
    p.add_argument("--total-batches", type=int, default=None)

    return p.parse_args()


def main():
    args = parse_arguments()
    run_process_pairs(
        pairs_file=args.pairs_file,
        output_dir=args.output_dir,
        backend=args.backend,
        use_dask=args.use_dask,
        dask_scheduler=args.dask_scheduler,
        dask_workers=args.dask_workers,
        dask_address=args.dask_address,
        water_mask_path=args.water_mask,
        geom_file=args.geom_file,
        az_ml=args.az_ml,
        r_ml=args.r_ml,
        chunk_size=args.chunk_size,
        cpus=args.cpus,
        batch_id=args.batch_id,
        total_batches=args.total_batches,
    )


if __name__ == "__main__":
    main()
