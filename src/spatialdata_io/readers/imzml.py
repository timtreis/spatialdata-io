from __future__ import annotations

import hashlib
import io
import math
import mmap
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata._logging import logger
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale

from spatialdata_io.readers._utils._utils import _set_observation_unit, _set_reader_metadata

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["imzml"]

_SHAPES = "msi_pixels"
_MZML_NS = "http://psi.hupo.org/ms/mzml"
_BATCH = 2000  # spectra per vectorised step
# m/z accuracy by mass analyser, used when `ppm` is not given
_PPM_BY_ANALYSER = (("orbitrap", 5.0), ("fourier transform ion cyclotron", 5.0), ("ft-icr", 5.0), ("fticr", 5.0))
_PPM_TOF = 20.0
_PPM_DEFAULT = 10.0
# header pixel sizes above this are FlexImaging pixel areas in µm²
_AREA_THRESHOLD = 1000.0
# max dimension x may span count or count - 1 pixels
_DIM_TOL = 0.05


def imzml(
    path: str | Path,
    *,
    features: str | Path | None = None,
    n_features: int = 1000,
    ppm: float | None = None,
    pixel_size_um: float | None = None,
) -> SpatialData:
    """Read a 2-D *imzML* imaging mass spectrometry dataset (``.imzML`` + ``.ibd``) into pixels x m/z features.

    A full spectrum per pixel is too large for a table, so the spectra are summarised on one m/z feature axis:

        - ``features``: a deposited m/z list (CSV with an ``mz`` column, else its first column). Each pixel's peaks
          within ``ppm`` of a feature (the nearest one) are summed into it. ``feature_space="deposited"``.
        - otherwise, a lossy summary: a first streaming pass bins all peaks on a log-spaced grid ``ppm`` wide; the
          ``n_features`` local maxima of the total intensity become the features, each counting the peaks within one
          bin of its maximum (``mz_low``/``mz_high``), so an ion drifting across neighbouring bins stays one feature
          (``feature_space="mz_top{n}_{ppm}ppm"``).

    ``ppm`` defaults to the mass analyser named in the header: 5 for Orbitrap and FT-ICR, 20 for time-of-flight,
    else 10. Processed and continuous imzML are read the same way; files with several z planes raise an error.
    Spectra that all share one x/y position while every other position has one spectrum (a converter placeholder for
    scans off the grid) are kept unplaced in the table ``"spectra_without_position"`` (``obs`` ``spectrum``, the index in
    the file, and ``total_ion_current``), and ``uns["spatialdata_io"]["spectra_without_position"]`` records their
    number and position; repeats at several positions raise an error.

    Parameters
    ----------
    path
        The ``.imzML`` file; its ``.ibd`` must sit next to it.
    features
        Deposited m/z feature list.
    n_features
        Number of m/z bins kept without ``features``.
    ppm
        m/z tolerance (bin width) in ppm; see above for the default.
    pixel_size_um
        Pixel size in µm from the repository text, used when the file gives none. The header value is checked
        against the file's dimensions and units; ``uns["spatialdata_io"]["pixel_size_source"]`` records the outcome:
        ``"imzml header"``, ``"imzml header (area->sqrt)"`` (FlexImaging writes µm²), ``"imzml dimensions"`` (a 1.0
        placeholder replaced by max dimension / pixels), ``"repository text"``, ``"inconsistent"`` or ``"ambiguous
        unitless header"`` (both without a pixel size), or ``None``.

    Returns
    -------
    :class:`spatialdata.SpatialData` with the table ``"table"`` (pixels with at least one peak x features, raw summed
    intensities as CSR float32; ``obs`` ``x``/``y`` grid indices from 1 and ``total_ion_current``; ``var`` ``mz``, ``mz_low``,
    ``mz_high``) annotating one square per pixel, the shapes ``"msi_pixels"``. With a pixel size, the shapes are
    scaled to µm in ``"global"``; without, they are in grid units and ``uns["spatialdata_io"]["pitch_unknown"]`` is
    ``True``. ``uns["spatialdata_io"]`` also records the mode, polarity, analyser, m/z range, ``ppm`` and their sources.
    ``total_ion_current`` is the sum of every intensity stored in the pixel's spectrum, over all m/z and as deposited (profile or
    centroid), before the feature summary, so it's larger than the row sum of the kept features.
    """
    try:
        from pyimzml.ImzMLParser import ImzMLParser
    except ImportError as e:  # pragma: no cover
        raise ImportError("imzml() needs pyimzml: pip install 'spatialdata-io[imzml]'.") from e

    path = Path(path)
    head = _header(path)
    checksum_mismatch = _check_ibd_checksum(path, head)

    data, repairs = _repaired_header(path, head)
    source: Any = str(path) if data is None else io.BytesIO(data)
    ibd = open(_ibd_path(path), "rb")  # kept open: the parser reads spectra from it lazily
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pyimzml warns about outdated ontology term names
        parser = ImzMLParser(source, ibd_file=ibd)
    uuid_mismatch = _uuid_mismatch(path, head)
    uuid_note = (
        "; {declared} is the UUID in the imzML, {ibd} in the .ibd".format(**uuid_mismatch) if uuid_mismatch else ""
    )
    surplus_bytes = _check_ibd_length(parser, _ibd_path(path), uuid_note)
    for what in (
        f"the UUIDs of the imzML and the .ibd differ{uuid_note}" if uuid_mismatch else "",
        f"the .ibd has {surplus_bytes} bytes after the last spectrum the imzML indexes" if surplus_bytes else "",
    ):
        if what:
            logger.warning(f"{path.name}: {what}.")
    coords = np.asarray(parser.coordinates)
    # continuous mode: one shared m/z array, so the spectra can be sliced straight from a memmap of the .ibd
    ibd_path = _ibd_path(path) if "IMS:1000030" in head and len(set(parser.mzOffsets)) == 1 else None
    pos3d = _positions_3d(path, len(coords))
    # PXD038114: the converter wrote the integer position x/y as the truncated stage coordinate, so whole raster
    # blocks share one position; each spectrum's own place is its 3DPositionX/Y (no Z), on a regular grid
    pos2d, pos_step = None, None
    if pos3d is None and len(np.unique(coords[:, :2], axis=0)) < len(coords):
        pos2d = _positions_3d(path, len(coords), axes="XY")
        if pos2d is not None:
            coords = coords.copy()
            coords[:, :2], pos_step = _grid(pos2d, path.name)
    if pos3d is None and (coords[:, 2] > 1).any():
        raise ValueError(f"{path.name} has {coords[:, 2].max()} z planes; only 2-D imzML is supported.")
    unplaced = np.zeros(len(coords), dtype=bool)
    if pos3d is None and (n_dup := len(coords) - len(np.unique(coords[:, :2], axis=0))) > 0:
        positions, counts = np.unique(coords[:, :2], axis=0, return_counts=True)
        unplaced = (coords[:, :2] == positions[counts > 1][0]).all(axis=1)
        # one shared position (PXD070149: Thermo scans off the grid, all at x=1 y=1) is a converter placeholder; repeats
        # at several positions are e.g. Bruker 3D exports, whose planes only the 3DPositionZ parameter tells apart
        if (counts > 1).sum() > 1 or unplaced.all():
            raise ValueError(f"{path.name}: {n_dup} spectra repeat an x/y position; only 2-D imzML is supported.")
        logger.warning(
            f"{path.name}: {unplaced.sum()} spectra share one x/y position; kept in spectra_without_position."
        )

    analyser = _analyser(head)
    if ppm is not None:
        ppm_source = "kwarg"
    else:
        ppm = dict(_PPM_BY_ANALYSER).get(analyser or "", _PPM_TOF if analyser == "time-of-flight" else _PPM_DEFAULT)
        ppm_source = "analyser" if analyser else "default"
    tol = ppm * 1e-6

    if features is not None:
        feat = _read_features(Path(features))
        lookup = _deposited_lookup(feat, tol)
        var = pd.DataFrame({"mz": feat, "mz_low": feat * (1 - tol), "mz_high": feat * (1 + tol)})
        space = "deposited"
    else:
        step = math.log1p(tol)
        totals = _bin_totals(parser, step, ibd_path)
        # local maxima only, so an ion whose m/z drifts across neighbouring bins between pixels is one feature
        left, right = np.r_[0.0, totals[:-1]], np.r_[totals[1:], 0.0]
        peaks = np.flatnonzero((totals > 0) & (totals >= left) & (totals > right))
        top = np.sort(peaks[np.argsort(totals[peaks])[::-1][:n_features]])
        lookup = _bin_lookup(top, step)
        var = pd.DataFrame(
            {"mz": np.exp((top + 0.5) * step), "mz_low": np.exp((top - 1) * step), "mz_high": np.exp((top + 2) * step)}
        )
        space = f"mz_top{len(top)}_{ppm:g}ppm"
    var.index = pd.Index([f"mz_{mz:.4f}" for mz in var["mz"]])

    window = _scan_window(head)
    X, tic, n_peaks, mz_range, undecodable = _count(parser, lookup, len(var), ibd_path, window)
    if n_bad := int(undecodable.sum()):
        what = f"{path.name}: {n_bad} of {len(coords)} spectra have m/z that drops or is not finite" + (
            f" or m/z outside the declared scan window {window[0]:g}-{window[1]:g}" if window else ""
        )
        # a replaced .ibd (e.g. a recalibrated one) can decode fine; with a checksum mismatch too, it does not belong
        if n_bad > _MAX_UNDECODABLE * len(coords) or checksum_mismatch:
            raise ValueError(f"{what}: the .ibd does not decode with this .imzML{uuid_note}.")
        logger.warning(what)
    keep = np.flatnonzero((n_peaks > 0) & ~unplaced)
    xy = coords[keep, :2]

    raw_px = _pixel_size(parser)
    d = parser.imzmldict
    dim, count = d.get("max dimension x"), d.get("max count of pixels x")
    dim_px = float(dim) / float(count) if dim and count else None
    px, px_source = _resolve_pixel_size(raw_px, dim_px, _header_unit(head), pixel_size_um)
    if pos2d is not None:  # 3DPosition states no unit and the header is a placeholder: only a stated pitch counts
        px, px_source = (pixel_size_um, "repository text") if pixel_size_um is not None else (None, None)
    measured = None
    if pos3d is not None:
        # registered voxel centres in µm: the spot spacing within a plane is the pixel size (MTBLS176 microbes: 400
        # µm, as stated, while the header says 100); a stated pixel size wins, as registration can stretch it
        # (MTBLS176 pancreas: 60 µm stated, 64.2 µm measured)
        measured = _plane_spacing(pos3d)
        if pixel_size_um is not None:
            px, px_source = pixel_size_um, "repository text"
            if not math.isclose(measured, pixel_size_um, rel_tol=0.05):
                logger.warning(
                    f"{path.name}: the 3DPosition spot spacing is {measured:.1f} µm, not the stated {pixel_size_um} µm; "
                    "using the stated pixel size."
                )
        else:
            px, px_source = measured, "3DPosition spacing"
        spacing = px
    if pos3d is None and px_source not in ("repository text", None) and px is not None and pixel_size_um is not None:
        if not math.isclose(px, pixel_size_um, rel_tol=0.01):
            logger.warning(
                f"{path.name}: {px} µm per pixel from the file ({px_source}), not {pixel_size_um}; using the file."
            )

    uns = {
        "reader": "imzml",
        "imzml": str(path),
        "imzml_mode": "continuous" if "IMS:1000030" in head else "processed" if "IMS:1000031" in head else None,
        "polarity": "positive" if "MS:1000130" in head else "negative" if "MS:1000129" in head else None,
        "analyser": analyser,
        "mz_range": [float(mz_range[0]), float(mz_range[1])],
        "ppm": ppm,
        "ppm_source": ppm_source,
        "feature_space": space,
        "n_spectra_undecodable": n_bad,
        **({"header_repaired": repairs} if repairs else {}),
        "ibd_checksum_mismatch": checksum_mismatch,
        **({"uuid_mismatch": uuid_mismatch} if uuid_mismatch else {}),
        **({"surplus_ibd_bytes": surplus_bytes} if surplus_bytes else {}),
        "n_features": len(var),
        "n_pixels_empty": int((~unplaced).sum() - len(keep)),
        "pixel_size_um": px,
        "pixel_size_source": px_source,
        "pixel_size_header": raw_px,
        "pixel_size_from_dimensions": dim_px,
        "pitch_unknown": px is None,
    }
    if measured is not None:
        uns["measured_spacing_um"] = measured
    if pos2d is not None:
        uns["positions_source"] = "3DPositionX/Y (unit not stated)"
        uns["position_step"] = pos_step
    if unplaced.any():
        uns["spectra_without_position"] = {
            "n": int(unplaced.sum()),
            "x": int(coords[unplaced][0, 0]),
            "y": int(coords[unplaced][0, 1]),
        }
    if pos3d is not None:
        return _set_reader_metadata(
            _sdata_3d(X[keep], var, coords[keep], pos3d[keep], tic[keep], keep, spacing, uns), "imzml"
        )
    obs = pd.DataFrame(
        {
            "x": xy[:, 0],
            "y": xy[:, 1],
            "total_ion_current": tic[keep],
            "region": pd.Categorical([_SHAPES] * len(keep)),
            "instance_id": keep,
        },
        index=pd.Index([f"{x}_{y}" for x, y in xy]),
    )
    if pos2d is not None:
        obs["x_pos"], obs["y_pos"] = pos2d[keep, 0], pos2d[keep, 1]
    adata = ad.AnnData(X=X[keep], obs=obs, var=var)
    adata.obsm["spatial"] = xy.astype(float) - 0.5
    adata.uns["spatialdata_io"] = uns
    _set_observation_unit(adata, None, px)
    table = TableModel.parse(adata, region=_SHAPES, region_key="region", instance_key="instance_id")

    transform = Scale([px, px], axes=("x", "y")) if px is not None else Identity()
    squares = gpd.GeoDataFrame({"geometry": [box(x - 1, y - 1, x, y) for x, y in xy]}, index=keep)
    shapes = ShapesModel.parse(squares, transformations={"global": transform})
    tables = {"table": table}
    if unplaced.any():
        idx = np.flatnonzero(unplaced)
        obs = pd.DataFrame(
            {"spectrum": idx, "total_ion_current": tic[idx]}, index=pd.Index([f"spectrum_{i}" for i in idx])
        )
        tables["spectra_without_position"] = TableModel.parse(ad.AnnData(X=X[idx], obs=obs, var=var.copy()))
    return _set_reader_metadata(SpatialData(shapes={_SHAPES: shapes}, tables=tables), "imzml")


def _positions_3d(path: Path, n: int, axes: str = "XYZ") -> np.ndarray | None:
    """Per-spectrum ``3DPosition<axis>`` userParams of Bruker/SCiLS exports, if every spectrum has them.

    ``axes="XYZ"`` (µm, 3D exports) needs a Z; ``axes="XY"`` is for files with X and Y but no Z (PXD038114).
    """
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if (m.find(b'name="3DPositionZ"') >= 0) != ("Z" in axes):
            return None
        cols = [
            [float(v) for v in re.findall(rb'name="3DPosition%s" value="([-0-9.eE+]+)"' % a.encode(), m)]  # type: ignore[call-overload]
            for a in axes
        ]
    if any(len(c) != n for c in cols):
        return None
    return np.array(cols).T


def _grid(pos: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    """1-based grid indices of 2D positions on a regular raster, and its step (nearest-neighbour spacing)."""
    step = float(np.median(cKDTree(pos).query(pos, k=2)[0][:, 1]))
    grid = np.rint((pos - pos.min(axis=0)) / step)
    if np.abs(grid * step + pos.min(axis=0) - pos).max() > 0.25 * step or len(np.unique(grid, axis=0)) < len(pos):
        raise ValueError(f"{name}: the 3DPositionX/Y positions are not on one regular raster of step {step:g}.")
    return grid.astype(np.int64) + 1, step


def _plane_spacing(pos: np.ndarray) -> float:
    """Median distance to the nearest spectrum of the same plane."""
    d = [cKDTree(p := pos[pos[:, 2] == z, :2]).query(p, k=2)[0][:, 1] for z in np.unique(pos[:, 2])]
    return float(np.median(np.concatenate(d)))


def _sdata_3d(
    X: sp.csr_matrix,
    var: pd.DataFrame,
    grid: np.ndarray,
    pos: np.ndarray,
    tic: np.ndarray,
    keep: np.ndarray,
    px: float,
    uns: dict[str, Any],
) -> SpatialData:
    """One ``msi_pixels_z<µm>`` squares element per plane in µm, all annotated by one table with ``z_um``."""
    regions = np.array([f"{_SHAPES}_z{z:g}" for z in pos[:, 2]])
    obs = pd.DataFrame(
        {
            "x": grid[:, 0],
            "y": grid[:, 1],
            "x_um": pos[:, 0],
            "y_um": pos[:, 1],
            "z_um": pos[:, 2],
            "total_ion_current": tic,
            "region": pd.Categorical(regions),
            "instance_id": keep,
        },
        index=pd.Index([str(i) for i in keep]),
    )
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = pos[:, :2]
    adata.uns["spatialdata_io"] = uns | {"n_planes": len(set(regions))}
    _set_observation_unit(adata, None, px)
    names = sorted({str(r) for r in regions}, key=lambda r: float(r.rsplit("_z", 1)[1]))
    table = TableModel.parse(adata, region=names, region_key="region", instance_key="instance_id")
    h = px / 2
    shapes = {
        name: ShapesModel.parse(
            gpd.GeoDataFrame(
                {"geometry": [box(x - h, y - h, x + h, y + h) for x, y in pos[regions == name, :2]]},
                index=keep[regions == name],
            ),
            transformations={"global": Identity()},
        )
        for name in names
    }
    return SpatialData(shapes=shapes, tables={"table": table})


_MAX_UNDECODABLE = 0.01  # share of spectra that may fail the decode check before the file is refused
# relative slack on the declared scan window: recorded m/z overshoot the nominal window by up to 1.0% (o35nkobijd
# 99-606 for 100-600; iahn64pxwm 1003 for 1000); a mis-decoded .ibd lands orders of magnitude out (tbbpppqd6c 3e38)
_WINDOW_MARGIN = 0.02
# largest m/z decrease within a spectrum that is still order jitter: PXD070149's recalibrated spectra reach 4.4e-6 of
# the m/z, its mis-decoded ones exceed 1e-2
_MZ_DROP_TOLERANCE = 1e-4
_IBD_CHECKSUMS = {"IMS:1000091": "sha1", "IMS:1000090": "md5"}  # "ibd SHA-1", "ibd MD5"


def _check_ibd_checksum(path: Path, head: str) -> dict[str, str] | None:
    """Warn and return both hashes when the .ibd's SHA-1 or MD5 differs from the one the imzML declares.

    The decode check then decides: a mismatched .ibd that also fails it is refused (MTBLS2960).
    """
    for accession, algorithm in _IBD_CHECKSUMS.items():
        if m := re.search(rf'accession="{accession}"[^>]*value="([0-9a-fA-F]+)"', head):
            declared = m[1].lower()
            if not declared.strip("0"):  # value="0": a placeholder, no checksum (12 of 972 deposited imzML)
                return None
            digest = hashlib.new(algorithm)
            with open(_ibd_path(path), "rb") as f:
                while chunk := f.read(1 << 24):
                    digest.update(chunk)
            # one writer pads only the first byte (51 of 972 deposited imzML, MD5: 0DCD2BADDA658989C821C1FF58988F)
            d = digest.digest()
            if declared not in (digest.hexdigest(), f"{d[0]:02x}" + "".join(f"{b:x}" for b in d[1:])):
                logger.warning(
                    f"{path.name}: the .ibd {algorithm} is {digest.hexdigest()}, the imzML declares {declared}"
                )
                return {"algorithm": algorithm, "declared": declared, "ibd": digest.hexdigest()}
            return None
    return None


# one exporter (sddb_z6nri5cdn6 and 4 siblings) writes value="" twice on the m/z array cvParam: invalid XML
_DUP_EMPTY_VALUE = re.compile(rb'(<cvParam\b[^>]*?) value=""([^>]*? value=""[^>]*/>)')


def _repaired_header(path: Path, head: str) -> tuple[bytes | None, list[str]]:
    """The .imzML bytes with known exporter defects repaired in memory (``None`` if there are none), and what was done.

    Only these exact patterns are repaired; any other malformed XML still fails in the parser.
    """
    root_tag = head[head.find("<mzML") : head.find(">", head.find("<mzML"))]
    # pyimzml matches tags in the mzML namespace only; some exports (e.g. PXD053247) omit it, so no spectrum is found
    no_ns = f'xmlns="{_MZML_NS}"' not in root_tag
    dup = _DUP_EMPTY_VALUE.search(head.encode()) is not None
    # pyimzml reads instrument parameters from instrumentConfigurationList and fails on a file without one
    no_instrument = "<instrumentConfigurationList" not in head and "<run" in head
    if not (no_ns or dup or no_instrument):
        return None, []
    data, repairs = path.read_bytes(), []
    if no_ns:
        data = data.replace(b"<mzML", f'<mzML xmlns="{_MZML_NS}"'.encode(), 1)
        repairs.append("mzML namespace added to the root element")
    if dup:
        data, n = _DUP_EMPTY_VALUE.subn(rb"\1\2", data)
        repairs.append(f'a duplicated value="" removed from {n} cvParam(s)')
    if no_instrument:
        data = data.replace(b"<run ", b'<instrumentConfigurationList count="0"/>\n<run ', 1)
        repairs.append("an empty instrumentConfigurationList added (the file has none)")
    return data, repairs


def _uuid_mismatch(path: Path, head: str) -> dict[str, str] | None:
    """The UUID the imzML declares and the one in the .ibd's first 16 bytes, when they differ; recorded, never refused.

    10 of 972 deposited pairs differ, and a re-exported file can decode fine. 30 of 972 store the first three groups
    little-endian, which is accepted.
    """
    m = re.search(r'accession="IMS:1000080"[^>]*?value="([^"]*)"', head)
    declared = re.sub(r"[^0-9a-f]", "", m[1].lower()) if m else ""
    if len(declared) != 32 or not declared.strip("0"):
        return None
    with open(_ibd_path(path), "rb") as f:
        b = f.read(16)
    if len(b) < 16:
        return None  # _check_ibd_length refuses it
    swapped = b[3::-1] + b[5:3:-1] + b[7:5:-1] + b[8:]
    return None if declared in (b.hex(), swapped.hex()) else {"declared": declared, "ibd": b.hex()}


def _check_ibd_length(parser: Any, ibd: Path, note: str = "") -> int:
    """Raise when spectra point past the end of the .ibd (sddb_e5kd42j6uj: 8.2 GB deposited, 13.2 GB referenced).

    Returns the bytes after the last indexed spectrum (sddb_ua4nr72pdh has another section's imzML).
    """
    size = ibd.stat().st_size
    ends = [
        np.asarray(off) + np.asarray(n) * np.dtype(precision).itemsize
        for off, n, precision in (
            (parser.mzOffsets, parser.mzLengths, parser.mzPrecision),
            (parser.intensityOffsets, parser.intensityLengths, parser.intensityPrecision),
        )
    ]
    if (past := int(((ends[0] > size) | (ends[1] > size)).sum())) > 0:
        raise ValueError(
            f"{ibd.name} is {size} bytes, but {past} of {len(ends[0])} spectra point past its end (up to "
            f"{int(max(e.max() for e in ends))} bytes): the .ibd is truncated or not the one this .imzML indexes{note}."
        )
    return size - int(max((e.max() for e in ends if len(e)), default=size))


def _scan_window(head: str) -> tuple[float, float] | None:
    """The declared m/z acquisition range: the widest scan window lower/upper limit in the header, if stated."""
    lo = [float(v) for v in re.findall(r'accession="MS:1000501"[^>]*value="([-0-9.eE+]+)"', head)]
    hi = [float(v) for v in re.findall(r'accession="MS:1000500"[^>]*value="([-0-9.eE+]+)"', head)]
    return (min(lo), max(hi)) if lo and hi else None


def _ibd_path(path: Path) -> Path:
    """The ``.ibd`` next to ``path``, matching the extension case-insensitively.

    A folder holding one ``.imzML`` and one ``.ibd`` pairs them whatever their names (S-BIAD993: ``File1_x_imzml_data.imzml``
    beside ``File2_x_ibd_data.ibd``).
    """
    hits = [p for p in path.parent.glob(f"{path.stem}.*") if p.suffix.lower() == ".ibd"]
    if not hits:
        by_suffix = [[p for p in path.parent.iterdir() if p.suffix.lower() == s] for s in (".imzml", ".ibd")]
        hits = by_suffix[1] if [len(b) for b in by_suffix] == [1, 1] else []
    if not hits:
        raise FileNotFoundError(f"No .ibd next to {path}.")
    return hits[0]


def _header(path: Path, size: int = 4 << 20) -> str:
    """The start of the imzML XML, which holds the file description and instrument configuration."""
    with open(path, "rb") as f:
        return f.read(size).decode("utf-8", errors="replace")


def _analyser(head: str) -> str | None:
    names = " ".join(re.findall(r'<cvParam [^>]*name="([^"]+)"', head)).lower()
    for key, _ in _PPM_BY_ANALYSER:
        if key in names:
            return "orbitrap" if key == "orbitrap" else "fticr"
    return "time-of-flight" if "time-of-flight" in names or "tof" in names.split() else None


def _pixel_size(parser: Any) -> float | None:
    d = parser.imzmldict
    x, y = d.get("pixel size x"), d.get("pixel size y")
    if x is None:
        return None
    if y is not None and not math.isclose(float(x), float(y), rel_tol=1e-3):
        raise ValueError(f"Non-square pixels ({x} x {y} µm) are not supported.")
    return float(x)


def _header_unit(head: str) -> str | None:
    """The unit of the header's pixel size cvParam (IMS:1000046): ``"um"``, another unit's name, or ``None``."""
    m = re.search(r'<cvParam [^>]*accession="IMS:1000046"[^>]*>', head)
    if m is None:
        return None
    acc = re.search(r'unitAccession="([^"]*)"', m.group(0))
    name = re.search(r'unitName="([^"]*)"', m.group(0))
    if acc is None and name is None:
        return None
    if (acc and acc.group(1) == "UO:0000017") or (
        name and name.group(1).lower() in ("micrometer", "micrometre", "µm", "um")
    ):
        return "um"
    return (name or acc).group(1)


def _resolve_pixel_size(
    raw: float | None, dim_px: float | None, unit: str | None, text: float | None
) -> tuple[float | None, str | None]:
    """The pixel size in µm and its source, from the header, the file's dimensions or the repository ``text``.

    FlexImaging writes the pixel area in µm² and some converters a 1.0 placeholder, so the header is checked:

        - 1.0: ``max dimension x / max count of pixels x`` if given (``"imzml dimensions"``), else ``text``;
        - with those dimensions: the side if it matches their ratio, the square root if it matches its square,
          else ``"inconsistent"`` (no pixel size);
        - a unit other than µm: no pixel size (unless ``text``);
        - without dimensions: in µm, above 1000 an area, else the side; without a unit ambiguous (no pixel size,
          unless ``text`` agrees within 5% with the header read as a side or as an area).
    """
    from_text = (text, "repository text") if text is not None else (None, None)
    if raw is None:
        return from_text
    if unit not in (None, "um"):  # a header in another unit (e.g. mm) is not read as µm
        return from_text if text is not None else (None, f"header unit {unit}")
    if raw == 1.0:
        return (dim_px, "imzml dimensions") if dim_px is not None else from_text
    if dim_px is not None:
        if math.isclose(raw, dim_px, rel_tol=_DIM_TOL):
            return raw, "imzml header"
        if math.isclose(raw, dim_px**2, rel_tol=2 * _DIM_TOL):
            return math.sqrt(raw), "imzml header (area->sqrt)"
        logger.warning(
            f"Header pixel size {raw} matches neither max dimension / pixels ({dim_px:.4g} µm) nor its square."
        )
        return None, "inconsistent"
    if raw > _AREA_THRESHOLD and unit == "um":
        return math.sqrt(raw), "imzml header (area->sqrt)"
    if unit is None or raw > _AREA_THRESHOLD:
        if text is not None and any(math.isclose(text, v, rel_tol=_DIM_TOL) for v in (raw, math.sqrt(raw))):
            return from_text
        return None, "ambiguous unitless header"
    return raw, "imzml header"


def _read_features(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    col = df["mz"] if "mz" in df.columns else df.iloc[:, 0]
    return np.unique(pd.to_numeric(col, errors="coerce").dropna().to_numpy(dtype=float))


def _spectra(parser: Any, ibd_path: Path | None = None) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Batches of ``(pixel index, m/z, intensity)`` over all spectra.

    With ``ibd_path`` (continuous mode), the arrays are sliced from a memmap of the ``.ibd``: the same bytes and dtypes
    as :meth:`pyimzml.ImzMLParser.getspectrum` reads, so the results are identical, without a Python read per spectrum.
    """
    n = len(parser.coordinates)
    if ibd_path is not None:
        yield from _spectra_memmap(parser, ibd_path)
        return
    for start in range(0, n, _BATCH):
        pix, mzs, ints = [], [], []
        for i in range(start, min(start + _BATCH, n)):
            mz, it = parser.getspectrum(i)
            pix.append(np.full(len(mz), i, dtype=np.int64))
            mzs.append(np.asarray(mz, dtype=float))
            ints.append(np.asarray(it, dtype=float))
        yield np.concatenate(pix), np.concatenate(mzs), np.concatenate(ints)


def _spectra_memmap(parser: Any, ibd_path: Path) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n = len(parser.coordinates)
    mm = np.memmap(ibd_path, dtype=np.uint8, mode="r")
    mz_type, it_type = np.dtype(parser.mzPrecision), np.dtype(parser.intensityPrecision)
    off, length = parser.mzOffsets[0], parser.mzLengths[0]
    mz = np.asarray(mm[off : off + length * mz_type.itemsize].view(mz_type), dtype=float)
    it_off, it_len = np.asarray(parser.intensityOffsets), np.asarray(parser.intensityLengths)
    for start in range(0, n, _BATCH):
        stop = min(start + _BATCH, n)
        ints = [mm[o : o + k * it_type.itemsize] for o, k in zip(it_off[start:stop], it_len[start:stop], strict=True)]
        counts = it_len[start:stop]
        yield (
            np.repeat(np.arange(start, stop, dtype=np.int64), counts),
            np.tile(mz, stop - start) if (counts == len(mz)).all() else np.concatenate([mz[:k] for k in counts]),
            np.asarray(np.concatenate(ints).view(it_type), dtype=float),
        )


def _bin_totals(parser: Any, step: float, ibd_path: Path | None = None) -> np.ndarray:
    """Total intensity per log-spaced m/z bin (bin ``i`` spans ``exp(i * step)`` to ``exp((i + 1) * step)``)."""
    totals = np.zeros(0)
    for _, mz, it in _spectra(parser, ibd_path):
        ok = mz >= 1  # m/z below 1 is no ion, and its log bin would be negative
        b = np.floor(np.log(mz[ok]) / step).astype(np.int64)
        part = np.bincount(b, weights=it[ok])
        if len(part) > len(totals):
            totals = np.pad(totals, (0, len(part) - len(totals)))
        totals[: len(part)] += part
    return totals


def _bin_lookup(top: np.ndarray, step: float) -> Any:
    """Map m/z to the feature whose peak bin is at most one bin away (maxima are never adjacent)."""

    def lookup(mz: np.ndarray) -> np.ndarray:
        if not len(top):
            return np.full(len(mz), -1)
        b = np.floor(np.log(np.maximum(mz, 1e-12)) / step).astype(np.int64)
        i = np.minimum(np.searchsorted(top, b - 1), len(top) - 1)
        return np.where((np.abs(top[i] - b) <= 1) & (mz >= 1), i, -1)

    return lookup


def _deposited_lookup(feat: np.ndarray, tol: float) -> Any:
    padded = np.r_[-np.inf, feat, np.inf]

    def lookup(mz: np.ndarray) -> np.ndarray:
        i = np.searchsorted(feat, mz)  # feat[i - 1] < mz <= feat[i], as padded[i] and padded[i + 1]
        nearest = np.where(mz - padded[i] <= padded[i + 1] - mz, i - 1, i)
        nearest = np.clip(nearest, 0, len(feat) - 1)
        return np.where(np.abs(feat[nearest] - mz) <= feat[nearest] * tol, nearest, -1)

    return lookup


def _count(
    parser: Any,
    lookup: Any,
    n_feat: int,
    ibd_path: Path | None = None,
    window: tuple[float, float] | None = None,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, tuple[float, float], np.ndarray]:
    """Pixels x features CSR of summed intensities, TIC and peaks per pixel, m/z range, and decode-check failures.

    A spectrum fails the decode check when its m/z drops by more than :data:`_MZ_DROP_TOLERANCE` of the m/z (spectra
    with their own m/z array only), is not finite, or lies outside the declared scan ``window``.
    """
    n = len(parser.coordinates)
    tic, n_peaks = np.zeros(n), np.zeros(n, dtype=np.int64)
    undecodable = np.zeros(n, dtype=bool)
    blocks: list[sp.csr_matrix] = []
    lo, hi, done = np.inf, -np.inf, 0
    for pix, mz, it in _spectra(parser, ibd_path):
        tic += np.bincount(pix, weights=it, minlength=n)
        n_peaks += np.bincount(pix, minlength=n)
        if len(mz):
            lo, hi = min(lo, float(mz.min())), max(hi, float(mz.max()))
            # recalibrated spectra (PXD070149) keep close peaks a few ppm out of order; a mis-decoded .ibd drops by far more.
            # A shared m/z array (continuous mode, ibd_path) may list features in any order (HuBMAP lipid panels).
            if ibd_path is None:
                drop = mz[:-1] - mz[1:] > _MZ_DROP_TOLERANCE * np.abs(mz[:-1])
                undecodable[pix[1:][drop & (pix[1:] == pix[:-1])]] = True
            undecodable[pix[~np.isfinite(mz)]] = True
            if window is not None:
                undecodable[pix[(mz < window[0] * (1 - _WINDOW_MARGIN)) | (mz > window[1] * (1 + _WINDOW_MARGIN))]] = (
                    True
                )
        f = lookup(mz)
        m = f >= 0
        # stacked row blocks: adding n x n_feat blocks was quadratic in the number of batches. Each block runs from
        # the rows done so far to its last pixel, so empty spectra at either end of a batch keep their rows.
        end = int(pix.max()) + 1 if len(pix) else done
        blocks.append(sp.csr_matrix((it[m].astype(np.float32), (pix[m] - done, f[m])), shape=(end - done, n_feat)))
        done = end
    blocks.append(sp.csr_matrix((n - done, n_feat), dtype=np.float32))  # trailing spectra without peaks
    return sp.vstack(blocks, format="csr"), tic, n_peaks, (lo, hi), undecodable
