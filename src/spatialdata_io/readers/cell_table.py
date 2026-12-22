from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from spatialdata import SpatialData, sanitize_name
from spatialdata._logging import logger
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import BaseTransformation, Identity, Scale

from spatialdata_io.readers._utils._features import (
    BLANK_NAME_RULES,
    FEATURE_TYPES,
    feature_types_by_name,
    split_by_feature_type,
)
from spatialdata_io.readers._utils._utils import _set_observation_unit, _set_reader_metadata
from spatialdata_io.readers.visium import _apply_barcode_rule

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

__all__ = ["cell_table"]

VIZGEN_METADATA_COLUMNS: tuple[str, ...] = (
    "fov",
    "volume",
    "center_x",
    "center_y",
    "min_x",
    "max_x",
    "min_y",
    "max_y",
    "anisotropy",
    "transcript_count",
    "perimeter_area_ratio",
    "solidity",
    "EntityID",
)

_UNITS = ("um", "mm", "px", "unknown")
_DEFAULT_RADIUS_UM = 5.0
_REGION_KEY = "region"
_INSTANCE_KEY = "cell_id"


def _read_delimited(path: str | Path, skiprows: int = 0, **kwargs: Any) -> pd.DataFrame:
    """Read a delimited text file; the delimiter follows the suffix (``.gz`` ignored).

    Extra keyword arguments (e.g. ``dtype``, ``nrows``) go to :func:`pandas.read_csv`.
    """
    path = Path(path)
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    suffix = suffixes[-1] if suffixes else ""
    if suffix == ".csv":
        sep = ","
    elif suffix in (".tsv", ".txt"):
        sep = "\t"
    else:
        raise ValueError(f"Unsupported file type {path.name!r}: expected .csv, .tsv or .txt (optionally .gz).")
    return pd.read_csv(path, sep=sep, skiprows=skiprows, **kwargs)


def _transformation(unit: str, pixel_size: float | None) -> tuple[BaseTransformation, float]:
    """Return the transformation to ``global`` (µm) and the µm per coordinate unit.

    ``"unknown"``: ``global`` holds the deposit's own coordinates (``Identity``), with no µm scale.
    """
    if unit in ("um", "unknown"):
        return Identity(), 1.0
    factor = 1000.0 if unit == "mm" else float(pixel_size)  # type: ignore[arg-type]
    return Scale([factor, factor], axes=("x", "y")), factor


def _positive(obs: pd.DataFrame, column: str) -> np.ndarray:
    values = obs[column].to_numpy(dtype=float)
    if not np.all(values > 0):  # also catches NaN
        raise ValueError(
            f"Column {column!r} has missing or non-positive values, so no cell radius can be derived from it; "
            "pass cell_radius."
        )
    return values


def _resolve_radius(
    obs: pd.DataFrame,
    unit: str,
    cell_radius: float | None,
    area_column: str | None,
    factor: float,
    coords: np.ndarray | None = None,
) -> tuple[str, float | np.ndarray]:
    if cell_radius is not None and area_column is not None:
        raise ValueError("Pass cell_radius or area_column, not both.")
    if cell_radius is not None:
        return "stated", float(cell_radius)
    if area_column is not None:
        if area_column not in obs.columns:
            raise ValueError(f"Missing area_column {area_column!r} in the cell metadata.")
        area = obs[area_column].to_numpy(dtype=float)
        if not np.any(area > 0):
            _positive(obs, area_column)  # raises: no cell has an area
        # a cell without an area (GSE227044 Baysor: 1-3 transcripts, no outline) gets no circle, never a guessed size
        return f"derived:{area_column}", factor * np.sqrt(np.where(area > 0, area, np.nan) / np.pi)
    if unit == "um":
        if "volume" in obs.columns:
            volume = _positive(obs, "volume")
            return "derived:volume", np.cbrt(3 * volume / (4 * np.pi))
        if "area" in obs.columns:
            area = _positive(obs, "area")
            return "derived:area", np.sqrt(area / np.pi)
    if unit == "unknown" and coords is not None and len(coords) > 1:
        # no µm, so no 5 µm default: half the median distance to the nearest other cell, in the deposit's own unit
        from scipy.spatial import cKDTree

        distance, _ = cKDTree(coords).query(coords, k=2)
        return "derived:half_median_nearest_neighbour", float(np.median(distance[:, 1])) / 2
    return "default", _DEFAULT_RADIUS_UM


def _rename_invalid_columns(obs: pd.DataFrame) -> list[list[str]]:
    """Rename in place the obs columns SpatialData cannot store ("Topic 1"); the ``[deposited, stored]`` name pairs.

    Two columns that would share a name (ignoring case, as SpatialData compares them) raise: none is dropped.
    """
    stored = [sanitize_name(str(c), is_dataframe_column=True) for c in obs.columns]
    by_name: dict[str, list[str]] = {}
    for old, new in zip(obs.columns, stored, strict=True):
        by_name.setdefault(new.lower(), []).append(str(old))
    if clash := [names for names in by_name.values() if len(names) > 1]:
        raise ValueError(f"obs columns {clash[0]} map to the same name after replacing characters SpatialData refuses.")
    renamed = [[str(old), new] for old, new in zip(obs.columns, stored, strict=True) if str(old) != new]
    obs.columns = pd.Index(stored)
    return renamed


def _build(
    X: pd.DataFrame | sp.spmatrix,
    var_names: pd.Index,
    obs: pd.DataFrame,
    *,
    unit: str,
    pixel_size: float | None,
    x: str,
    y: str,
    split_by: str | None,
    cell_radius: float | None,
    n_coordinates_unmatched: int,
    area_column: str | None = None,
    coordinate_labels: tuple[str, str] | None = None,
    var: pd.DataFrame | None = None,
    controls: Literal["keep", "drop"] = "keep",
    keep_noninteger: bool = False,
    feature_types: Mapping[str, str] | None = None,
    feature_units: Mapping[str, str] | None = None,
) -> SpatialData:
    """Validate counts and assemble the SpatialData object.

    Parameters
    ----------
    X
        Cells x genes counts, in the row order of ``obs``.
    var_names
        Feature names; those containing ``blank`` (case-insensitive) are typed ``Blank Codeword``.
    obs
        Per-cell metadata indexed by the string cell id; must contain the ``x`` and ``y`` columns.
    unit, pixel_size, x, y, split_by, cell_radius, area_column
        See :func:`cell_table`.
    n_coordinates_unmatched
        Number of coordinate rows dropped because they have no counts; recorded in ``uns``.
    coordinate_labels
        Names recorded in ``uns`` for ``x`` and ``y`` instead of the column names (e.g. for ``obsm`` sources).
    var
        Per-feature metadata indexed by ``var_names`` (e.g. from an h5ad file), kept in ``table.var``. Its
        ``feature_types`` column, if any, types the features instead of the names.
    controls, keep_noninteger, feature_types, feature_units
        See :func:`cell_table`.
    """
    for col in (x, y):
        if col not in obs.columns:
            raise ValueError(f"Coordinate column {col!r} not found; available columns: {list(obs.columns)[:10]}.")

    n_nan = int(obs[[x, y]].isna().to_numpy().any(axis=1).sum())
    if n_nan:
        raise ValueError(f"{n_nan} cells have NaN (missing) coordinates in columns {x!r} / {y!r}.")

    # Element name per cell; ids only need to be unique within a split.
    region_of = np.full(len(obs), "cells", dtype=object)
    if split_by is not None:
        if split_by not in obs.columns:
            raise ValueError(f"split_by column {split_by!r} not found; available columns: {list(obs.columns)[:10]}.")
        split_values = obs[split_by]
        if split_values.isna().any():
            raise ValueError(f"split_by column {split_by!r} has {int(split_values.isna().sum())} missing values.")
        safe = {v: re.sub("[^A-Za-z0-9_]", "_", str(v)) for v in split_values.unique()}
        by_name: dict[str, list[str]] = {}
        for v, sv in safe.items():
            by_name.setdefault(sv.lower(), []).append(str(v))  # case-insensitive: stores may lowercase paths
        clash = [vs for vs in by_name.values() if len(vs) > 1]
        if clash:
            raise ValueError(
                f"Values of {split_by!r} {clash[0]} map to the same element name after replacing characters "
                "other than letters, digits and '_' (compared case-insensitively)."
            )
        region_of = split_values.map({v: f"cells_{sv}" for v, sv in safe.items()}).to_numpy(dtype=object)
    for _, ids in obs.index.to_series().groupby(region_of):
        if not ids.is_unique:
            dup = ids[ids.duplicated()].unique()[:5].tolist()
            raise ValueError(f"Found duplicate cell ids, for example {dup}.")
    obs = obs.copy()
    for col in (_INSTANCE_KEY, _REGION_KEY):
        if col in obs.columns:
            logger.warning(f"Column {col!r} in the input is reserved by cell_table(); renamed to '{col}_original'.")
            obs = obs.rename(columns={col: f"{col}_original"})
    if not obs.index.is_unique:  # same id in several splits: keep AnnData's index unique
        prefix = region_of.astype(str)
        obs.index = pd.Index([f"{r[len('cells_') :]}_{i}" for r, i in zip(prefix, obs.index, strict=True)])
        if not obs.index.is_unique:
            dup = obs.index[obs.index.duplicated()].unique()[:5].tolist()
            raise ValueError(f"Cell ids are not unique after prefixing them with the split value, for example {dup}.")

    csr = sp.csr_matrix(cast("Any", X.to_numpy() if isinstance(X, pd.DataFrame) else X))
    # NaN in a typed non-count column (zenodo:4953173: no Fos for the naive animals) means "not measured"
    nan_ok = np.isin(np.asarray(var_names), list(feature_types or ()))[csr.indices] & np.isnan(csr.data)
    integer = not nan_ok.any() and bool(np.all(np.mod(csr.data, 1) == 0))
    if not integer and not keep_noninteger:
        raise ValueError(
            "Found non-integer values in the counts; this looks like a normalized matrix. "
            "cell_table() only reads raw integer counts; pass keep_noninteger=True to keep the deposited values."
        )
    if integer:
        i32 = np.iinfo(np.int32)
        fits = csr.data.size == 0 or (csr.data.min() >= 0 and csr.data.max() <= i32.max)
        x_dtype = "int32" if fits else "int64"
    else:
        if not np.all(np.isfinite(csr.data[~nan_ok])) or np.nanmin(csr.data) < 0:
            raise ValueError(
                "Found negative, NaN or infinite values in the matrix; keep_noninteger only keeps finite values >= 0."
            )
        x_dtype = "float32"
    csr = sp.csr_matrix(csr.astype(x_dtype))

    n = len(obs)
    obs[_INSTANCE_KEY] = np.arange(n)
    # the string ids stay the index; an index named like the id column ("cell_id") clashes with the instance key on write
    obs.index.name = None
    transformation, factor = _transformation(unit, pixel_size)
    source, radius_um = _resolve_radius(
        obs, unit, cell_radius, area_column, factor, obs[[x, y]].to_numpy(dtype=float)
    )

    var_frame = var.copy() if var is not None else pd.DataFrame(index=var_names)
    if FEATURE_TYPES not in var_frame:
        var_frame[FEATURE_TYPES] = feature_types_by_name(var_frame.index, BLANK_NAME_RULES)
    if feature_types:
        if missing := sorted(set(feature_types) - set(var_frame.index)):
            raise ValueError(f"feature_types names columns the table does not have: {missing[:5]}")
        var_frame[FEATURE_TYPES] = [feature_types.get(n, t) for n, t in var_frame[FEATURE_TYPES].items()]
    if feature_units is not None:
        if missing := sorted(set(var_frame[FEATURE_TYPES]) - set(feature_units)):
            raise ValueError(f"feature_units gives no unit for the feature type(s) {missing}")
        var_frame["unit"] = var_frame[FEATURE_TYPES].map(feature_units)
    adata = ad.AnnData(X=csr, obs=obs, var=var_frame)
    adata.obsm["spatial"] = obs[[x, y]].to_numpy(dtype=float)

    adata.obs[_REGION_KEY] = pd.Categorical(region_of)
    renamed = _rename_invalid_columns(adata.obs)

    coords = obs[[x, y]].to_numpy(dtype=float)
    radius = np.broadcast_to(np.asarray(radius_um) / factor, (n,))
    shapes_by_region: dict[str, Any] = {}
    for region in adata.obs[_REGION_KEY].cat.categories:
        pos = np.flatnonzero((region_of == region) & np.isfinite(radius))  # rows without a radius: no shape
        shapes_by_region[region] = ShapesModel.parse(
            coords[pos],
            geometry=0,
            radius=radius[pos],
            index=pd.Index(pos),
            transformations={"global": transformation},
        )

    table = TableModel.parse(adata, region=list(shapes_by_region), region_key=_REGION_KEY, instance_key=_INSTANCE_KEY)
    xy_labels = coordinate_labels or (x, y)
    table.uns["spatialdata_io"] = {
        "reader": "cell_table",
        "coordinates": {"x": xy_labels[0], "y": xy_labels[1], "unit": unit, "pixel_size": pixel_size},
        "radius": {
            "source": source,
            "median": float(np.nanmedian(radius_um)),
            "min": float(np.nanmin(radius_um)),
            "max": float(np.nanmax(radius_um)),
            **(
                {"rows_without_shape": int(k), "why": f"{area_column} absent or not positive: no circle, the row stays"}
                if (k := int((~np.isfinite(radius)).sum()))
                else {}
            ),
            **({"unit": "deposit's own (unknown)"} if unit == "unknown" else {}),  # else µm
        },
        "x_dtype": x_dtype,
        "integer_counts": integer,
        "n_coordinates_unmatched": n_coordinates_unmatched,
    }
    if renamed:
        table.uns["spatialdata_io"]["renamed_columns"] = renamed
    if feature_types:
        table.uns["spatialdata_io"]["feature_split"] = "the deposit stored these features in one matrix; split by unit"
    sdata = SpatialData(shapes=shapes_by_region, tables=split_by_feature_type(table, controls=controls))
    for table in sdata.tables.values():
        _set_observation_unit(table, "cell", None)
    return _set_reader_metadata(sdata, "cell_table")


def _read_wide(
    counts: Path,
    *,
    x: str,
    y: str,
    cell_id: str | None,
    split_by: str | None,
    metadata_columns: Sequence[str] | None,
    skiprows: int,
    nan_ok: Collection[str] = (),
) -> tuple[pd.DataFrame, pd.Index, pd.DataFrame]:
    header = _read_delimited(counts, skiprows, nrows=0).columns
    id_col = cell_id if cell_id is not None else header[0]
    df = _read_delimited(counts, skiprows, dtype={id_col: str} if id_col in header else None)
    required = [id_col, x, y] + ([split_by] if split_by is not None else [])
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in {counts.name}; available columns: {list(df.columns)[:10]}.")
    if metadata_columns is None:
        meta = [c for c in VIZGEN_METADATA_COLUMNS if c in df.columns]
    else:
        meta = list(metadata_columns)
    meta = [c for c in dict.fromkeys([*meta, x, y, *([split_by] if split_by else [])]) if c != id_col]
    missing = [c for c in meta if c not in df.columns]
    if missing:
        raise ValueError(f"Metadata columns {missing} not found in {counts.name}.")
    df = _drop_unnamed(df, id_col, counts.name)
    gene_cols = [c for c in df.columns if c != id_col and c not in meta]
    bad = [c for c in gene_cols if not pd.api.types.is_numeric_dtype(df[c]) or (c not in nan_ok and df[c].isna().any())]
    if bad:
        raise ValueError(
            f"Gene columns {bad[:5]} in {counts.name} are non-numeric or contain missing values; "
            "pass the non-gene columns in metadata_columns."
        )
    ids = df[id_col].astype(str)
    obs = df[meta].copy()
    obs.index = pd.Index(ids, name=None)
    genes = df[gene_cols]
    return genes, pd.Index(gene_cols), obs


_FEATURE_NAMES = ("features", "genes", "feats")
_BARCODE_NAMES = ("barcodes", "cells", "obs")
_FEATURE_SUFFIXES = (".tsv", ".tsv.gz", ".txt", ".txt.gz", ".csv", ".csv.gz")
_BARCODE_SUFFIXES = _FEATURE_SUFFIXES[:4]  # no .csv: a cells.csv next to the matrix is usually the coordinates


def _mtx_stem(path: Path) -> str:
    name = path.name
    for ext in (".mtx.gz", ".mtx"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


def _find_sibling(path: Path, bases: tuple[str, ...], stem_suffix: str, suffixes: tuple[str, ...]) -> Path | None:
    stem = _mtx_stem(path)
    prefixes = [""]
    if stem.lower().endswith("matrix") and (len(stem) == 6 or stem[-7] in "_."):
        prefixes.append(stem[:-6])  # GEO: <prefix>matrix.mtx.gz next to <prefix>features.tsv.gz
    candidates = [f"{prefix}{base}{ext}" for prefix in prefixes for base in bases for ext in suffixes]
    candidates += [f"{stem}_{stem_suffix}{ext}" for ext in suffixes]
    for cand in candidates:
        if (path.parent / cand).is_file():
            return path.parent / cand
    return None


def _read_names(path: Path) -> pd.Index:
    """Read the first column of a header-less name list."""
    sep = "," if path.name.lower().replace(".gz", "").endswith(".csv") else "\t"
    return pd.Index(pd.read_csv(path, sep=sep, header=None, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0])


def _infer_rows_are_genes(
    row_ids: pd.Index, col_ids: pd.Index, coord_ids: pd.Index, genes_as_rows: bool | None
) -> bool:
    if genes_as_rows is not None:
        return genes_as_rows
    rows_hit = bool(row_ids.isin(coord_ids).any())
    cols_hit = bool(col_ids.isin(coord_ids).any())
    if rows_hit == cols_hit:
        reason = "both axes" if rows_hit else "neither axis"
        raise ValueError(
            f"Cannot infer the orientation of the counts: {reason} match the coordinate cell ids. "
            "Set genes_as_rows=True (genes in rows) or genes_as_rows=False (cells in rows)."
        )
    return cols_hit


def _read_counts(
    path: Path,
    *,
    genes_as_rows: bool | None,
    coord_ids: pd.Index,
    skiprows: int,
    id_columns: Sequence[str] | None = None,
    sep: str = "_",
) -> tuple[pd.DataFrame | sp.spmatrix, pd.Index, pd.Index]:
    """Read a counts file with its own axis labels and return cells x genes.

    Parameters
    ----------
    path
        Delimited file (either orientation, first column holds the row labels) or ``.mtx(.gz)``. For
        ``.mtx`` the labels come from sibling files named ``{features,genes}`` (``.tsv``/``.txt``/``.csv``) and
        ``{barcodes,cells}`` (``.tsv``/``.txt``), optionally ``.gz`` and optionally behind the prefix of a
        ``<prefix>matrix.mtx`` name, or ``<stem>_feats`` and ``<stem>_obs``.
    genes_as_rows
        Orientation; ``None`` infers it from the overlap of the axis labels with ``coord_ids``.
    coord_ids
        String cell ids of the coordinates file.
    skiprows
        Leading lines to skip in a delimited file.
    id_columns
        Columns of a delimited file whose joined values are the cell ids (cells in rows).

    Returns
    -------
    The cells x genes counts (dense frame or sparse matrix), the gene names and the string cell ids.
    """
    if path.name.lower().endswith((".mtx", ".mtx.gz")):
        feats_path = _find_sibling(path, _FEATURE_NAMES, "feats", _FEATURE_SUFFIXES)
        obs_path = _find_sibling(path, _BARCODE_NAMES, "obs", _BARCODE_SUFFIXES)
        if feats_path is None or obs_path is None:
            raise ValueError(
                f"Could not find the label files next to {path.name}: expected features.tsv(.gz) or genes.tsv(.gz) "
                f"and barcodes.tsv(.gz) or cells.tsv(.gz) (or {_mtx_stem(path)}_feats.* and {_mtx_stem(path)}_obs.*) "
                f"in {path.parent}."
            )
        feats, barcodes = _read_names(feats_path), _read_names(obs_path)
        mat = sp.csr_matrix(scipy.io.mmread(path, spmatrix=True))
        shape = mat.shape
        if genes_as_rows is None and len(feats) != len(barcodes):
            genes_as_rows = shape == (len(feats), len(barcodes))
        if genes_as_rows is None:
            genes_as_rows = _infer_rows_are_genes(feats, barcodes, coord_ids, None)
        rows, cols = (feats, barcodes) if genes_as_rows else (barcodes, feats)
        if shape != (len(rows), len(cols)):
            raise ValueError(
                f"{path.name} has shape {shape} but the label files give {len(rows)} rows x {len(cols)} columns."
            )
        return (mat.T.tocsr(), feats, barcodes) if genes_as_rows else (mat, feats, barcodes)

    if id_columns is None and genes_as_rows is not None:
        return _read_counts_chunked(path, skiprows, genes_as_rows)
    if id_columns is not None:  # a separate counts file keyed by several columns, e.g. CosMx exprMat (fov, cell_ID)
        df = _composite_index(
            _read_delimited(path, skiprows, dtype=dict.fromkeys(id_columns, str)), id_columns, path.name, sep
        )
    else:
        df = _read_delimited(path, skiprows, dtype={0: str})
    if isinstance(df.index, pd.RangeIndex):
        df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    rows_are_genes = _infer_rows_are_genes(df.index, df.columns, coord_ids, genes_as_rows)
    if rows_are_genes:
        df = df.T
    return df, pd.Index(df.columns), pd.Index(df.index)


_COUNT_CHUNK_ROWS = 500


def _read_counts_chunked(path: Path, skiprows: int, genes_as_rows: bool) -> tuple[sp.csr_matrix, pd.Index, pd.Index]:
    """A delimited counts file of stated orientation, read in row chunks into sparse: cells x genes, genes, cell ids.

    A 200,000-bead DGE (GSE283159) is ~40 GB dense. A missing value (a row cut short, GSE190094) or a non-numeric
    column raises.
    """
    ids, blocks, cols = [], [], None
    for chunk in _read_delimited(path, skiprows, dtype={0: str}, index_col=0, chunksize=_COUNT_CHUNK_ROWS):
        if chunk.isna().to_numpy().any():
            raise ValueError(
                f"{path.name}: rows {list(chunk.index[chunk.isna().any(axis=1)][:3])} have missing values."
            )
        if not all(pd.api.types.is_numeric_dtype(d) for d in chunk.dtypes):
            raise ValueError(f"{path.name}: non-numeric count columns near rows {list(chunk.index[:3])}.")
        ids.append(chunk.index.astype(str))
        blocks.append(sp.csr_matrix(chunk.to_numpy()))
        cols = chunk.columns.astype(str)
    if cols is None:
        raise ValueError(f"{path.name} has no data rows.")
    mat, rows = sp.vstack(blocks).tocsr(), pd.Index(np.concatenate(ids))
    return (mat.T.tocsr(), rows, pd.Index(cols)) if genes_as_rows else (mat, pd.Index(cols), rows)


def _composite_index(df: pd.DataFrame, columns: Sequence[str], name: str, sep: str = "_") -> pd.DataFrame:
    """Index ``df`` by its ``columns`` joined with ``_`` (e.g. CosMx ``fov`` + ``cell_ID``) and drop them."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Id columns {missing} not found in {name}; available columns: {list(df.columns)[:10]}.")
    df.index = pd.Index(df[list(columns)].astype(str).agg(sep.join, axis=1), name="_".join(columns))
    return df.drop(columns=list(columns))


def _read_coordinates(
    path: Path,
    *,
    cell_id: str | Sequence[str] | None,
    skiprows: int,
    columns: Sequence[str] | None = None,
    sep: str = "_",
    query: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    if path.name.lower().endswith(".h5ad"):
        return _h5ad_coordinates(path, query)
    if query:
        raise ValueError(f"coordinates_query selects rows of an .h5ad coordinates file, not {path.name}.")
    if columns is not None:  # no header row: every line is a cell, skiprows belongs to the counts file
        ids = [cell_id] if isinstance(cell_id, str) else list(cell_id or columns[:1])
        df = _read_delimited(path, header=None, names=list(columns), dtype=dict.fromkeys(ids, str))
        df = _composite_index(df, ids, path.name, sep) if len(ids) > 1 else df.set_index(ids[0])
        df.index = pd.Index(df.index.astype(str))
        if not df.index.is_unique:
            dup = df.index[df.index.duplicated()].unique()[:5].tolist()
            raise ValueError(f"Found duplicate cell ids in {path.name}, for example {dup}.")
        return df
    if cell_id is not None and not isinstance(cell_id, str):
        df = _composite_index(
            _read_delimited(path, skiprows, dtype=dict.fromkeys(cell_id, str)), cell_id, path.name, sep
        )
        if not df.index.is_unique:
            dup = df.index[df.index.duplicated()].unique()[:5].tolist()
            raise ValueError(f"Found duplicate cell ids in {path.name}, for example {dup}.")
        return df
    header = _read_delimited(path, skiprows, nrows=0).columns
    named = [c for c in header if not str(c).startswith("Unnamed:")]
    id_col = cell_id if cell_id is not None else (named[0] if named else header[0])
    if id_col not in header:
        raise ValueError(f"Column {id_col!r} not found in {path.name}; available columns: {list(header)[:10]}.")
    df = _read_delimited(path, skiprows, dtype={id_col: str})
    df = _drop_unnamed(df, id_col, path.name)
    df.index = pd.Index(df[id_col].astype(str))
    df = df.drop(columns=id_col)
    if not df.index.is_unique:
        dup = df.index[df.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"Found duplicate cell ids in {path.name}, for example {dup}.")
    return df


def _h5ad_coordinates(path: Path, query: Mapping[str, str] | None) -> pd.DataFrame:
    """``obs`` rows of an h5ad matching ``query`` (``obs[col] == value``), with ``obsm`` positions as columns.

    The positions go to ``obsm_<key>_0`` / ``_1``. GSE329112: one series h5ad holds the positions of every puck's beads.
    """
    a = ad.read_h5ad(path, backed="r")
    obs = cast("Any", a.obs)
    mask = np.ones(len(obs), dtype=bool)
    for col, value in (query or {}).items():
        mask &= obs[col].astype(str).to_numpy() == str(value)
    if not mask.any():
        raise ValueError(f"No row of {path.name} matches coordinates_query {dict(query or {})}.")
    df = obs.loc[mask].copy()
    for key in _OBSM_COORDINATE_KEYS:
        if key in a.obsm:
            xy = np.asarray(a.obsm[key])[mask]
            df[f"obsm_{key}_0"], df[f"obsm_{key}_1"] = xy[:, 0], xy[:, 1]
    a.file.close()
    df.index = pd.Index(df.index.astype(str))
    if not df.index.is_unique:
        raise ValueError(
            f"Found duplicate cell ids in {path.name}, for example {df.index[df.index.duplicated()][:5].tolist()}."
        )
    return df


def _read_long(
    counts: Path,
    coordinates: Path | None,
    *,
    columns: Sequence[str],
    x: str,
    y: str,
    cell_id: str | Sequence[str] | None,
    skiprows: int,
    coordinates_columns: Sequence[str] | None,
    sep: str,
    empty_gene_name: str | None = None,
    duplicates: Literal["raise", "sum"] = "raise",
    position_mismatch: Literal["raise", "record"] = "raise",
    index_labels: Sequence[str | Path] | None = None,
    index_base: int = 1,
) -> tuple[sp.spmatrix, pd.Index, pd.DataFrame, int, dict[str, Any]]:
    """Cells x genes from a long table (one row per cell and gene) and the cells' positions.

    Positions come from ``coordinates`` (joined by cell id) or else from the ``x``/``y`` columns of the long table,
    which must hold one position per cell. When both have them, they must agree.
    """
    id_col, gene_col, count_col = columns
    # names stay text: "NA" or "nan" is a name, never a missing value
    df = _read_delimited(counts, skiprows, dtype={id_col: str, gene_col: str}, keep_default_na=False, na_values={})
    if missing := [c for c in (id_col, gene_col, count_col) if c not in df.columns]:
        raise ValueError(f"Columns {missing} not found in {counts.name}; available columns: {list(df.columns)[:10]}.")
    extra: dict[str, Any] = {}
    if empty_gene_name is not None and (empty := df[gene_col] == "").any():
        if (df[gene_col] == empty_gene_name).any():
            raise ValueError(f"{counts.name}: empty_gene_name {empty_gene_name!r} is already a gene.")
        extra["empty_gene"] = {
            "name": empty_gene_name,
            "rows": int(empty.sum()),
            "counts": float(pd.to_numeric(df.loc[empty, count_col]).sum()),
        }
        df.loc[empty, gene_col] = empty_gene_name
    for col in (id_col, gene_col):
        if (empty := df[col] == "").any():
            ex = df.loc[empty].head(3).values.tolist()
            raise ValueError(
                f"{counts.name}: {int(empty.sum())} rows have an empty {col!r}, for example {ex}."
                + (" Set empty_gene_name to keep them under a name." if col == gene_col else "")
            )
    if (dup := df.duplicated([id_col, gene_col], keep=False)).any():
        if duplicates != "sum":
            ex = df.loc[dup, [id_col, gene_col]].head(3).values.tolist()
            raise ValueError(
                f"{counts.name} lists a cell and gene twice, for example {ex}; counts are never summed "
                "unless duplicates='sum'."
            )
        extra["duplicates_summed"] = {  # the sparse build below adds them up
            "rows": int(dup.sum()),
            "pairs": int(df.loc[dup, [id_col, gene_col]].drop_duplicates().shape[0]),
            "counts": float(pd.to_numeric(df.loc[dup, count_col]).sum()),
        }
    if index_labels is not None:  # the id and gene columns index the first column of two label files
        cells, genes = (
            _read_delimited(counts.parent / p, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0].to_numpy()
            for p in index_labels  # a relative name resolves next to the counts file (an absolute path stays)
        )
        if len(set(cells)) != len(cells):
            raise ValueError(f"{counts.parent / index_labels[0]}: cell names repeat.")
        rows, cols = (pd.to_numeric(df[c]).to_numpy() - index_base for c in (id_col, gene_col))
        for idx, n, c in ((rows, len(cells), id_col), (cols, len(genes), gene_col)):
            if idx.min() < 0 or idx.max() >= n:
                raise ValueError(
                    f"{counts.name}: {c!r} index {int(idx.max()) + index_base} or {int(idx.min()) + index_base} is "
                    f"outside the {n} labels with index_base={index_base}."
                )
    else:
        cells, rows = np.unique(df[id_col].to_numpy(), return_inverse=True)
        genes, cols = np.unique(df[gene_col].to_numpy(), return_inverse=True)
    X = sp.csr_matrix((df[count_col].to_numpy(), (rows, cols)), shape=(len(cells), len(genes)))
    cell_ids = pd.Index(cells.astype(str))
    own = None
    if x in df.columns and y in df.columns:
        g = df.groupby(id_col, sort=True)[[x, y]]
        if (g.nunique() > 1).any(axis=None):
            raise ValueError(f"{counts.name}: a cell has more than one position in {x!r}/{y!r}.")
        own = g.first()
        own.index = own.index.astype(str)
    n_unmatched = 0
    if coordinates is not None and own is not None:
        # the counts place every cell; the coordinates file only annotates the cells it lists
        coords = _read_coordinates(coordinates, cell_id=cell_id, skiprows=0, columns=coordinates_columns, sep=sep)
        listed = cell_ids[cell_ids.isin(coords.index)]
        if {x, y} <= set(coords.columns):
            d = np.hypot(*(own.loc[listed, [x, y]].to_numpy(float) - coords.loc[listed, [x, y]].to_numpy(float)).T)
            if (d > 1e-3).any():  # text formatting differs below 1e-3 (e.g. 15 vs 17 digits)
                if position_mismatch != "record":
                    raise ValueError(
                        f"The positions in {counts.name} and {coordinates.name} disagree (up to {d.max():.3g}); "
                        "position_mismatch='record' places cells by the counts file and records the offset."
                    )
                extra["position_offset_px"] = {
                    "p50": float(np.median(d)),
                    "max": float(d.max()),
                    "spots": int((d > 1e-3).sum()),
                }
        obs = own.loc[cell_ids].join(coords.drop(columns=[x, y], errors="ignore"))
        n_unmatched = int((~coords.index.isin(cell_ids)).sum())
        extra["cells_without_coordinates_row"] = int(len(cell_ids) - len(listed))
    elif coordinates is not None:
        coords = _read_coordinates(coordinates, cell_id=cell_id, skiprows=0, columns=coordinates_columns, sep=sep)
        obs, n_unmatched = _join_coordinates(cell_ids, coords, counts.name, coordinates.name)
    elif own is not None:
        obs = own.loc[cell_ids]
    else:
        raise ValueError(f"No positions: {counts.name} has no {x!r}/{y!r} columns and no coordinates file was given.")
    return X, pd.Index(genes.astype(str)), obs, n_unmatched, extra


def _read_split(
    counts: Path,
    coordinates: Path,
    *,
    cell_id: str | Sequence[str] | None,
    genes_as_rows: bool | None,
    skiprows: int,
    coordinates_columns: Sequence[str] | None = None,
    sep: str = "_",
    barcode_rule: Mapping[str, str] | None = None,
    coordinates_order: Literal["ids", "counts"] = "ids",
    allow_missing: bool = False,
) -> tuple[pd.DataFrame | sp.spmatrix, pd.Index, pd.DataFrame, int]:
    if coordinates_order == "counts":  # GSE197353: the depositor states the rows follow the counts' cell order
        X, var_names, cell_ids = _read_counts(
            counts, genes_as_rows=genes_as_rows, coord_ids=pd.Index([]), skiprows=skiprows
        )
        coords = (
            _read_delimited(coordinates, header=None, names=list(coordinates_columns))
            if coordinates_columns is not None
            else _read_delimited(coordinates)
        )
        if len(coords) != len(cell_ids):
            raise ValueError(
                f"coordinates_order='counts' joins by row order, but {coordinates.name} has {len(coords)} rows and "
                f"{counts.name} {len(cell_ids)} cells."
            )
        coords.index = cell_ids
        return X, var_names, coords, 0
    coords = _read_coordinates(coordinates, cell_id=cell_id, skiprows=skiprows, columns=coordinates_columns, sep=sep)
    composite = cell_id is not None and not isinstance(cell_id, str)
    X, var_names, cell_ids = _read_counts(
        counts,
        genes_as_rows=False if composite else genes_as_rows,
        coord_ids=coords.index,
        skiprows=skiprows,
        id_columns=cell_id if composite else None,
        sep=sep,
    )
    deposited = cell_ids
    if barcode_rule:
        cell_ids = _apply_barcode_rule(cell_ids, barcode_rule, counts.name)
    obs, n_unmatched = _join_coordinates(cell_ids, coords, counts.name, coordinates.name, allow_missing)
    if barcode_rule:
        obs["barcode_deposited"] = deposited.astype(str).to_numpy()
    return X, var_names, obs, n_unmatched


def _join_coordinates(
    cell_ids: pd.Index, coords: pd.DataFrame, counts_name: str, coords_name: str, allow_missing: bool = False
) -> tuple[pd.DataFrame, int]:
    """Reindex ``coords`` to ``cell_ids``; raise if a cell has none (unless ``allow_missing``), count unused rows."""
    missing = ~cell_ids.isin(coords.index)
    if missing.any() and not allow_missing:
        examples = cell_ids[missing][:5].tolist()
        raise ValueError(
            f"{int(missing.sum())} cells in {counts_name} have no coordinates in {coords_name}, "
            f"for example {examples}. If the counts are oriented the other way, set genes_as_rows."
        )
    n_unmatched = int((~coords.index.isin(cell_ids)).sum())
    if n_unmatched > 0.1 * len(coords):
        logger.warning(f"Dropped {n_unmatched} of {len(coords)} coordinate rows that have no counts.")
    return coords.reindex(cell_ids), n_unmatched


_OBSM_COORDINATE_KEYS = ("spatial", "X_spatial")


def _read_h5ad(
    path: Path,
    *,
    layer: str | None,
    coordinates: Path | None,
    cell_id: str | None,
    x: str,
    y: str,
    skiprows: int,
    coordinates_columns: Sequence[str] | None = None,
    coordinates_query: Mapping[str, str] | None = None,
    barcode_rule: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> tuple[sp.spmatrix, pd.DataFrame, pd.DataFrame, int, str, str, dict[str, str]]:
    """Read counts, ``obs`` and a coordinate source from an h5ad file.

    Only ``obs`` is kept; ``obsm`` is used solely as a coordinate source (``spatial`` or ``X_spatial``)
    when ``x`` and ``y`` are not in ``obs`` and no ``coordinates`` file is given.

    Returns
    -------
    The counts, ``var`` (indexed by gene name), ``obs``, the number of unmatched coordinate rows, the ``x`` / ``y``
    column names and the labels to record in ``uns`` for columns taken from ``obsm``.
    """
    adata = ad.read_h5ad(path)
    var: pd.DataFrame
    if layer is not None and layer.startswith("layers/"):  # a layer named like a reserved value ("raw")
        layer = layer.removeprefix("layers/")
        if layer not in adata.layers:
            raise ValueError(f"Layer {layer!r} not found in {path.name}; available: {list(adata.layers.keys())}.")
        X, var = adata.layers[layer], cast("Any", adata.var)
    elif layer is None:
        X, var = adata.X, cast("Any", adata.var)
    elif layer == "raw":
        if adata.raw is None:
            raise ValueError(f"{path.name} has no .raw; set layer to None or one of {list(adata.layers.keys())}.")
        X, var = adata.raw.X, cast("Any", adata.raw.var)
    elif layer in adata.layers:
        X, var = adata.layers[layer], cast("Any", adata.var)
    else:
        raise ValueError(
            f"Layer {layer!r} not found in {path.name}; available layers: {list(adata.layers.keys())} "
            "(plus 'raw' for .raw.X, or None for X)."
        )
    if X is None:
        raise ValueError(f"{path.name} has no counts matrix for layer={layer!r}.")
    X = sp.csr_matrix(cast("Any", X))
    var = var.copy()
    var.index = pd.Index(var.index.astype(str))
    obs: pd.DataFrame = cast("Any", adata.obs).copy()
    obs.index = pd.Index(obs.index.astype(str))

    n_unmatched = 0
    labels: dict[str, str] = {}
    if coordinates is not None:
        coords = _read_coordinates(
            coordinates, cell_id=cell_id, skiprows=skiprows, columns=coordinates_columns, query=coordinates_query
        )
        if barcode_rule:
            deposited = obs.index
            obs.index = _apply_barcode_rule(deposited, barcode_rule, path.name)
            obs["barcode_deposited"] = deposited.to_numpy()
        joined, n_unmatched = _join_coordinates(obs.index, coords, path.name, coordinates.name, allow_missing)
        obs = pd.concat([obs.drop(columns=joined.columns.intersection(obs.columns)), joined], axis=1)
    elif (mx := re.fullmatch(r"obsm_(\w+)_(\d+)", x)) and (my := re.fullmatch(r"obsm_(\w+)_(\d+)", y)) and x not in obs:
        # explicit obsm columns (GSE251926 Open-ST: obsm["spatial"] holds (row, col), so x is column 1)
        for m in (mx, my):
            if m.group(1) not in adata.obsm:
                raise ValueError(f"{path.name} has no obsm[{m.group(1)!r}]; available: {list(adata.obsm.keys())}.")
        obs[x] = np.asarray(adata.obsm[mx.group(1)])[:, int(mx.group(2))]
        obs[y] = np.asarray(adata.obsm[my.group(1)])[:, int(my.group(2))]
        labels = {x: f"obsm:{mx.group(1)}[{mx.group(2)}]", y: f"obsm:{my.group(1)}[{my.group(2)}]"}
    elif (x in obs.columns) != (y in obs.columns):
        raise ValueError(
            f"Only one of the coordinate columns {x!r} / {y!r} is in obs of {path.name}; "
            f"available obs columns: {list(obs.columns)[:10]}."
        )
    elif x not in obs.columns:
        key = next((k for k in _OBSM_COORDINATE_KEYS if k in adata.obsm), None)
        if key is None:
            raise ValueError(
                f"Coordinate columns {x!r} / {y!r} not found in obs of {path.name} and obsm has none of "
                f"{_OBSM_COORDINATE_KEYS}; available obs columns: {list(obs.columns)[:10]}."
            )
        xy = np.asarray(adata.obsm[key])
        x, y = f"obsm_{key}_0", f"obsm_{key}_1"  # obs column names must be alphanumeric/underscore
        obs[x], obs[y] = xy[:, 0], xy[:, 1]
        labels = {x: f"obsm:{key}[0]", y: f"obsm:{key}[1]"}
    return X, var, obs, n_unmatched, x, y, labels


def cell_table(
    counts: str | Path,
    coordinates: str | Path | None = None,
    *,
    unit: Literal["um", "mm", "px", "unknown"],
    pixel_size: float | None = None,
    x: str = "center_x",
    y: str = "center_y",
    cell_id: str | Sequence[str] | None = None,
    genes_as_rows: bool | None = None,
    split_by: str | None = None,
    metadata_columns: Sequence[str] | None = None,
    skiprows: int = 0,
    layer: str | None = None,
    cell_radius: float | None = None,
    area_column: str | None = None,
    controls: Literal["keep", "drop"] = "keep",
    keep_noninteger: bool = False,
    feature_types: Mapping[str, str] | None = None,
    feature_units: Mapping[str, str] | None = None,
    pixel_size_source: str | None = None,
    spacing_um: tuple[float, float] | None = None,
    coordinates_columns: Sequence[str] | None = None,
    long_format: Sequence[str] | None = None,
    id_separator: str = "_",
    empty_gene_name: str | None = None,
    duplicates: Literal["raise", "sum"] = "raise",
    position_mismatch: Literal["raise", "record"] = "raise",
    long_index_labels: Sequence[str | Path] | None = None,
    index_base: int = 1,
    barcode_rule: Mapping[str, str] | None = None,
    coordinates_order: Literal["ids", "counts"] = "ids",
    coordinates_query: Mapping[str, str] | None = None,
    unpositioned: Literal["raise", "table"] = "raise",
) -> SpatialData:
    """Read a cell x gene counts table with per-cell centroids.

    Reads a single wide delimited file holding the id, the centroids, optional metadata and one column per
    gene (cells x genes); a counts file (delimited in either orientation, or ``.mtx(.gz)`` with label files
    next to it) plus a separate ``coordinates`` file; or an ``.h5ad`` file. The raw integer counts go to
    ``table.X`` (CSR) with every column, typed in ``table.var["feature_types"]`` (``Blank Codeword`` for a name
    containing ``blank``, case-insensitive, else ``Gene Expression``),
    the deposited centroids to ``table.obsm["spatial"]``, and each cell becomes a circle in the ``cells``
    shapes element.

    Parameters
    ----------
    counts
        Path to a ``.csv``, ``.tsv`` or ``.txt`` file (``.gz`` allowed), a ``.mtx(.gz)`` file (needs
        ``coordinates``) or an ``.h5ad`` file. The delimiter follows the extension; ``.txt`` means tab.
    coordinates
        Separate delimited coordinates file with one row per cell. Its ``cell_id`` column is joined to
        the counts (ids compared as strings); all other columns go to ``obs``. Counts cells without
        coordinates raise; coordinate rows without counts are dropped (a warning is logged above 10%).
    unit
        Unit of the coordinate columns: ``"um"``, ``"mm"``, ``"px"`` or ``"unknown"``. Required, never inferred.
        The values are kept as deposited; the ``global`` coordinate system is in µm via a ``Scale``
        transformation (``Identity`` for ``"um"``). ``"unknown"`` (no stated unit, no decisive scale check):
        ``global`` holds the deposit's own coordinates with no µm scale, and the circle radius (without
        `cell_radius` or `area_column`) is half the median nearest-neighbour distance in that unit.
    pixel_size
        Micrometres per pixel. Required for ``unit="px"``.
    pixel_size_source
        Where ``pixel_size`` comes from (e.g. derived, not stated by the deposit); recorded in
        ``uns["spatialdata_io"]["coordinates"]``.
    spacing_um
        ``(low, high)``: raise unless each region's median nearest-neighbour centroid distance, in µm, lies in
        this window. Checks a derived ``pixel_size`` against a known spacing (Slide-seq beads, ~10 µm). The
        measured value is recorded under ``coordinates["spacing_check"]``.
    coordinates_columns
        Column names of a ``coordinates`` file without a header row (e.g. Slide-seq ``barcode_xy``:
        ``["barcode", "x", "y"]``); its first line is then read as a cell. ``cell_id`` defaults to the first name.
    long_format
        ``(cell id, gene, count)`` columns of a long counts file, one row per cell and gene (e.g. HDST
        ``("bc", "gene", "count")``). A cell and gene listed twice raises; counts are never summed. Positions come
        from the ``x``/``y`` columns of the counts file, else from ``coordinates`` (then ``cell_id`` names its id
        column or columns). With both, the coordinates file annotates the cells it lists (its positions must agree),
        and cells it lacks are kept and counted in ``uns["spatialdata_io"]["cells_without_coordinates_row"]``.
    empty_gene_name
        With ``long_format``: the feature name for rows whose gene is empty (e.g. ``"unassigned_gene"``), recorded
        with their row and count totals in ``uns["spatialdata_io"]["empty_gene"]``. Without it such rows raise.
    duplicates
        With ``long_format``: ``"raise"`` (default) refuses a cell and gene listed twice; ``"sum"`` adds them up and
        records the rows, pairs and counts in ``uns["spatialdata_io"]["duplicates_summed"]``. Use it only when the
        deposit cannot tell the rows apart (e.g. two genes with one symbol and no gene ids); the total is kept.
    position_mismatch
        With ``long_format`` and positions in both files: ``"raise"`` (default) refuses positions that disagree;
        ``"record"`` places the cells by the counts file and records the offset (``p50``, ``max``, ``spots``, in the
        positions' unit) in ``uns["spatialdata_io"]["position_offset_px"]`` (HDST CN24: two pixel frames).
    long_index_labels
        With ``long_format``: ``(cells file, genes file)`` when the id and gene columns are indices into the first
        column of these files (a sparse triplet export, e.g. zenodo:6819663 ``matrix.csv`` with ``row`` = gene,
        ``col`` = cell). Relative paths resolve next to the counts file. Every listed cell is kept, also one without
        counts. An index outside the labels raises.
    barcode_rule
        How the counts barcodes map to a separate ``coordinates`` file's ids when they are spelled differently
        (e.g. GSE183279's ``AAAC-1`` for ``AAAC``), as in :func:`spatialdata_io.visium`: ``"strip_prefix"`` (a regular
        expression) and/or ``"suffix_from"``/``"suffix_to"``. Never guessed. The deposited barcodes stay in
        ``obs["barcode_deposited"]`` and the rule in ``uns["spatialdata_io"]["barcode_rule"]``.
    coordinates_order
        ``"counts"`` joins the coordinates file's rows to the counts' cells by order, for deposits that state it and
        give no ids (GSE197353: "rows are in the order as XXX.digital_expression.txt.gz"). Raises unless the row and
        cell numbers are equal; needs ``genes_as_rows``.
    coordinates_query
        For an ``.h5ad`` coordinates file (``obs`` plus ``obsm`` positions as ``obsm_<key>_0``/``_1``): keep the rows
        with ``obs[col] == value``, e.g. one puck of a series file.
    unpositioned
        ``"table"`` keeps the cells the coordinates file has no position for in an unannotated
        ``"table_without_position"`` instead of raising; ``uns["spatialdata_io"]["without_position"]`` counts them.
    index_base
        First index of ``long_index_labels`` (1 for R and MatrixMarket exports, 0 for Python).
    id_separator
        Joins the values of a list of ``cell_id`` columns into one id (default ``"_"``; HDST array ids are
        ``"<x>x<y>"``).
    x, y
        Names of the centroid columns.
    cell_id
        Name of the id column (of the wide file, or of the coordinates file). Defaults to the first column.
        For the wide file the first column is used even if unnamed (Vizgen exports keep the EntityID there);
        for a coordinates file unnamed index columns are skipped. With a ``coordinates`` file it can also be a
        list of columns present in both files, whose values joined with ``_`` are the cell id: CosMx flat files key
        ``exprMat_file`` and ``metadata_file`` by ``["fov", "cell_ID"]``.
    genes_as_rows
        Orientation of a separate counts file (``True``: genes in rows). ``None`` infers it from which axis
        matches the coordinate cell ids. Not used by the wide layout.
    split_by
        Column splitting the cells into several shapes elements ``cells_<value>`` (characters other than
        letters, digits and ``_`` in the value become ``_``), all annotated by the single ``table``
        (``region`` lists them). For a wide CSV or an h5ad file, cell ids need only be unique within a split;
        when an id repeats across splits the ``table.obs`` index is prefixed with the split value. With a
        ``coordinates`` file the ids must be globally unique.
    metadata_columns
        Non-gene columns, copied to ``obs``. Defaults to the Vizgen ``cell_metadata`` columns that are
        present; ``x``, ``y`` and ``split_by`` are always included. All other columns are genes and must be
        numeric. Not allowed together with ``coordinates``.
    skiprows
        Number of leading lines to skip before the header (of each delimited file; only of the counts file when
        ``coordinates_columns`` is given).
    layer
        Counts source of an h5ad file: ``None`` reads ``X``, ``"raw"`` reads ``.raw.X`` (with ``.raw.var``),
        ``"layers/<name>"`` reads ``layers[<name>]`` (also a layer named ``raw``) and any other value reads
        ``layers[layer]``. There is no automatic fallback. Only ``obs`` and ``var`` are
        kept; ``obsm`` is used only as a coordinate source (``spatial`` or ``X_spatial``) when ``x`` / ``y`` are
        not in ``obs`` and no ``coordinates`` file is given (``x="obsm_spatial_1", y="obsm_spatial_0"`` names the columns;
        otherwise column 0 is x). The values are then added to ``obs`` as
        ``obsm_<key>_0`` and ``obsm_<key>_1``, and recorded in ``uns`` as ``obsm:<key>[0]`` and ``obsm:<key>[1]``.
        Only valid for ``.h5ad`` input.
    cell_radius
        Circle radius in µm. If ``None`` and ``unit="um"``, it is derived per cell from ``obs["volume"]``
        as the radius of the sphere of equal volume, ``(3V / 4π)^(1/3)``, or else from ``obs["area"]``
        as the radius of the disc of equal area, ``sqrt(A / π)``. Otherwise 5 µm is used. The source
        (``stated``, ``derived:<column>`` or ``default``) is recorded in
        ``table.uns["spatialdata_io"]["radius"]`` together with the median, minimum and maximum radius
        over all cells in µm (``median``, ``min``, ``max``). The per-cell radius is the ``radius`` column
        of the shapes.
    area_column
        Metadata column holding each cell's area in the coordinate unit squared (e.g. px² for ``unit="px"``).
        The radius is derived per cell as ``sqrt(A / π)``, converted to µm, and recorded as
        ``derived:<area_column>``. Cannot be combined with `cell_radius`.
    controls
        ``"keep"`` keeps the blank codewords (and any other control type an h5ad ``var["feature_types"]`` names)
        in ``table``, ``"drop"`` removes them. Protein and other types of such a column go to ``table_protein`` and
        ``table_<type>``.
    keep_noninteger
        Keep a matrix with non-integer values (e.g. counts the depositor divided by cell volume) as deposited,
        stored as ``float32``, instead of raising. Negative, NaN and infinite values still raise. An integer
        matrix keeps the integer dtype either way. ``table.uns["spatialdata_io"]["integer_counts"]`` records
        whether the values are integer counts.
    feature_types
        Feature type by column name, for columns the deposit stores in the same matrix in another unit (e.g.
        ``{"Fos": "Fluorescence"}`` for sequential-FISH intensities next to MERFISH counts); a type other than gene
        or control goes to its own ``table_<type>``. Unnamed columns keep their type by name. A missing value in a
        typed column is kept as NaN (not measured, e.g. no Fos for the naive animals); counts stay NaN-free.
    feature_units
        Unit by feature type, written to ``var["unit"]``; every type in the table needs one.

    Returns
    -------
    A :class:`spatialdata.SpatialData` with the table ``table`` (annotating the shapes ``cells``, or
    ``cells_<value>`` with ``split_by``; ``region_key="region"``,
    ``instance_key="cell_id"``, an integer range equal to the shapes index; the string cell id is
    ``table.obs.index``).

    Raises
    ------
    ValueError
        If ``unit`` is invalid, ``unit="px"`` has no ``pixel_size``, the counts are not integral (unless
        ``keep_noninteger``) or, with ``keep_noninteger``, negative, NaN or infinite, cell ids
        are duplicated, the id, ``x``, ``y`` or ``split_by`` columns are missing, ``split_by`` has missing values,
        two values map to the same element name, coordinates are NaN, a gene column is non-numeric or has missing
        values, a derived radius is missing or non-positive, or ``layer`` / ``metadata_columns`` would be ignored.
        Input columns named ``cell_id`` or ``region`` are renamed to ``cell_id_original`` / ``region_original``
        with a warning.
    """
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {_UNITS}, got {unit!r}.")
    if unit == "px" and pixel_size is None:
        raise ValueError("unit='px' requires pixel_size (micrometres per pixel).")
    if unit == "unknown" and (pixel_size is not None or spacing_um is not None):
        raise ValueError("unit='unknown' takes no pixel_size or spacing_um: the coordinates have no µm scale.")
    counts = Path(counts)
    name = counts.name.lower()
    n_unmatched = 0
    labels: dict[str, str] = {}
    genes: pd.DataFrame | sp.spmatrix
    var: pd.DataFrame | None = None
    extra: dict[str, Any] = {}
    if (empty_gene_name is not None or duplicates != "raise" or position_mismatch != "raise") and long_format is None:
        raise ValueError("empty_gene_name, duplicates and position_mismatch only apply with long_format.")
    if layer is not None and not name.endswith(".h5ad"):
        raise ValueError(f"layer={layer!r} only applies to .h5ad input, not {counts.name}.")
    if cell_id is not None and not isinstance(cell_id, str) and (coordinates is None or name.endswith(".h5ad")):
        raise ValueError("A list of cell_id columns needs a delimited counts file and a separate coordinates file.")
    if coordinates_columns is not None and coordinates is None:
        raise ValueError("coordinates_columns names the columns of a coordinates file; pass coordinates too.")
    if metadata_columns is not None and coordinates is not None:
        raise ValueError(
            "metadata_columns only applies to a wide counts file; with coordinates, all its columns go to obs."
        )
    if barcode_rule and (coordinates is None or long_format is not None):
        raise ValueError("barcode_rule needs a separate coordinates file and a wide, mtx or h5ad counts file.")
    if (coordinates_order != "ids" or unpositioned != "raise") and (coordinates is None or long_format is not None):
        raise ValueError("coordinates_order and unpositioned need a separate coordinates file (not long_format).")
    if coordinates_order == "counts" and (genes_as_rows is None or barcode_rule or name.endswith(".h5ad")):
        raise ValueError(
            "coordinates_order='counts' needs a delimited or mtx counts file, genes_as_rows stated, no barcode_rule."
        )
    if coordinates_query and not str(coordinates).lower().endswith(".h5ad"):
        raise ValueError("coordinates_query selects rows of an .h5ad coordinates file.")
    if long_format is not None:
        if name.endswith((".h5ad", ".mtx", ".mtx.gz")):
            raise ValueError(f"long_format needs a delimited counts file, not {counts.name}.")
        genes, var_names, obs, n_unmatched, extra = _read_long(
            counts,
            Path(coordinates) if coordinates is not None else None,
            columns=long_format,
            x=x,
            y=y,
            cell_id=cell_id,
            skiprows=skiprows,
            coordinates_columns=coordinates_columns,
            sep=id_separator,
            empty_gene_name=empty_gene_name,
            duplicates=duplicates,
            position_mismatch=position_mismatch,
            index_labels=long_index_labels,
            index_base=index_base,
        )
    elif name.endswith(".h5ad"):
        genes, var, obs, n_unmatched, x, y, labels = _read_h5ad(
            counts,
            layer=layer,
            coordinates=Path(coordinates) if coordinates is not None else None,
            cell_id=cell_id,
            x=x,
            y=y,
            skiprows=skiprows,
            coordinates_columns=coordinates_columns,
            coordinates_query=coordinates_query,
            barcode_rule=barcode_rule,
            allow_missing=unpositioned == "table",
        )
        if barcode_rule:
            extra = {**extra, "barcode_rule": dict(barcode_rule)}
    elif coordinates is not None:
        genes, var_names, obs, n_unmatched = _read_split(
            counts,
            Path(coordinates),
            cell_id=cell_id,
            genes_as_rows=genes_as_rows,
            skiprows=skiprows,
            coordinates_columns=coordinates_columns,
            sep=id_separator,
            barcode_rule=barcode_rule,
            coordinates_order=coordinates_order,
            allow_missing=unpositioned == "table",
        )
        if coordinates_order != "ids":
            extra = {**extra, "coordinates_order": coordinates_order}
        if barcode_rule:
            extra = {**extra, "barcode_rule": dict(barcode_rule)}
    elif name.endswith((".mtx", ".mtx.gz")):
        raise ValueError("A .mtx counts file needs a separate coordinates file.")
    else:
        genes, var_names, obs = _read_wide(
            counts,
            x=x,
            y=y,
            cell_id=cell_id,
            split_by=split_by,
            metadata_columns=metadata_columns,
            skiprows=skiprows,
            nan_ok=feature_types or (),
        )
    if var is not None:
        var_names = var.index
    held = None
    if unpositioned == "table":  # GSE329112: beads the deposit gives no position, kept apart (never-drop)
        miss = (obs[x].isna() | obs[y].isna()).to_numpy()
        held = _cells_without_position(genes, var if var is not None else pd.DataFrame(index=var_names), obs, miss)
        keep = np.flatnonzero(~miss)
        genes = genes.iloc[keep] if isinstance(genes, pd.DataFrame) else sp.csr_matrix(genes)[keep]
        obs = obs.iloc[keep]
        name_held = "table_without_position" if held is not None else None
        extra = {**extra, "without_position": {"table": name_held, "n_cells": int(miss.sum())}}
    logger.info(f"Read {len(obs)} cells x {len(var_names)} columns from {counts.name}.")
    sdata = _build(
        genes,
        var_names,
        obs,
        unit=unit,
        pixel_size=pixel_size,
        x=x,
        y=y,
        split_by=split_by,
        cell_radius=cell_radius,
        area_column=area_column,
        n_coordinates_unmatched=n_unmatched,
        coordinate_labels=(labels[x], labels[y]) if labels else None,
        var=var,
        controls=controls,
        keep_noninteger=keep_noninteger,
        feature_types=feature_types,
        feature_units=feature_units,
    )
    sdata.tables["table"].uns["spatialdata_io"].update(extra)
    if held is not None:
        sdata.tables["table_without_position"] = TableModel.parse(held)
    meta = sdata.tables["table"].uns["spatialdata_io"]["coordinates"]
    if pixel_size_source is not None:
        meta["pixel_size_source"] = pixel_size_source
    if spacing_um is not None:
        meta["spacing_check"] = _spacing_check(sdata, _transformation(unit, pixel_size)[1], spacing_um)
    return sdata


def _cells_without_position(
    genes: pd.DataFrame | sp.spmatrix, var: pd.DataFrame, obs: pd.DataFrame, miss: np.ndarray
) -> ad.AnnData | None:
    """The rows of ``genes`` / ``obs`` flagged in ``miss`` as an unannotated table, or None when there are none."""
    if not miss.any():
        return None
    rows = np.flatnonzero(miss)
    X = sp.csr_matrix(genes.to_numpy()[rows] if isinstance(genes, pd.DataFrame) else sp.csr_matrix(genes)[rows])
    return ad.AnnData(X, obs=obs.iloc[rows].copy(), var=var.copy())


def _spacing_check(sdata: SpatialData, um_per_unit: float, window: tuple[float, float]) -> dict[str, Any]:
    """Each region's median nearest-neighbour centroid distance in µm; raises if one is outside ``window``."""
    from scipy.spatial import cKDTree

    lo, hi = window
    out = {}
    for name, shapes in sdata.shapes.items():
        xy = np.c_[shapes.geometry.x, shapes.geometry.y]
        median = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]) * um_per_unit)
        if not lo <= median <= hi:
            raise ValueError(f"{name}: median nearest-neighbour distance {median:.2f} µm is outside {lo} to {hi} µm.")
        out[name] = {"median_nn_um": median, "window_um": [lo, hi]}
    return out


def _drop_unnamed(df: pd.DataFrame, id_col: str, name: str) -> pd.DataFrame:
    """Drop header-less columns that hold no data: a leading ``to_csv`` row index or an all-empty column.

    Any other header-less column holds data that has no name, so it raises instead of becoming a gene or vanishing.
    """
    drop = []
    for i, c in enumerate(df.columns):
        if c == id_col or not str(c).startswith("Unnamed:"):
            continue
        v = df[c]
        n = len(v)
        row_index = i == 0 and pd.api.types.is_integer_dtype(v) and (v.to_numpy() == np.arange(n)).all()
        if row_index or v.isna().all():
            drop.append(c)
        else:
            raise ValueError(f"Column {i} of {name} has no header but holds data; name it or pass it as cell_id.")
    return df.drop(columns=drop)
