"""CSV / TIFF / Parquet I/O helpers for the CosMx reader."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import math
import re
import shutil
import subprocess
from io import BytesIO, StringIO
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import scipy.sparse
import shapely.geometry as sgeom
import tifffile
from anndata import AnnData
from anndata.utils import make_index_unique
from dask_image.imread import imread
from spatialdata._logging import logger
from tqdm import tqdm

from ._utils import (
    _match_header,
    _pandas_categoricals_to_string,
    _to_float01_dtype_max,
)

if TYPE_CHECKING:
    import io
    from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COSMX_PIXEL_SIZE = 0.120280945
MM_TO_PX = 1000.0 / COSMX_PIXEL_SIZE
# The current-camera FOV (spatialdata-db-schemas 9a37d86 specs/nanostring_cosmx.yaml:12-15, fov_px_current:
# "All FOVs are the same dimension, 4256 x 4256 pixels."). Only the spec pixel size check compares against it; the
# reader places every FOV with the run's own size (``_fov_size_px``).
COSMX_FOV_SIZE_PX = 4256.0


# ---------------------------------------------------------------------------
# default image kwargs
# ---------------------------------------------------------------------------


def _default_image_kwargs(
    image_models_kwargs: dict[str, Any] | None = None,
    imread_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    image_models_kwargs = {} if image_models_kwargs is None else image_models_kwargs
    imread_kwargs = {} if imread_kwargs is None else imread_kwargs

    if "chunks" not in image_models_kwargs:
        image_models_kwargs["chunks"] = (1, 1024, 1024)
    if "scale_factors" not in image_models_kwargs:
        image_models_kwargs["scale_factors"] = [2, 2, 2, 2]

    return image_models_kwargs, imread_kwargs


# ---------------------------------------------------------------------------
# FOV positions
# ---------------------------------------------------------------------------


class NoFovCoordinatesError(ValueError):
    """The FOV positions file lists FOVs but no pixel or mm coordinates (some GEO re-exports)."""


def _set_fov_extent(fov_locs: pd.DataFrame, fov_size: tuple[float, float] | None) -> pd.DataFrame:
    """Set ``xmax`` / ``ymax`` from the run's FOV size ``(width, height)`` in px; NaN when it is not known."""
    w, h = fov_size if fov_size is not None else (math.nan, math.nan)
    fov_locs["xmax"] = fov_locs["xmin"].astype(float) + float(w)
    fov_locs["ymax"] = fov_locs["ymin"].astype(float) + float(h)
    return fov_locs


def _read_fov_locs(
    csv_path: Path,
    *,
    fovs: list[int] | None = None,
    fov_size: tuple[float, float] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # 1) find FOV column
    cols_lower = {c.lower(): c for c in df.columns}
    fov_col: str | None = None
    for cand in ("fov", "fov_id", "fov_idx", "field_of_view", "roi", "order"):
        if cand in cols_lower:
            fov_col = cols_lower[cand]
            break
    if fov_col is None:
        raise ValueError(f"{csv_path.name}: cannot identify FOV column in {list(df.columns)!r}")

    # 2) detect orientation source BEFORE we synthesize px from mm
    raw_cols = [c.lower() for c in df.columns]
    file_has_px = any("px" in c for c in raw_cols)
    file_has_mm = any("mm" in c for c in raw_cols)
    needs_extra_flip = not (file_has_px and file_has_mm)

    # 3) try pixel columns first
    def _find_px(colnames: list[str]) -> tuple[str | None, str | None]:
        x_px_col = None
        y_px_col = None
        for c in colnames:
            lc = c.lower()
            if "px" in lc:
                if lc.startswith("x") or "x_" in lc:
                    x_px_col = c
                elif lc.startswith("y") or "y_" in lc:
                    y_px_col = c
        return x_px_col, y_px_col

    x_px_col, y_px_col = _find_px(list(df.columns))

    # 4) if no px -> look for mm and convert
    if x_px_col is None or y_px_col is None:
        x_mm_col = None
        y_mm_col = None
        for c in df.columns:
            lc = c.lower()
            if lc in {"x_mm", "x_global_mm"} or lc.endswith("_x_mm"):
                x_mm_col = c
            elif lc in {"y_mm", "y_global_mm"} or lc.endswith("_y_mm"):
                y_mm_col = c
        if x_mm_col is None and "X_mm" in df.columns:
            x_mm_col = "X_mm"
        if y_mm_col is None and "Y_mm" in df.columns:
            y_mm_col = "Y_mm"

        if x_mm_col is None or y_mm_col is None:
            raise NoFovCoordinatesError(
                f"{csv_path.name}: neither pixel nor mm coordinate columns found; got columns {list(df.columns)!r}"
            )

        df["x_global_px"] = df[x_mm_col].astype(float) * MM_TO_PX
        df["y_global_px"] = df[y_mm_col].astype(float) * MM_TO_PX
        x_px_col = "x_global_px"
        y_px_col = "y_global_px"

    # 5) normalize names
    fov_ser = pd.to_numeric(df[fov_col], errors="coerce").astype("Int64")
    if fov_ser.isna().any():
        raise ValueError(f"{csv_path.name}: FOV column {fov_col!r} contains NaNs / non-numeric values.")
    df["fov"] = fov_ser.astype(int)

    df = df.rename(
        columns={
            x_px_col: "xmin",
            y_px_col: "ymin",
        }
    )

    # 6) add width/height (the run's FOV size, see ``_fov_size_px``) and the per-FOV flip flag
    _set_fov_extent(df, fov_size)
    df["flip_y"] = bool(needs_extra_flip)

    # 7) index + optional subset
    df = df.set_index("fov", verify_integrity=True).sort_index()  # type: ignore[call-overload]  # verify_integrity is deprecated in pandas 3, dropped from the stubs

    if fovs is not None:
        fovs_sorted = sorted(int(f) for f in fovs)
        missing = set(fovs_sorted) - set(df.index)
        if missing:
            raise KeyError(f"Requested FOVs not found in positions file {csv_path.name}: {sorted(missing)}")
        df = df.loc[fovs_sorted]

    return df


def _pixel_size_from_fov_positions(csv_path: Path) -> float | None:
    """µm per pixel from a positions file that lists each FOV in both pixels and mm, else ``None``."""
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    if "x_global_px" not in cols or "x_global_mm" not in cols:
        return None
    px = df[cols["x_global_px"]].astype(float)
    mm = df[cols["x_global_mm"]].astype(float)
    if px.nunique() < 2:
        return None
    # slope of mm over px, so a shared origin offset between the two columns does not matter
    return abs(float(np.polyfit(px, mm, 1)[0])) * 1000.0


# ---------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------


def _get_cosmx_morphology_coords(images_dir: Path) -> list[str]:
    images_paths = sorted(images_dir.glob("*.TIF"))
    if len(images_paths) == 0:
        raise FileNotFoundError(f"Expected to find images inside {images_dir}")

    with tifffile.TiffFile(images_paths[0]) as tif:
        page = cast("tifffile.TiffPage", tif.pages[0])
        description = page.description
        substrings = re.findall(r'"BiologicalTarget": "(.*?)",', description)
        channels = re.findall(r'"ChannelId": "(.*?)",', description)
        order = re.findall(r'"ChannelOrder": "(.*?)",', description)
        channel_order = list(order[0]) if order else []
        if not channel_order or not set(channel_order) <= set(channels):
            # RawMorphologyImages state "ChannelOrder": "Unknown" (Run5469_S2): the planes have no names
            return []
        return [substrings[channels.index(x)] for x in channel_order]


def _get_cosmx_protein_name(image_path: Path) -> str:
    with tifffile.TiffFile(image_path) as tif:
        page = cast("tifffile.TiffPage", tif.pages[0])
        description = page.description
        substrings = re.findall(r'"DisplayName": "(.*?)",', description)
        return substrings[0].replace("/", ".")


def _read_protein_fov(protein_dir: Path) -> tuple[da.Array, list[str]]:
    images_paths = sorted(protein_dir.rglob("*.TIF"))
    protein_imgs = [imread(image_path) for image_path in images_paths]
    protein_imgs = [_to_float01_dtype_max(img) for img in protein_imgs]
    protein_image = da.concatenate(protein_imgs, axis=0)
    channel_names = [_get_cosmx_protein_name(image_path) for image_path in images_paths]
    return protein_image, channel_names


def _find_matching_fov_file(images_dir: Path, fov: int) -> Path:
    pattern = re.compile(rf".*_F0*{fov}\.TIF")
    fov_files = sorted(file for file in images_dir.rglob("*") if pattern.match(file.name))
    if len(fov_files) == 0:
        raise FileNotFoundError(f"No file matches the pattern {pattern} inside {images_dir}")
    if len(fov_files) != 1:
        raise ValueError(f"Multiple files match the pattern {pattern}: {', '.join(map(str, fov_files))}")
    return fov_files[0]


def _read_fov_image(
    morphology_path: Path,
    protein_path: Path | None,
    morphology_coords: list[str],
    *,
    selected_channels: list[str] | None = None,
    **imread_kwargs: Any,
) -> tuple[da.Array, list[str]]:
    image = imread(morphology_path, **imread_kwargs)
    image = _to_float01_dtype_max(image)
    if not morphology_coords:  # the file names no channel order: number the planes
        morphology_coords = [f"channel_{i}" for i in range(image.shape[0])]
    elif len(morphology_coords) != image.shape[0]:
        raise ValueError(
            f"{morphology_path.name} has {image.shape[0]} planes but its header names {len(morphology_coords)} "
            f"channels ({morphology_coords})."
        )

    protein_names: list[str] = []
    if protein_path is not None:
        protein_image, protein_names = _read_protein_fov(protein_path)
        image = da.concatenate([image, protein_image], axis=0)

    all_names = make_index_unique(pd.Index(morphology_coords + protein_names)).tolist()

    if selected_channels is not None:
        name_to_idx = {n: i for i, n in enumerate(all_names)}
        present = [c for c in selected_channels if c in name_to_idx]
        missing_here = [c for c in selected_channels if c not in name_to_idx]
        if missing_here:
            logger.warning(
                "FOV %s: skipping %d missing requested channel(s): %s. Present: %s",
                morphology_path.name,
                len(missing_here),
                missing_here,
                all_names,
            )
        if not present:
            raise ValueError(
                f"No requested channels present in file {morphology_path.name}. "
                f"Requested {selected_channels}, available {all_names}."
            )
        idx = [name_to_idx[c] for c in present]
        image = image[idx, :, :]
        all_names = present

    return image, all_names


# ---------------------------------------------------------------------------
# expr / metadata readers (polars)
# ---------------------------------------------------------------------------


def _read_expr_mat_polars(
    expr_path: Path,
    n_rows: int | None = None,
    fovs: set[int] | None = None,
) -> tuple[AnnData, pd.DataFrame | None]:
    """Read the expression matrix; its ``cell_ID == 0`` rows are returned apart, not as cells.

    Returns
    -------
    tuple of (AnnData, bg_df or None)
        The cell expression table and, if any ``cell_ID == 0`` rows were present, those rows as read: ``fov``, the
        slide column when there is one, and every feature column, one row per exprMat row.
    """
    schema = pl.read_csv(expr_path, n_rows=100, null_values=["NA"]).schema  # as pyarrow reads it below
    # Some GEO exports key cells only by the AtoMx string id (`cell_id` = c_<slide>_<fov>_<cell>, no fov column).
    id_col = next((c for c in ("cell_ID", "cell_id", "cell") if c in schema), None)
    if id_col is None:
        raise ValueError(f"{expr_path.name}: no cell_ID / cell_id column in {list(schema)[:10]!r}")
    parse_ids = "fov" not in schema or not schema[id_col].is_integer()
    # Genes are the numeric columns after the cell id. Other columns are cell metadata: AtoMx's string `cell` id, or
    # the sampleID/slide/case columns R-exported GEO files put before fov (where quoted numbers like case "8" still
    # parse as ints). The R rowname column (empty header) is dropped.
    after = list(schema)[list(schema).index(id_col) + 1 :]
    expr_cols = [c for c in after if schema[c].is_numeric()]
    meta_cols = [c for c in schema if c not in ("fov", "cell_ID", id_col, "", *expr_cols)]

    # Stream the file in blocks with pyarrow and keep only the sparse X: a dense whole-transcriptome exprMat (~19k
    # genes) is tens of GB per copy, and polars' streaming engine is ~2x slower than one read. Column types are pinned
    # from the first rows, as polars infers them; background rows (cell_ID=0) are split off per block.
    types = pl.DataFrame(schema={**schema, **dict.fromkeys(meta_cols, pl.Utf8)}).to_arrow().schema
    if parse_ids:
        meta_cols = ["cell", *meta_cols, *(["slide"] if "slide" not in schema else [])]
    obs_cols = ["fov", "cell_ID", "fov_cellID", *meta_cols]
    bg_cols = ["fov", *[c for c in _SLIDE_COLS if c in meta_cols][:1], *expr_cols]

    def prep(df: pl.DataFrame) -> pl.DataFrame:
        lf = _parse_atomx_cell_ids(df.lazy(), id_col, expr_path.name) if parse_ids else df.lazy()
        if fovs is not None:
            lf = lf.filter(pl.col("fov").is_in(fovs))
        return (
            lf.with_columns((pl.col("fov").cast(pl.Utf8) + "_" + pl.col("cell_ID").cast(pl.Utf8)).alias("fov_cellID"))
            .select([*obs_cols, *expr_cols])
            .collect()
        )

    obs_parts, bg_parts, x_parts = [prep(pl.DataFrame(types.empty_table())).select(obs_cols)], [], []
    split_parts: list[pl.DataFrame] = []
    short_rows: list[str] = []  # lines with fewer fields than the header (a split cell, sddb_kdbxjw425i)

    def keep_short(row: Any) -> str:
        short_rows.append(row.text)
        return "skip"

    def add(batch: pl.DataFrame) -> None:
        is_bg = batch["cell_ID"] == 0
        if is_bg.any():
            bg_parts.append(batch.filter(is_bg).select(bg_cols))
            batch = batch.filter(~is_bg)
        if sum(batch.select(expr_cols).null_count().row(0)):  # a cell written one value per row (sddb_njfiyowyqo)
            is_split = batch.select(pl.any_horizontal(pl.col(expr_cols).is_null())).to_series()
            split_parts.append(batch.filter(is_split))
            batch = batch.filter(~is_split)
        obs_parts.append(batch.select(obs_cols))
        x_parts.append(scipy.sparse.csr_matrix(batch.select(expr_cols).to_numpy()))

    with gzip.open(expr_path, "rb") if expr_path.suffix == ".gz" else open(expr_path, "rb") as fin:
        reader = pacsv.open_csv(
            fin,
            read_options=pacsv.ReadOptions(block_size=_EXPR_BLOCK_BYTES),
            parse_options=pacsv.ParseOptions(invalid_row_handler=keep_short),
            convert_options=pacsv.ConvertOptions(column_types=types),
        )
        seen = 0
        for block in reader:
            if n_rows is not None:
                block, seen = block.slice(0, n_rows - seen), seen + block.num_rows
            add(prep(pl.DataFrame(pa.Table.from_batches([block]))))
            if n_rows is not None and seen >= n_rows:
                break
    # a cell's rows can straddle read blocks; short and NA-padded rows are rebuilt apart (a cell never mixes them)
    split_parts = [pl.concat(split_parts)] if split_parts else []
    if short_rows:
        rows = list(csv.reader(short_rows))
        if any(len(r) > len(schema) for r in rows):
            raise ValueError(f"{expr_path.name}: rows with more fields than the header")
        buf = StringIO()
        csv.writer(buf).writerows(r + [""] * (len(schema) - len(r)) for r in rows)
        padded = pacsv.read_csv(
            BytesIO(buf.getvalue().encode()),
            read_options=pacsv.ReadOptions(column_names=list(schema)),
            convert_options=pacsv.ConvertOptions(column_types=types),
        )
        n_before = len(split_parts)
        add(prep(pl.DataFrame(padded)))
        if len(split_parts) == n_before:  # short rows are all null after the first gene, so they must be split
            raise ValueError(f"{expr_path.name}: short rows that are not a split cell")
    rebuilt: list[str] = []
    for part in split_parts:
        obs, x = _rebuild_split_cells(part, obs_cols, expr_cols, expr_path.name)
        obs_parts.append(obs)
        x_parts.append(x)
        rebuilt += obs["fov_cellID"].to_list()

    bg_df: pd.DataFrame | None = None
    if bg_parts:
        bg_df = pl.concat(bg_parts).to_pandas()
        bg_df["fov"] = bg_df["fov"].astype(int)
        logger.info(
            "Kept %d cell_ID == 0 row(s) of the expression matrix (%d FOV(s)) apart from the cells.",
            len(bg_df),
            bg_df["fov"].nunique(),
        )

    obs = _index_by_cell(pl.concat(obs_parts).to_pandas(), expr_path.name)
    X = scipy.sparse.vstack(x_parts, format="csr") if x_parts else scipy.sparse.csr_matrix((0, len(expr_cols)))
    var = pd.DataFrame({"gene": expr_cols}).set_index("gene")
    adata = AnnData(X=X, obs=obs, var=var)
    if rebuilt:
        logger.warning(
            "%s: %d cell(s) were written one value per row; rebuilt in gene-column order: %s",
            expr_path.name,
            len(rebuilt),
            rebuilt,
        )
        adata.uns["spatialdata_io"] = {
            "split_cells_rebuilt": rebuilt,
            "split_cells_rule": "the cell's rows number the gene columns, each holds one value in the first gene "
            "column, and row k is gene column k",
        }
    return adata, bg_df


def _rebuild_split_cells(
    rows: pl.DataFrame, obs_cols: list[str], expr_cols: list[str], name: str
) -> tuple[pl.DataFrame, scipy.sparse.csr_matrix]:
    """One row per cell from cells written as one value per row, the k-th row being gene column k; else raise."""
    rest = expr_cols[1:]
    if (
        rows.select(pl.any_horizontal(pl.col(expr_cols[0]).is_null(), *[pl.col(c).is_not_null() for c in rest]))
        .to_series()
        .any()
    ):
        raise ValueError(f"{name}: rows with missing values that are not one value in the first gene column")
    cells = rows.group_by("fov_cellID", maintain_order=True).agg(
        *[pl.col(c).first() for c in obs_cols if c != "fov_cellID"], pl.col(expr_cols[0]).alias("_v")
    )
    bad = cells.filter(pl.col("_v").list.len() != len(expr_cols))["fov_cellID"].to_list()
    if bad:
        raise ValueError(f"{name}: split cell(s) {bad[:5]} do not have one row per gene column ({len(expr_cols)})")
    x = scipy.sparse.csr_matrix(np.vstack(cells["_v"].to_list()))
    return cells.select(obs_cols), x


_EXPR_BLOCK_BYTES = 16 << 20  # CSV text per block: ~0.5 GB dense for 19k int64 genes
_ATOMX_CELL_ID = r"^c_(\d+)_(\d+)_(\d+)$"  # c_<slide>_<fov>_<cell>
_SLIDE_COLS = ("slide", "slide_ID_numeric", "slide_ID", "Slide")


def _index_by_cell(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Index cells by ``fov_cellID``; where those repeat (one export of several slides), by ``<slide>_<fov>_<cell>``.

    The slide-prefixed index is flagged in ``attrs["instance_id_includes_slide"]`` with the slide column used.
    """
    if not df["fov_cellID"].duplicated().any():
        return df.set_index("fov_cellID")
    dups = df.loc[df["fov_cellID"].duplicated(), "fov_cellID"].head(3).tolist()
    slide = next((c for c in _SLIDE_COLS if c in df.columns), None)
    if slide is None:
        raise ValueError(f"{name}: fov_cell ids repeat (e.g. {dups}) and no slide column tells the cells apart.")
    df["fov_cellID"] = df[slide].astype(str) + "_" + df["fov_cellID"]
    if df["fov_cellID"].duplicated().any():
        raise ValueError(f"{name}: cell ids repeat even with the slide column {slide!r}, e.g. {dups}.")
    out = df.set_index("fov_cellID")
    out.attrs["instance_id_includes_slide"] = slide
    return out


def _parse_atomx_cell_ids(lf: pl.LazyFrame, id_col: str, name: str) -> pl.LazyFrame:
    """Derive integer ``cell_ID`` (and ``fov``, when absent) from AtoMx string ids, kept as ``cell``."""
    ids = pl.col(id_col).cast(pl.Utf8)
    cols = [ids.alias("cell"), ids.str.extract(_ATOMX_CELL_ID, 3).cast(pl.Int64).alias("cell_ID")]
    schema = lf.collect_schema()
    if "fov" not in schema:
        cols.append(ids.str.extract(_ATOMX_CELL_ID, 2).cast(pl.Int64).alias("fov"))
    if "slide" not in schema:  # tells apart cells of an export that holds several slides
        cols.append(ids.str.extract(_ATOMX_CELL_ID, 1).cast(pl.Int64).alias("slide"))
    out = lf.with_columns(cols)
    if id_col not in ("cell", "cell_ID"):
        out = out.drop(id_col)
    bad = out.filter(pl.col("cell_ID").is_null()).select("cell").head(3).collect()["cell"].to_list()
    if bad:
        raise ValueError(f"{name}: cell ids are neither integers nor AtoMx c_<slide>_<fov>_<cell> ids, e.g. {bad}")
    return out


def _read_metadata_polars(
    meta_path: Path,
    n_rows: int | None = None,
) -> pd.DataFrame:
    lf = pl.read_csv(meta_path, n_rows=n_rows, infer_schema_length=n_rows).lazy()
    schema = lf.collect_schema()
    if "" in schema:  # an R write.csv row-name column (GSM8021353: "TMA_B_9_26_1"), kept, never dropped
        if "row_name" in schema:
            raise ValueError(f"{meta_path.name}: an unnamed column beside a row_name column")
        lf = lf.rename({"": "row_name"})
        schema = lf.collect_schema()
    # Some exports carry only the AtoMx string id (as `cell_ID`, or as `cell` with no cell_ID at all).
    id_col = next((c for c in ("cell_ID", "cell_id", "cell") if c in schema), None)
    if id_col is None:
        raise ValueError(f"{meta_path.name}: no cell_ID / cell_id / cell column")
    if "fov" not in schema or id_col != "cell_ID" or not schema[id_col].is_integer():
        lf = _parse_atomx_cell_ids(lf, id_col, meta_path.name)
    df = (
        lf.with_columns((pl.col("fov").cast(pl.Utf8) + "_" + pl.col("cell_ID").cast(pl.Utf8)).alias("fov_cellID"))
        .filter(pl.col("cell_ID") != 0)
        .collect()
    )

    return _index_by_cell(df.to_pandas(), meta_path.name)


# ---------------------------------------------------------------------------
# per-FOV local -> stitched-grid placement (shared by polygons & transcripts)
# ---------------------------------------------------------------------------


def place_local_in_fov_grid(
    df: Any,
    fov_locs: pd.DataFrame,
    *,
    fov_col: str = "fov",
    x_local_col: str = "x_local_px",
    y_local_col: str = "y_local_px",
    out_x: str = "x_global_px",
    out_y: str = "y_global_px",
    fov_height: float | None = None,
) -> Any:
    """Overwrite *out_x* / *out_y* with stitched-grid coordinates.

    Derived from per-FOV local px columns, matching polygon placement::

        x_global = x0 + x_local
        y_global = y0 + y_local                  if the FOV is flipped
                 = y0 + (FOV_HEIGHT - y_local)    otherwise

    where ``x0``/``y0`` are the FOV's ``xmin``/``ymin``.  This mirrors the
    placement :func:`_read_polygons_csv` applies to polygon vertices, so
    transcripts co-register with polygons by construction (both share the
    same per-FOV local coordinate system).

    The flip height is *fov_height*, the run's FOV height (the reader passes it, so a
    stitched tile that overwrote ``ymax`` does not perturb placement); without it, each
    FOV's ``ymax - ymin``.  A non-flipped FOV with neither raises ``ValueError``.

    Looked up per row via ``Series.map`` (no join/shuffle), so it works for
    both pandas and Dask DataFrames.  *df* must contain *fov_col*,
    *x_local_col* and *y_local_col*.
    """
    x0 = fov_locs["xmin"].astype(float).to_dict()
    y0 = fov_locs["ymin"].astype(float)
    flip = fov_locs["flip_y"].astype(bool) if "flip_y" in fov_locs.columns else pd.Series(False, index=fov_locs.index)
    # Express the y flip as a per-FOV affine (offset + sign * y_local) so the
    # placement is plain arithmetic — no boolean ``Series.where``, whose
    # condition is fragile on Dask (``Series.map`` of a dict yields object
    # dtype there, which ``where`` rejects):
    #   flip:   y = y0 + y_local            -> offset = y0,        sign = +1
    #   noflip: y = y0 + (FOV - y_local)    -> offset = y0 + FOV,  sign = -1
    if fov_height is not None:
        height = pd.Series(float(fov_height), index=fov_locs.index)
    elif "ymax" in fov_locs.columns:
        height = fov_locs["ymax"].astype(float) - y0
    else:
        height = pd.Series(math.nan, index=fov_locs.index)
    if (~flip & ~(height > 0)).any():
        raise ValueError("place_local_in_fov_grid: no FOV height to flip y (pass fov_height or set ymax).")
    y_off = (y0 + height.where(~flip, 0.0)).to_dict()
    y_sgn = flip.map({True: 1.0, False: -1.0}).to_dict()

    # ``.astype(float)`` is required: on Dask, ``Series.map(dict)`` yields object
    # dtype, which would propagate through the arithmetic below.
    fov = df[fov_col]
    x_origin = fov.map(x0).astype(float)
    y_origin = fov.map(y_off).astype(float)
    y_sign = fov.map(y_sgn).astype(float)
    return df.assign(
        **{
            out_x: x_origin + df[x_local_col],
            out_y: y_origin + y_sign * df[y_local_col],
        }
    )


# ---------------------------------------------------------------------------
# polygons CSV -> DataFrame (global px)
# ---------------------------------------------------------------------------


def _degenerate_polygons(pdf: pd.DataFrame, rows: list[int]) -> dict[str, Any]:
    """Polygons that are no shape (GSM9539188: 1-2 vertices, 3 collinear), as flat arrays storable in attrs.

    ``cells`` is ``<fov>_<cell_ID>`` per polygon; the vertices are the deposited local px, ``n_vertices`` per polygon.
    """
    sub = pdf.iloc[rows]
    vx = [pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float) for v in sub["vx_local"]]
    vy = [pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float) for v in sub["vy_local"]]
    return {
        "n": len(rows),
        "cells": [f"{f}_{c}" for f, c in zip(sub["fov"], sub["cell_ID"], strict=True)],
        "n_vertices": [len(v) for v in vx],
        # attrs are JSON: a vertex that is no number is null
        "vertex_x_local_px": [None if math.isnan(v) else v for v in np.concatenate(vx).tolist()] if vx else [],
        "vertex_y_local_px": [None if math.isnan(v) else v for v in np.concatenate(vy).tolist()] if vy else [],
    }


def _read_polygons_csv(
    csv_path: Path,
    *,
    fov_locs: pd.DataFrame,
    use_polars: bool = True,
    n_workers: int | None = None,
    fov_set: set[int] | None = None,
    fov_height: float | None = None,
) -> pd.DataFrame:
    """Polygons in global px; a non-flipped FOV's y is flipped about *fov_height* (else its ``ymax - ymin``)."""
    if fov_locs is None:
        raise ValueError("fov_locs is required to globalize polygon coordinates.")

    opener = gzip.open if csv_path.suffix == ".gz" else open
    with opener(csv_path, "rt") as fh:
        raw_hdr = next(csv.reader(fh))
    rename = _match_header(raw_hdr)

    xl = next((c for c in raw_hdr if re.fullmatch(r"x_local_px", c, flags=re.I)), None)
    yl = next((c for c in raw_hdr if re.fullmatch(r"y_local_px", c, flags=re.I)), None)
    if xl is None or yl is None:
        xl = next((c for c in raw_hdr if c.strip().lower() in {"x", "x_px"}), None)
        yl = next((c for c in raw_hdr if c.strip().lower() in {"y", "y_px"}), None)
    if xl is None or yl is None:
        raise ValueError(f"{csv_path.name}: missing x_local_px / y_local_px columns (or acceptable fallback).")

    core_cols = {orig: canon for orig, canon in rename.items() if canon in {"fov", "cell_ID", "polygon_index"}}

    if use_polars:
        select_cols = [pl.col(orig).alias(core_cols[orig]) for orig in core_cols] + [
            pl.col(xl).alias("x_local"),
            pl.col(yl).alias("y_local"),
        ]
        lf = pl.scan_csv(csv_path).select(select_cols)
        if "polygon_index" not in core_cols.values():
            lf = lf.with_columns(pl.int_ranges(0, pl.len()).over(["fov", "cell_ID"]).alias("polygon_index"))
        pdf = (
            lf.group_by(["fov", "cell_ID", "polygon_index"], maintain_order=True)  # file order: reproducible
            .agg([pl.col("x_local").alias("vx_local"), pl.col("y_local").alias("vy_local")])
            .collect()
            .to_pandas()
        )
    else:
        usecols = list(core_cols.keys()) + [xl, yl]
        raw = pd.read_csv(
            csv_path,
            usecols=usecols,
            compression="gzip" if csv_path.suffix == ".gz" else None,
        ).rename(columns={**core_cols, xl: "x_local", yl: "y_local"})
        if "polygon_index" not in raw.columns:
            raw["polygon_index"] = raw.groupby(["fov", "cell_ID"]).cumcount()
        pdf = (
            raw.groupby(["fov", "cell_ID", "polygon_index"])
            .agg({"x_local": list, "y_local": list})
            .reset_index()
            .rename(columns={"x_local": "vx_local", "y_local": "vy_local"})
        )

    if fov_set is not None:
        pdf = pdf[pdf["fov"].isin(fov_set)].reset_index(drop=True)

    x_off = fov_locs["xmin"].astype(float).to_dict()
    y_off = fov_locs["ymin"].astype(float).to_dict()
    y_max = fov_locs["ymax"].astype(float).to_dict() if "ymax" in fov_locs.columns else None
    flip_map = fov_locs["flip_y"].astype(bool).to_dict() if "flip_y" in fov_locs.columns else None

    geoms: list[sgeom.Polygon | None] = []
    bad = 0
    bad_rows: list[int] = []

    for row, (fov, vx_local, vy_local) in enumerate(zip(pdf["fov"], pdf["vx_local"], pdf["vy_local"], strict=False)):
        if fov not in x_off:
            raise KeyError(f"FOV {fov} in polygons has no entry in fov_locs")

        x0 = x_off[fov]
        y0 = y_off[fov]

        extra_flip = bool(flip_map.get(fov, False)) if flip_map is not None else False
        h = math.nan  # a flipped FOV places y = y0 + y_local and needs no height
        if not extra_flip and fov_height is not None:
            h = float(fov_height)
        elif not extra_flip and y_max is not None and not math.isnan(y_max[fov]) and y_max[fov] > y0:
            h = y_max[fov] - y0
        elif not extra_flip:
            raise ValueError(
                f"{csv_path.name}: FOV {fov} has no FOV height to flip polygon y (no ymax, no fov_height)."
            )

        pts: list[tuple[float, float]] = []
        for xl_, yl_ in zip(vx_local, vy_local, strict=False):
            try:
                x = x0 + float(xl_)
                y_local = float(yl_)
                if extra_flip:
                    y = y0 + y_local
                else:
                    y = y0 + (h - y_local)
            except Exception:  # noqa: BLE001 - best-effort probe; failure handled below
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))

        if len({(round(x, 6), round(y, 6)) for x, y in pts}) < 3:
            geoms.append(None)
            bad += 1
            bad_rows.append(row)
            continue

        if pts[0] != pts[-1]:
            pts.append(pts[0])

        poly = sgeom.Polygon(pts)
        if not poly.is_valid or poly.is_empty:
            geoms.append(None)
            bad += 1
            bad_rows.append(row)
        else:
            geoms.append(poly)

    pdf["geometry"] = cast("list[Any]", geoms)
    degenerate = _degenerate_polygons(pdf, bad_rows) if bad else None
    if bad:
        logger.warning(
            "%s: %d polygon(s) with under 3 distinct vertices or no valid ring are no shape; their vertices are kept "
            "in attrs['cosmx']['degenerate_polygons'].",
            csv_path.name,
            bad,
        )
    pdf = pdf.dropna(subset=["geometry"]).reset_index(drop=True)
    if degenerate is not None:
        cells = {f"{f}_{c}" for f, c in zip(pdf["fov"], pdf["cell_ID"], strict=True)}
        degenerate["n_cells_without_polygon"] = len(set(degenerate["cells"]) - cells)
        pdf.attrs["degenerate_polygons"] = degenerate

    # Merge multi-polygon cells: a cell with multiple polygon_index values
    # must become a single MultiPolygon row to avoid duplicate global_cell_id.
    if (pdf.groupby(["fov", "cell_ID"]).size() > 1).any():

        def _merge_geoms(geoms):
            geoms = [g for g in geoms if g is not None]
            if len(geoms) == 1:
                return geoms[0]
            return sgeom.MultiPolygon(geoms)

        pdf = pdf.groupby(["fov", "cell_ID"], sort=False).agg({"geometry": _merge_geoms}).reset_index()

    pdf["bounds_max_x"] = pdf.geometry.map(lambda g: g.bounds[2])
    pdf["bounds_max_y"] = pdf.geometry.map(lambda g: g.bounds[3])

    return pdf


# ---------------------------------------------------------------------------
# parquet cache for transcripts
# ---------------------------------------------------------------------------


def _is_valid_parquet(path: Path) -> bool:
    try:
        pq.ParquetFile(path)
        return True
    except Exception:  # noqa: BLE001 - best-effort probe; failure handled below
        return False


# A numeric cell as CSV writes it; anything else in a numeric column is a deposit defect (Bruker's own Run5642_S3
# tx_file.csv line 29,518,023 holds "-6384.2.499666667"): stored as NaN and recorded, the row kept.
_NUMBER_RE = r"^\s*(?:[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|(?i:[-+]?(?:nan|inf|infinity)))\s*$"
UNPARSEABLE_SUFFIX = ".unparseable.json"


def _column_types(text: dict[str, list[str | None]], forced: set[str]) -> dict[str, pa.DataType]:
    """Each column's type from its first values (text): ``forced`` and the columns whose non-empty values are almost all
    numbers (at most 1 in 1000, or 1, not) are numeric, int64 when every number is a whole one, else float64; others text."""
    num = re.compile(_NUMBER_RE)
    out = {}
    for name, vals in text.items():
        vals = [v for v in vals if v is not None and v.strip() != ""]
        good = [v for v in vals if num.match(v)]
        if name in forced or (vals and len(vals) - len(good) <= max(1, len(vals) // 1000)):
            whole = name not in forced and all(re.fullmatch(r"\s*[-+]?\d+\s*", v) for v in good)
            out[name] = pa.int64() if whole else pa.float64()
        else:
            out[name] = pa.string()
    return out


def _tolerant_cast(batch: pa.RecordBatch, types: dict[str, pa.DataType], first_line: int, defects: list[dict]) -> pa.Table:
    """``batch`` (every column read as text) cast to ``types``; an unparseable numeric cell becomes null.

    Each such cell is appended to ``defects`` as ``{line, column, value, row}``: ``line`` is its 1-based line in the
    file (``first_line`` is the batch's first row's), ``row`` the row's fields joined by commas.
    """
    import pyarrow.compute as pc

    cols = {}
    for name, col in zip(batch.schema.names, batch.columns, strict=True):
        target = types[name]
        if not (pa.types.is_floating(target) or pa.types.is_integer(target)):
            cols[name] = col if target == pa.string() else pc.cast(col, target)
            continue
        blank = pc.or_kleene(pc.is_null(col), pc.equal(pc.utf8_trim_whitespace(col), ""))
        ok = pc.or_kleene(blank, pc.match_substring_regex(col, _NUMBER_RE))
        if bad := pc.indices_nonzero(pc.invert(ok)).to_pylist():
            for i in bad:
                row = ",".join("" if (v := c[i].as_py()) is None else str(v) for c in batch.columns)
                defects.append({"line": first_line + i, "column": name, "value": col[i].as_py(), "row": row})
        cols[name] = pc.cast(pc.if_else(pc.or_kleene(blank, pc.invert(ok)), pa.scalar(None, pa.string()), col), target)
    return pa.table(cols)


def _stream_csvgz_to_parquet(
    src: Path,
    parquet_path: Path,
    *,
    row_group_rows: int = 5_000_000,
    n_workers: int | None = None,
    block_size: int = 32 << 20,
) -> list[dict]:
    """Stream the transcript CSV into ``parquet_path``; return its unparseable numeric cells (see :func:`_tolerant_cast`)."""
    total_rows = _count_csv_rows(src, n_workers=n_workers)
    if total_rows == 0:
        raise ValueError(f"{src} appears empty or header-only")

    def open_src():
        if src.suffix != ".gz":
            return open(src, "rb"), None
        if n_workers and n_workers > 1 and shutil.which("pigz"):
            proc = subprocess.Popen(["pigz", f"-p{n_workers}", "-dc", str(src)], stdout=subprocess.PIPE, bufsize=2**20)
            return proc.stdout, proc
        return gzip.open(src, "rb"), None

    # Columns like y_global_px can mix plain ints and scientific notation
    # (e.g. "1e+05"), which Arrow's int64 auto-inference can't handle.
    # Force all plausible numeric coordinate columns to float64.
    _float_cols = {
        "x_local_px",
        "y_local_px",
        "x_global_px",
        "y_global_px",
        "x_global_mm",
        "y_global_mm",
        "z",
    }
    # No auto_dict_encode: the streaming reader fixes the schema from the first block, so a column sorted by a
    # high-cardinality key (e.g. "cell", GSE278133) is dictionary-typed there and fails once a later block has more
    # than 50 values. Parquet dictionary-encodes strings on write anyway.
    read_opts = pacsv.ReadOptions(block_size=block_size)
    fin, proc = open_src()
    header = next(csv.reader([fin.readline().decode()]))
    fin.close()
    if proc is not None:
        proc.wait()
    # read as text, typed from the first block and cast per batch: an unparseable numeric cell becomes null instead of
    # failing the whole file
    fin, proc = open_src()
    reader = pacsv.open_csv(
        fin, read_options=read_opts, convert_options=pacsv.ConvertOptions(column_types={n: pa.string() for n in header})
    )
    first = reader.read_next_batch()
    types = _column_types({n: first.column(n).to_pylist() for n in header}, _float_cols)
    inferred = pa.schema([(n, types[n]) for n in header])
    defects: list[dict] = []
    line = 2  # the first data row's line (one header line; a quoted field holding a newline would shift this)
    with (
        pq.ParquetWriter(parquet_path, inferred, compression="zstd") as writer,
        tqdm(total=total_rows, unit="rows", desc="CSV -> Parquet", unit_scale=True, dynamic_ncols=True) as bar,
    ):
        for batch in itertools.chain([first], reader):
            writer.write_table(_tolerant_cast(batch, types, line, defects), row_group_size=row_group_rows)
            line += batch.num_rows
            bar.update(batch.num_rows)
    fin.close()
    if proc is not None:
        proc.wait()
    return defects


def _count_csv_rows(src: Path, *, n_workers: int | None = None) -> int:
    if src.suffix == ".gz" and shutil.which("pigz") and shutil.which("wc"):
        cmd = f"pigz -dc -p{n_workers or 1} {src} | wc -l"
        rows = int(subprocess.check_output(cmd, shell=True).strip())
        return max(rows - 1, 0)
    if src.suffix != ".gz" and shutil.which("wc"):
        rows = int(subprocess.check_output(["wc", "-l", str(src)]).split()[0])
        return max(rows - 1, 0)

    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rb") as fh:
        buf_size = 2**20
        rows = 0
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            rows += chunk.count(b"\n")
    return max(rows - 1, 0)


def _resolve_tx_path(path: Path, dataset_id: str | None) -> Path:
    """Resolve a transcript CSV path.

    If *path* is a file, return it.  Otherwise, expect a directory
    containing ``<dataset_id>_tx_file.csv[.gz]``.
    """
    if path.is_file():
        return path

    if dataset_id is None:
        raise FileNotFoundError("Transcript path is a directory but no dataset_id was provided.")

    gz_path = path / f"{dataset_id}_tx_file.csv.gz"
    csv_path = path / f"{dataset_id}_tx_file.csv"
    src = gz_path if gz_path.exists() else csv_path
    if not src.exists():
        raise FileNotFoundError(f"No *_tx_file.* for dataset {dataset_id!r} under {path}")
    return src


def _parquet_cache_for_tx(
    path: Path,
    dataset_id: str | None,
    *,
    n_workers: int | None = None,
    row_group_rows: int = 5_000_000,
) -> Path:
    src = _resolve_tx_path(path, dataset_id)
    parquet_path = src.with_suffix(".parquet")

    if parquet_path.exists() and _is_valid_parquet(parquet_path):
        logger.info("[transcripts] Found Parquet cache — skipping conversion.")
        return parquet_path

    if parquet_path.exists():
        logger.warning("[transcripts] Found corrupted Parquet cache — rebuilding.")
        parquet_path.unlink()

    size_gb = src.stat().st_size / 1_073_741_824
    logger.warning(
        "[transcripts] Converting %s (%.1f GB) to Parquet for faster reads. "
        "This is a one-time operation but may take several minutes...",
        src.name,
        size_gb,
    )

    # write beside and rename on success: a failed conversion still closes the writer with a valid footer, and that
    # truncated file would be taken as a finished cache by the next run
    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    try:
        defects = _stream_csvgz_to_parquet(src, tmp_path, row_group_rows=row_group_rows, n_workers=n_workers)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    unparseable = parquet_path.with_suffix(UNPARSEABLE_SUFFIX)
    unparseable.unlink(missing_ok=True)
    if defects:  # beside the cache, so a reused cache still reports them
        unparseable.write_text(json.dumps(defects))
    tmp_path.replace(parquet_path)

    if not _is_valid_parquet(parquet_path):
        parquet_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not create a valid Parquet file at {parquet_path}")

    logger.info("[transcripts] Parquet cache ready at %s.", parquet_path.name)
    return parquet_path


# ---------------------------------------------------------------------------
# transcript CSV (small) -> pandas
# ---------------------------------------------------------------------------


def _maybe_warn_big_file(src: Path, *, threshold_gb: float = 1.0) -> bool:
    # gzip packs CosMx transcript CSVs ~8x (GSM9843767: 0.88 GiB .gz, 92.7M rows, 37 GB as pandas), so compare the
    # estimated CSV size.
    size_gb = src.stat().st_size * (8 if src.suffix == ".gz" else 1) / 1_073_741_824
    if size_gb > threshold_gb:
        return True
    return False


def _read_transcripts_csv(path: Path, dataset_id: str | None, nrows: int | None = None) -> pd.DataFrame:
    src = _resolve_tx_path(path, dataset_id)
    head = pd.read_csv(src, nrows=10_000, dtype=str)
    types = _column_types({c: [None if pd.isna(v) else v for v in head[c]] for c in head.columns}, set())
    numeric = [c for c, t in types.items() if t != pa.string()]
    df = pd.read_csv(src, nrows=nrows, dtype={c: str for c in numeric})  # numeric columns as text, cast below
    defects = []
    for c in numeric:
        text = df[c]
        ok = text.isna() | text.str.match(_NUMBER_RE).fillna(False)
        defects += [{"line": int(i) + 2, "column": c, "value": text[i]} for i in df.index[~ok]]
        df[c] = pd.to_numeric(text.where(ok))
    if defects:  # the deposited line itself (a small file: one more pass)
        want = {d["line"] for d in defects}
        with (gzip.open(src, "rt") if src.suffix == ".gz" else open(src)) as fh:
            lines = {n: ln.rstrip("\r\n") for n, ln in enumerate(fh, 1) if n in want}
        for d in defects:
            d["row"] = lines[d["line"]]
    df.attrs["unparseable"] = defects

    needed = ["x_global_px", "y_global_px", "target"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"The file {src} must contain the following columns: {', '.join(needed)}. Missing: {missing}")

    _pandas_categoricals_to_string(df)

    fov_ser = pd.to_numeric(df["fov"], errors="coerce").fillna(0).astype(int)
    cell_ser = pd.to_numeric(df["cell_ID"], errors="coerce").fillna(0).astype(int)
    df["fov"] = fov_ser
    df["cell_ID"] = cell_ser

    max_cell = int(cell_ser.max()) if len(cell_ser) else 0
    df["unique_cell_id"] = fov_ser * (max_cell + 1) * (cell_ser > 0).astype(int) + cell_ser

    return df
