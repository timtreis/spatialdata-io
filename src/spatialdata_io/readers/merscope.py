from __future__ import annotations

import csv
import gzip
import importlib
import re
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import anndata
import dask.dataframe as dd
import geopandas
import numpy as np
import pandas as pd
import shapely
import xarray
from dask import array as da
from dask_image.imread import imread
from scipy.sparse import csr_matrix
from shapely.geometry import MultiPolygon
from spatialdata import SpatialData, sanitize_table
from spatialdata._logging import logger
from spatialdata.models import Image2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Affine, BaseTransformation, Identity

from spatialdata_io._constants._constants import MerscopeKeys
from spatialdata_io._docs import inject_docs
from spatialdata_io.readers._utils._features import BLANK_NAME_RULES, feature_types_by_name, split_by_feature_type
from spatialdata_io.readers._utils._utils import _check_columns_kept, _set_observation_unit, _set_reader_metadata

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

SUPPORTED_BACKENDS = ["dask_image", "rioxarray"]
# The output before cell_boundaries.parquet: one feature_data_<fov>.hdf5 per FOV in this folder
LEGACY_BOUNDARIES_DIR = "cell_boundaries"


def _get_channel_names(images_dir: Path, z_layer: int | None = None) -> list[str]:
    """Stains with a ``mosaic_<stain>_z<k>.tif`` in ``images_dir``; with ``z_layer``, only those of that plane.

    A run can image a stain on some planes only, so each plane is read with its own stains.
    """
    exp = r"mosaic_(?P<stain>[\w|-]+[0-9]?)_z(?P<z>[0-9]+).tif"
    matches = [re.search(exp, file.name) for file in images_dir.iterdir()]
    stainings = {m.group("stain") for m in matches if m and (z_layer is None or int(m.group("z")) == z_layer)}
    # sort for a deterministic channel order: set iteration depends on PYTHONHASHSEED, which would
    # otherwise make the image channel axis (and its `c_coords`) order change between runs.
    return sorted(stainings)


def _first_existing(folder: Path, *names: str) -> Path:
    """The first of ``names`` that exists in ``folder``, else the first one (for the not-found warning)."""
    return next((folder / n for n in names if (folder / n).exists()), folder / names[0])


def _get_file_paths(path: Path, vpt_outputs: Path | str | dict[str, Any] | None) -> tuple[Path, Path, Path, Path]:
    """Gets the MERSCOPE file paths when vpt_outputs is provided.

    That is, (i) the file of transcript per cell, (ii) the cell metadata file, (iii) the cell boundary file, and
    (iv) the transcripts file
    """
    transcripts = path / MerscopeKeys.TRANSCRIPTS_FILE
    if vpt_outputs is None:
        return (
            path / MerscopeKeys.COUNTS_FILE,
            path / MerscopeKeys.CELL_METADATA_FILE,
            path / MerscopeKeys.BOUNDARIES_FILE,
            transcripts,
        )

    if isinstance(vpt_outputs, str) or isinstance(vpt_outputs, Path):
        vpt_outputs = Path(vpt_outputs)

        plausible_boundaries = [
            vpt_outputs / MerscopeKeys.CELLPOSE_BOUNDARIES,
            vpt_outputs / MerscopeKeys.WATERSHED_BOUNDARIES,
        ]
        valid_boundaries = [path for path in plausible_boundaries if path.exists()]

        assert valid_boundaries, (
            f"Boundary file not found - expected to find one of these files: {', '.join(map(str, plausible_boundaries))}"
        )

        # VPT names its outputs after the segmentation, e.g. cellpose_cell_by_gene.csv (BioImage Archive S-BIAD1093)
        # or cellpose-cell-by-gene.csv, cellpose_metadata.csv and cellpose-detected_transcripts.csv (Allen, on BIL).
        seg = valid_boundaries[0].name.removesuffix("_micron_space.parquet")
        return (
            _first_existing(
                vpt_outputs, MerscopeKeys.COUNTS_FILE, f"{seg}_cell_by_gene.csv", f"{seg}-cell-by-gene.csv"
            ),
            _first_existing(
                vpt_outputs, MerscopeKeys.CELL_METADATA_FILE, f"{seg}_cell_metadata.csv", f"{seg}_metadata.csv"
            ),
            valid_boundaries[0],
            transcripts
            if transcripts.exists()
            else _first_existing(vpt_outputs, f"{seg}-{MerscopeKeys.TRANSCRIPTS_FILE}"),
        )

    if isinstance(vpt_outputs, dict):
        return (
            Path(vpt_outputs[MerscopeKeys.VPT_NAME_COUNTS]),
            Path(vpt_outputs[MerscopeKeys.VPT_NAME_OBS]),
            Path(vpt_outputs[MerscopeKeys.VPT_NAME_BOUNDARIES]),
            transcripts,
        )

    raise ValueError(
        f"`vpt_outputs` has to be either `None`, `str`, `Path`, or `dict`. Found type {type(vpt_outputs)}."
    )


@inject_docs(ms=MerscopeKeys)
def merscope(
    path: str | Path,
    vpt_outputs: Path | str | dict[str, Any] | None = None,
    z_layers: int | list[int] | None = 3,
    region_name: str | None = None,
    slide_name: str | None = None,
    backend: Literal["dask_image", "rioxarray"] | None = None,
    transcripts: bool = True,
    cells_boundaries: bool = True,
    cells_table: bool = True,
    mosaic_images: bool = True,
    controls: Literal["keep", "drop"] = "keep",
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> SpatialData:
    """Read *MERSCOPE* data from Vizgen.

    This function reads the following files:

        - ``{ms.COUNTS_FILE!r}``: Counts file. If it is missing, the counts are built from the ``cell_id`` of each
          transcript in ``{ms.TRANSCRIPTS_FILE!r}`` (unassigned transcripts, ``cell_id`` -1, are dropped).
        - ``{ms.TRANSCRIPTS_FILE!r}``: Transcript file.
        - ``{ms.CELL_METADATA_FILE!r}``: Per-cell metadata file.
        - ``{ms.BOUNDARIES_FILE!r}``: Cell polygon boundaries. Without it, the older per-FOV
          ``cell_boundaries/feature_data_<fov>.hdf5`` files are read instead.
        - `mosaic_**_z*.tif` images inside the ``{ms.IMAGES_DIR!r}`` directory.

    Parameters
    ----------
    path
        Path to the region/root directory containing the *Merscope* files (e.g., `detected_transcripts.csv`).
    vpt_outputs
        Optional arguments to indicate the output of the vizgen-postprocessing-tool (VPT), when used.
        If a folder path is provided, it looks inside the folder for the following files:

            - ``{ms.COUNTS_FILE!r}``, else ``<seg>_cell_by_gene.csv`` or ``<seg>-cell-by-gene.csv``
            - ``{ms.CELL_METADATA_FILE!r}``, else ``<seg>_cell_metadata.csv`` or ``<seg>_metadata.csv``
            - ``{ms.CELLPOSE_BOUNDARIES!r}`` or ``{ms.WATERSHED_BOUNDARIES!r}`` (``<seg>`` is ``cellpose`` or
              ``watershed``)
            - ``<seg>-{ms.TRANSCRIPTS_FILE}``, if ``path`` has no ``{ms.TRANSCRIPTS_FILE!r}``

        If a dictionary, then the following keys should be provided with the desired path:

            - ``{ms.VPT_NAME_COUNTS!r}``
            - ``{ms.VPT_NAME_OBS!r}``
            - ``{ms.VPT_NAME_BOUNDARIES!r}``
    z_layers
        Indices of the z-layers to consider. Either one `int` index, or a list of `int` indices. If `None`, then no image is loaded.
        By default, only the middle layer is considered (that is, layer 3). Each layer is read with the stains
        that have a mosaic on it, so layers can differ in channels; a layer without any mosaic is skipped.
    region_name
        Name of the region of interest, e.g., `'region_0'`. If `None` then the name of the `path` directory is used.
    slide_name
        Name of the slide/run. If `None` then the name of the parent directory of `path` is used (whose name starts with a date).
    backend
        Either `"dask_image"` or `"rioxarray"` (the latter uses less RAM, but requires `rioxarray` to be installed). By default, uses `"rioxarray"` if and only if the `rioxarray` library is installed.
    transcripts
        Whether to read transcripts.
    cells_boundaries
        Whether to read cell boundaries (polygons).
    cells_table
        Whether to read cells table.
    mosaic_images
        Whether to read the mosaic images.
    controls
        ``"keep"`` keeps the blank codewords in the table, ``"drop"`` removes them. Every feature is typed in
        ``var["feature_types"]`` by name: one containing ``blank`` (case-insensitive) is ``Blank Codeword``, the
        rest ``Gene Expression``.
    imread_kwargs
        Keyword arguments to pass to the image reader.
    image_models_kwargs
        Keyword arguments to pass to the image models.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    if "chunks" not in image_models_kwargs:
        if isinstance(image_models_kwargs, MappingProxyType):
            image_models_kwargs = {}
        assert isinstance(image_models_kwargs, dict)
        image_models_kwargs["chunks"] = (1, 4096, 4096)
    if "scale_factors" not in image_models_kwargs:
        if isinstance(image_models_kwargs, MappingProxyType):
            image_models_kwargs = {}
        assert isinstance(image_models_kwargs, dict)
        image_models_kwargs["scale_factors"] = [2, 2, 2, 2]

    assert backend is None or backend in SUPPORTED_BACKENDS, (
        f"Backend '{backend} not supported. Should be one of: {', '.join(SUPPORTED_BACKENDS)}"
    )

    path = Path(path).absolute()
    count_path, obs_path, boundaries_path, transcript_path = _get_file_paths(path, vpt_outputs)
    images_dir = path / MerscopeKeys.IMAGES_DIR

    # The micron-to-mosaic-pixel transform only ships with the mosaic images. Without it the data stays
    # in micron space (identity), so partial reads (e.g. table/transcripts only) still work.
    transform_path = images_dir / MerscopeKeys.TRANSFORMATION_FILE
    if transform_path.exists():
        transform: BaseTransformation = Affine(
            np.genfromtxt(transform_path), input_axes=("x", "y"), output_axes=("x", "y")
        )
    else:
        logger.warning(f"Transformation file {transform_path} not found. Elements will be in micron space.")
        transform = Identity()
    transformations = {"global": transform}

    vizgen_region = path.name if region_name is None else region_name
    slide_name = path.parent.name if slide_name is None else slide_name
    dataset_id = f"{slide_name}_{vizgen_region}"
    region = f"{dataset_id}_polygons"

    # Images
    images = {}

    if mosaic_images:
        if not images_dir.exists():
            logger.warning(f"Image directory {images_dir} does not exist. Mosaic images are not loaded.")
        else:
            z_layers = [z_layers] if isinstance(z_layers, int) else z_layers or []
            reader = _get_reader(backend)
            for z_layer in z_layers:
                stainings = _get_channel_names(images_dir, z_layer)
                if not stainings:
                    logger.warning(f"No mosaic for z-layer {z_layer} in {images_dir}; that layer is not loaded.")
                    continue
                images[f"{dataset_id}_z{z_layer}"] = reader(
                    images_dir,
                    stainings,
                    z_layer,
                    image_models_kwargs,
                    **imread_kwargs,
                )

    # Transcripts
    points = {}

    if transcripts:
        if transcript_path.exists():
            points[f"{dataset_id}_transcripts"] = _get_points(transcript_path, transformations)
        else:
            logger.warning(f"Transcript file {transcript_path} does not exist. Transcripts are not loaded.")

    # Polygons
    shapes = {}

    if cells_boundaries:
        legacy = boundaries_path.parent / LEGACY_BOUNDARIES_DIR
        if boundaries_path.exists():
            shapes[f"{dataset_id}_polygons"] = _get_polygons(boundaries_path, transformations)
        elif sorted(legacy.glob("feature_data_*.hdf5")):
            shapes[f"{dataset_id}_polygons"] = _get_polygons(legacy, transformations)
        else:
            logger.warning(f"Boundary file {boundaries_path} does not exist. Cell boundaries are not loaded.")

    # Tables
    tables = {}

    if cells_table:
        if obs_path.exists() and count_path.exists():
            tables["table"] = _get_table(
                count_path, obs_path, vizgen_region, slide_name, dataset_id, region, controls=controls
            )
        elif obs_path.exists() and transcript_path.exists():
            logger.warning(f"{count_path.name} not found; counting the transcripts of {transcript_path.name} per cell.")
            tables["table"] = _get_table(
                count_path, obs_path, vizgen_region, slide_name, dataset_id, region, transcript_path, controls=controls
            )
        else:
            logger.warning(
                f"At least one of the following files does not exist: {count_path}, {obs_path}. The table is not loaded."
            )

    sdata = SpatialData(shapes=shapes, points=points, images=images, tables=tables)
    for table in sdata.tables.values():
        _set_observation_unit(table, "cell", None)
    return _set_reader_metadata(sdata, "merscope")


def _get_reader(backend: str | None) -> Callable[..., Image2DModel]:
    if backend is not None:
        return _rioxarray_load_merscope if backend == "rioxarray" else _dask_image_load_merscope
    # `find_spec` only reports whether the module can be *found*: importing it can still fail,
    # e.g. when `rasterio` is broken, and in that case we want the `dask_image` backend
    try:
        importlib.import_module("rioxarray")
    except ImportError:
        return _dask_image_load_merscope
    return _rioxarray_load_merscope


def _rioxarray_load_merscope(
    images_dir: Path,
    stainings: list[str],
    z_layer: int,
    image_models_kwargs: Mapping[str, Any],
    **kwargs: Any,
) -> Image2DModel:
    logger.info("Using rioxarray backend.")

    try:
        import rioxarray
    except ModuleNotFoundError:
        raise ModuleNotFoundError(
            "Using rioxarray backend requires to install the rioxarray library (`pip install rioxarray`)"
        ) from None
    from rasterio.errors import NotGeoreferencedWarning

    warnings.simplefilter("ignore", category=NotGeoreferencedWarning)

    im = xarray.concat(
        [
            rioxarray.open_rasterio(
                images_dir / f"mosaic_{stain}_z{z_layer}.tif",
                chunks=image_models_kwargs["chunks"],
                **kwargs,
            )
            .rename({"band": "c"})
            .reset_coords("spatial_ref", drop=True)
            for stain in stainings
        ],
        dim="c",
    )

    return Image2DModel.parse(im, c_coords=stainings, rgb=None, **image_models_kwargs)


def _dask_image_load_merscope(
    images_dir: Path,
    stainings: list[str],
    z_layer: int,
    image_models_kwargs: Mapping[str, Any],
    **kwargs: Any,
) -> Image2DModel:
    im = da.stack(
        [imread(images_dir / f"mosaic_{stain}_z{z_layer}.tif", **kwargs).squeeze() for stain in stainings],
        axis=0,
    )

    return Image2DModel.parse(
        im,
        dims=("c", "y", "x"),
        c_coords=stainings,
        rgb=None,
        **image_models_kwargs,
    )


def _get_points(transcript_path: Path, transformations: dict[str, BaseTransformation]) -> dd.DataFrame:
    # fov can be empty in later rows (GSE255892), which breaks dask's int64 inference from the first block.
    _check_not_truncated(transcript_path)
    transcript_df = dd.read_csv(transcript_path, dtype={"fov": "Int64"})
    # Make `gene` a categorical with *known* categories before parsing. Passing an object-dtype column
    # to `PointsModel.parse` leaves the dask categories "unknown": they then get inferred from a single
    # partition, which both forces repeated recomputation downstream and can silently turn genes that
    # are absent from the first partition into NaN. Computing the categories once here avoids both.
    transcript_df[MerscopeKeys.GENE_KEY] = transcript_df[MerscopeKeys.GENE_KEY].astype("category").cat.as_known()
    # the file's own x / y (positions in the FOV's pixels): PointsModel would drop them for global_x / global_y
    header = list(transcript_df.columns)
    own = {c: f"{c}_deposited" for c in ("x", "y", "z") if c in header}
    transcript_df = transcript_df.rename(columns=own)
    transcripts = PointsModel.parse(
        transcript_df,
        coordinates={"x": MerscopeKeys.GLOBAL_X, "y": MerscopeKeys.GLOBAL_Y, "z": MerscopeKeys.GLOBAL_Z},
        transformations=transformations,
        feature_key=MerscopeKeys.GENE_KEY,
        # `sort=True` skips an eager `is_monotonic_increasing` check on the index that otherwise scans
        # the whole transcripts file during this nominally lazy read.
        sort=True,
    )
    _check_columns_kept(
        header,
        transcripts,
        renamed=own | {MerscopeKeys.GLOBAL_X: "x", MerscopeKeys.GLOBAL_Y: "y", MerscopeKeys.GLOBAL_Z: "z"},
        file=transcript_path.name,
    )
    return transcripts


def _as_multipolygon(geom: Any) -> MultiPolygon:
    """Valid MultiPolygon of ``geom``'s polygonal parts (empty when it has none).

    Vizgen writes MultiPolygons, but watershed / custom segmentations can contain plain Polygons, and
    ``make_valid`` can split a self-intersecting ring into a GeometryCollection.
    """
    if geom is None or geom.is_empty:
        return MultiPolygon()
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if isinstance(geom, MultiPolygon):
        return geom
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    polys = [
        q
        for g in parts
        for q in (g.geoms if isinstance(g, MultiPolygon) else [g])
        if g.geom_type in ("Polygon", "MultiPolygon")
    ]
    return MultiPolygon(polys)


def _one_boundary_per_cell(geo_df: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
    """Keep one boundary per cell across z-planes.

    Standard Vizgen output repeats each 2D boundary on every z-plane, so z=0 is kept. With 3D segmentation
    each plane has its own polygons and many cells have none at z=0 (GSE307719): those cells take their
    largest non-empty polygon from another plane. The ``ZIndex`` column records the plane used.
    """
    geo_df = geo_df[~geo_df.geometry.is_empty]
    z = geo_df[MerscopeKeys.Z_INDEX]
    cell = geo_df[MerscopeKeys.METADATA_CELL_KEY]
    at_z0 = geo_df[z == 0]
    rest = geo_df[(z != 0) & ~cell.isin(at_z0[MerscopeKeys.METADATA_CELL_KEY])]
    if rest.empty:
        return at_z0
    rest = rest.loc[rest.geometry.area.groupby(rest[MerscopeKeys.METADATA_CELL_KEY]).idxmax()]
    logger.info(f"{len(rest)} cell(s) have no z=0 boundary; using their largest boundary from another z-plane.")
    return pd.concat([at_z0, rest])


def _read_legacy_boundaries(folder: Path) -> geopandas.GeoDataFrame:
    """Cell polygons from the older per-FOV ``feature_data_<fov>.hdf5`` files, shaped like the parquet.

    Each file holds ``featuredata/<cell id>/zIndex_<k>/p_<n>/coordinates`` (1 x vertices x 2, micron space),
    one MultiPolygon per cell and z-plane.
    """
    import h5py

    rows = []
    for file in sorted(folder.glob("feature_data_*.hdf5")):
        with h5py.File(file, "r") as h5:
            for cell, planes in h5["featuredata"].items():
                for name, plane in planes.items():
                    if not name.startswith("zIndex_"):
                        continue
                    rings = [shapely.Polygon(plane[p]["coordinates"][0]) for p in plane]
                    rows.append((cell, int(name.removeprefix("zIndex_")), MultiPolygon(rings)))
    cells, z, geoms = zip(*rows, strict=True) if rows else ((), (), ())
    return geopandas.GeoDataFrame(
        {MerscopeKeys.METADATA_CELL_KEY: list(cells), MerscopeKeys.Z_INDEX: list(z)}, geometry=list(geoms)
    )


def _get_polygons(boundaries_path: Path, transformations: dict[str, BaseTransformation]) -> geopandas.GeoDataFrame:
    """Cell polygons from the boundaries parquet, or from a folder of legacy per-FOV hdf5 files."""
    if boundaries_path.is_dir():
        geo_df = _read_legacy_boundaries(boundaries_path)
    else:
        geo_df = geopandas.read_parquet(boundaries_path).rename_geometry("geometry")
    geo_df = _one_boundary_per_cell(geo_df)
    # Repair invalid (e.g. self-intersecting) boundaries instead of dropping them: a dropped polygon leaves
    # its cell in the table annotating a shape that does not exist.
    geo_df.geometry = geo_df.geometry.map(_as_multipolygon)
    empty = geo_df.geometry.is_empty
    if empty.any():
        logger.warning(f"Dropping {int(empty.sum())} cell boundaries with no polygonal area after repair.")
        geo_df = geo_df[~empty]
    geo_df.index = geo_df[MerscopeKeys.METADATA_CELL_KEY].astype(str)

    return ShapesModel.parse(geo_df, transformations=transformations)


def _strip_uniform_prefix(ids: pd.Index) -> pd.Index | None:
    """Ids without a ``<prefix>_`` shared by all of them, or None when they don't share one."""
    parts = pd.Series(ids, dtype=str).str.rpartition("_")
    if (parts[0] == "").any() or parts[0].nunique() != 1:
        return None
    return pd.Index(parts[2]).rename(ids.name)


def _last_row_fields(path: Path) -> tuple[int, int]:
    """Fields in the header and in the last non-empty line of a CSV; a file cut mid-row has fewer in the last."""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    if gz:  # a gzipped table has no random access: stream it to its last line
        with gzip.open(path, "rb") as f:
            head = f.readline()
            tail = head
            for line in f:
                if line.strip():
                    tail = line
    else:
        with open(path, "rb") as f:
            head = f.readline()
            f.seek(max(0, f.seek(0, 2) - (1 << 16)))
            tail = f.read().rstrip(b"\r\n").rsplit(b"\n", 1)[-1]
    head, tail = head.rstrip(b"\r\n"), tail.rstrip(b"\r\n")
    return tuple(len(next(csv.reader([b.decode("utf-8", "replace")]))) for b in (head, tail))  # type: ignore[return-value]


def _check_not_truncated(path: Path, what: str = "") -> None:
    """Raise when the last row of ``path`` has fewer fields than its header (GSM8082299: an upload cut mid-row)."""
    n_head, n_last = _last_row_fields(path)
    if n_last < n_head:
        raise ValueError(f"{path.name} truncated: {what}last row has {n_last} of {n_head} fields")


def _read_csv_str_index(path: Path) -> pd.DataFrame:
    """Read a cell table with its first column as a str index, whatever its header.

    GEO re-exports often leave the id header empty, so a dtype keyed by "cell"/"EntityID" never applies,
    and 39-digit EntityIDs (beyond int64) would parse as Python ints.
    """
    first = pd.read_csv(path, nrows=0).columns[0]
    return pd.read_csv(path, index_col=0, dtype={first: str})


_TX_CHUNK_ROWS = 5_000_000


def _counts_from_transcripts(transcript_path: Path, cells: pd.Index) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cells x genes counts from the ``cell_id`` of each transcript, for deposits without a cell_by_gene file.

    The transcripts are read in chunks; unassigned ones are not counted: ``cell_id`` -1, or 0 when 0 is not a metadata
    cell (MERSCOPE software 234b, GSE325861; Vizgen ids are long EntityIDs). Metadata cells without transcripts get an
    all-zero row; transcripts of other cells missing from the metadata are dropped with a warning. Returns the counts and
    ``{"cell_id", "n_unassigned", "n_assigned", "n_total"}`` for ``uns``.
    """
    _check_not_truncated(transcript_path)
    zero_is_cell = "0" in set(cells.astype(str))
    counts: pd.Series | None = None
    n_total = 0
    n_by_code = {"-1": 0, "0": 0}
    reader = pd.read_csv(
        transcript_path, usecols=["cell_id", "gene"], dtype={"cell_id": str, "gene": str}, chunksize=_TX_CHUNK_ROWS
    )
    codes = ("-1",) if zero_is_cell else ("-1", "0")
    for chunk in reader:
        n_total += len(chunk)
        for code in codes:
            n_by_code[code] += int((chunk["cell_id"] == code).sum())
        chunk_counts = chunk[~chunk["cell_id"].isin(codes)].value_counts(["cell_id", "gene"])
        counts = chunk_counts if counts is None else counts.add(chunk_counts, fill_value=0)
    if counts is None or counts.empty:
        raise ValueError(f"No transcript of {transcript_path.name} is assigned to a cell (all cell_id {codes}).")
    data = counts.astype(np.int64).unstack(fill_value=0)
    n_cell = int(counts.sum())
    if n_by_code["-1"] and n_by_code["0"]:
        raise ValueError(f"{transcript_path.name} marks unassigned transcripts both as cell_id -1 and 0.")
    code = "0" if n_by_code["0"] else "-1"
    info = {"cell_id": code, "n_unassigned": n_by_code[code], "n_assigned": n_cell, "n_total": n_total}
    logger.info(
        f"Built the counts from {transcript_path.name}: {n_cell:,} of {n_total:,} transcripts are assigned to a cell "
        f"({n_by_code[code]:,} unassigned, cell_id {code})."
    )
    if len(extra := data.index.difference(cells)):
        logger.warning(
            f"Dropped the transcripts of {len(extra)} cell(s) missing from the cell metadata, e.g. {list(extra[:3])}."
        )
    data = data.reindex(index=cells, fill_value=0)
    data.columns.name = None
    return data, info


def _get_table(
    count_path: Path,
    obs_path: Path,
    vizgen_region: str,
    slide_name: str,
    dataset_id: str,
    region: str,
    transcript_path: Path | None = None,
    controls: Literal["keep", "drop"] = "keep",
) -> anndata.AnnData:
    obs = _read_csv_str_index(obs_path)
    tx_info = None
    if count_path.exists() or transcript_path is None:
        data = _read_csv_str_index(count_path)
        _check_not_truncated(count_path, f"{len(data):,} rows vs {len(obs):,} cells in {obs_path.name}, ")
    else:
        # GSE327192: no cell_by_gene, but every transcript carries the cell it was assigned to.
        data, tx_info = _counts_from_transcripts(transcript_path, obs.index)
    # cell_metadata may list the cells in another order than cell_by_gene (GEO re-exports): align by id.
    missing = data.index.difference(obs.index)
    if len(missing) and (bare := _strip_uniform_prefix(data.index)) is not None and bare.isin(obs.index).all():
        # GSE269617: counted ids carry a sample prefix ("AbxF_<EntityID>") the metadata lacks; keep the EntityID.
        logger.warning(f"Matched {count_path.name} ids to {obs_path.name} after removing their shared prefix.")
        data.index, missing = bare, bare[:0]
    if len(missing):
        raise ValueError(
            f"{len(missing)} cell(s) of {count_path.name} are missing from {obs_path.name}, e.g. {list(missing[:3])}"
        )
    obs = obs.loc[data.index]

    # Store counts as a sparse matrix, like the other scverse readers (xenium/cosmx/...): MERSCOPE
    # matrices are only ~10% dense, so a dense `int64` X wastes roughly an order of magnitude of memory.
    adata = anndata.AnnData(csr_matrix(data.to_numpy()), obs=obs, var=pd.DataFrame(index=data.columns.astype(str)))
    adata.var["feature_types"] = feature_types_by_name(adata.var_names, BLANK_NAME_RULES)

    assert isinstance(adata.obs, pd.DataFrame)
    adata.obsm["spatial"] = adata.obs[[MerscopeKeys.CELL_X, MerscopeKeys.CELL_Y]].values
    adata.obs["region"] = pd.Series(vizgen_region, index=adata.obs_names, dtype="category")
    adata.obs["slide"] = pd.Series(slide_name, index=adata.obs_names, dtype="category")
    adata.obs["dataset_id"] = pd.Series(dataset_id, index=adata.obs_names, dtype="category")
    adata.obs[MerscopeKeys.REGION_KEY] = pd.Series(region, index=adata.obs_names, dtype="category")
    adata.obs[MerscopeKeys.METADATA_CELL_KEY] = adata.obs.index

    adata = split_by_feature_type(adata, controls=controls)["table"]  # by name only genes and blanks
    sanitize_table(adata)  # lab-added metadata columns such as "Custom cell groups" (GSE269617)
    table = TableModel.parse(
        adata,
        region_key=MerscopeKeys.REGION_KEY.value,
        region=region,
        instance_key=MerscopeKeys.METADATA_CELL_KEY.value,
    )
    if tx_info is not None:
        table.uns.setdefault("spatialdata_io", {})["unassigned_transcripts"] = tx_info
    return table
