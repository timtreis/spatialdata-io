from __future__ import annotations

import json
import logging
import math
import os
import re
import tarfile
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import dask.array as da
import h5py
import numpy as np
import packaging.version
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scanpy as sc
import shapely
import tifffile
import zarr
from dask.dataframe import read_csv as dask_read_csv
from dask.dataframe import read_parquet
from dask_image.imread import imread
from geopandas import GeoDataFrame
from shapely import GeometryType, Polygon, from_ragged_array
from skimage.draw import polygon
from spatialdata import SpatialData
from spatialdata.models import (
    Image2DModel,
    Labels2DModel,
    PointsModel,
    ShapesModel,
    TableModel,
)
from spatialdata.transformations import set_transformation
from spatialdata.transformations.transformations import Affine, Identity, Scale, Translation
from xarray import DataArray, DataTree

from spatialdata_io._constants._constants import XeniumKeys
from spatialdata_io._docs import inject_docs
from spatialdata_io._utils import deprecation_alias
from spatialdata_io.readers._atera_common import _tiled_imread
from spatialdata_io.readers._utils._features import split_by_feature_type
from spatialdata_io.readers._utils._utils import (
    _check_columns_kept,
    _initialize_raster_models_kwargs,
    _set_observation_unit,
    _set_reader_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anndata import AnnData
    from spatialdata._types import ArrayLike

__all__ = ["xenium", "xenium_aligned_image", "xenium_explorer_selection"]


def _zarr_array(group: zarr.Group, key: str) -> zarr.Array:
    node = group[key]
    if not isinstance(node, zarr.Array):
        raise TypeError(f"Expected {key!r} to be a zarr array, found {type(node).__name__}.")
    return node


@dataclass
class _XeniumCells:
    """Centralised cell-data context for a ``cells.zarr.zip``-backed Xenium output folder.

    All cell identity and mapping logic for zarr bundles is handled here. CSV-only bundles
    (no ``cells.zarr.zip``) have no context and are resolved by the module-level ``_csv_*``
    helpers instead; ``xenium()`` branches on ``cells_zarr_ctx is None`` between the two.

    The layout of ``cells.zarr.zip`` looks like::

        cells.zarr.zip/
        ├── cell_id          # (N, 2) uint32 — N cells × (prefix, suffix); encodes to strings
        ├── cell_summary     # (N, K) float  — all versions: K=7 (centroids, areas, z_level);
        │                    #                 v2.0.0+:      K=8 (adds nucleus_count)
        ├── masks/
        │   ├── 0            # nucleus raster labels
        │   └── 1            # cell   raster labels
        ├── polygon_sets/    # v2.0+  — cell_index[p] = parent cell row; raster label = p+1
        │   ├── 0/cell_index #   len = #nucleus polygons (≠ N for multinucleate/missing nuclei)
        │   └── 1/cell_index #   len = N; values = [0, 1, ..., N-1] (bijection for cells)
        └── seg_mask_value   # v1.3.0–v1.x only — raster label value per cell (cells only)

    The folder structure changed across XOA (Xenium Onboard Analysis) versions.
    This class detects which variant is present and exposes two booleans
    (``has_polygon_sets`` and ``has_seg_mask_value``) so callers never need to
    check versions directly.

    Version differences relevant to the reader
    -------------------------------------------
    **v1.0.x (up to, but excluding, v1.3.0)** — ``cell_id`` is a plain integer
    array (single column).  No ``seg_mask_value`` or ``polygon_sets``.

    **v1.3.0 (up to, but excluding, v2.0.0)** — ``cell_id`` becomes a ``(N, 2) uint32``
    array (prefix, suffix) that encodes to human-readable strings like ``aaaaficg-1``.
    ``seg_mask_value`` is present: it stores the actual raster label value for
    each cell (mask_index=1 only; nuclei have no dedicated mapping, which
    implies a strict 1:1 cell-to-nucleus relationship — no multinucleate cells
    and no cells without a nucleus).

    **v2.0.0+** — ``polygon_sets`` replaces ``seg_mask_value``.  Each mask index
    (0 = nuclei, 1 = cells) has a ``cell_index`` array whose length equals the
    number of polygons for that mask.  ``cell_index[p]`` is the 0-based row of
    ``cell_id`` that owns polygon ``p``.  The raster label for polygon ``p`` is
    ``p + 1`` (1-based polygon position; background = 0).

    For cells (mask 1) those two happen to be equal because ``cell_index`` is
    the trivial bijection ``[0, 1, ..., N-1]``, so ``p + 1 == cell_index[p] + 1``.
    For nuclei (mask 0) they differ: a multinucleate cell has two polygons
    ``p1 != p2`` with ``cell_index[p1] == cell_index[p2]``, giving them
    different raster labels (``p1+1`` vs ``p2+1``) while mapping to the same
    cell.  Cells without a detected nucleus have no entry in ``cell_index`` at all.

    ``has_polygon_sets`` and ``has_seg_mask_value`` are mutually exclusive.

    See Also
    --------
    - `Xenium output file overview <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance>`_
    - `XOA release notes (changelog) <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/release-notes/release-notes-for-xoa>`_
    """

    group: zarr.Group
    cell_id_str: np.ndarray | None
    version: packaging.version.Version | None
    has_polygon_sets: bool
    has_seg_mask_value: bool
    has_masks: bool
    nucleus_indices_mapping: pd.DataFrame | None = field(init=False)
    cell_indices_mapping: pd.DataFrame | None = field(init=False)

    def __post_init__(self) -> None:
        self.nucleus_indices_mapping = self.get_indices_mapping(mask_index=0)
        self.cell_indices_mapping = self.get_indices_mapping(mask_index=1)

    @classmethod
    def open(cls, path: Path, version: packaging.version.Version | None) -> _XeniumCells:
        """Open ``cells.zarr.zip`` from a Xenium output folder and return a populated instance.

        Parameters
        ----------
        path
            Xenium output folder (the directory that contains ``cells.zarr.zip``).
        version
            XOA version parsed from ``experiment.xenium``, or ``None`` if unavailable.
        """
        store = zarr.storage.ZipStore(path / XeniumKeys.CELLS_ZARR, read_only=True)
        group = zarr.open_group(store, mode="r")

        # For v < 1.3.0 the zarr cell_id array is 1-D plain integers with no prefix/suffix
        # encoding, so no string representation is produced here; cell_id_str stays None and
        # downstream code reads cell IDs directly from the parquet files.
        cell_id_str = None
        if version is not None and version >= packaging.version.parse("1.3.0"):
            cell_id_raw = np.asarray(_zarr_array(group, "cell_id")[...])
            cell_id_prefix, dataset_suffix = cell_id_raw[:, 0], cell_id_raw[:, 1]
            cell_id_str = cell_id_str_from_prefix_suffix_uint32(cell_id_prefix, dataset_suffix)

        has_polygon_sets = "polygon_sets" in group
        has_seg_mask_value = "seg_mask_value" in group
        # some sanity checks
        assert not (has_polygon_sets and has_seg_mask_value), (
            "cells.zarr.zip has both polygon_sets and seg_mask_value; these are mutually exclusive "
            "(polygon_sets is v2.0+, seg_mask_value is v1.3.x-v1.x)"
        )
        if version is not None:
            if has_polygon_sets:
                assert version >= packaging.version.parse("2.0.0"), (
                    f"polygon_sets found but version is {version}; expected >= 2.0.0"
                )
            if has_seg_mask_value:
                assert packaging.version.parse("1.3.0") <= version < packaging.version.parse("2.0.0"), (
                    f"seg_mask_value found but version is {version}; expected >= 1.3.0 and < 2.0.0"
                )

        return cls(
            group=group,
            cell_id_str=cell_id_str,
            version=version,
            has_polygon_sets=has_polygon_sets,
            has_seg_mask_value=has_seg_mask_value,
            has_masks="masks" in group,  # an ROI subset export can ship polygons without the raster masks
        )

    def get_indices_mapping(self, mask_index: int) -> pd.DataFrame | None:
        """Build the label_index <-> cell_id mapping.

        Parameters
        ----------
        mask_index
            0 for nuclei, 1 for cells. Corresponds to the mask/polygon_sets index
            in the cells.zarr.zip structure.

        Notes
        -----
        For v2.0+ (polygon_sets): uses polygon_sets/{mask_index}/cell_index.
        For v1.3.0–v1.x (seg_mask_value): only mask_index=1 (cells) returns a mapping;
        mask_index=0 (nuclei) returns None.  The nucleus label integers are identical to
        the cell labels (same seg_mask_value, strict 1:1 mapping), but no per-polygon
        nucleus mapping is needed for this version range.
        For v < 1.3.0: returns None (no mapping available).
        """
        if self.cell_id_str is not None and self.has_polygon_sets:
            cell_index = np.asarray(_zarr_array(self.group, f"polygon_sets/{mask_index}/cell_index")[...])
            label_index = np.arange(1, len(cell_index) + 1, dtype=np.int64)
            cell_id = self.cell_id_str[cell_index]
            return pd.DataFrame({"cell_id": cell_id, "label_index": label_index})
        if self.cell_id_str is not None and self.has_seg_mask_value and mask_index == 1:
            label_index = np.asarray(_zarr_array(self.group, "seg_mask_value")[...])
            expected = np.arange(1, len(label_index) + 1, dtype=label_index.dtype)
            if not np.array_equal(label_index, expected):
                warnings.warn(
                    f"seg_mask_value is not the expected contiguous range 1..N "
                    f"(version {self.version}). The label_index <-> cell_id mapping may be incorrect. "
                    "Please open an issue at https://github.com/scverse/spatialdata-io/issues.",
                    UserWarning,
                    stacklevel=2,
                )
            return pd.DataFrame({"cell_id": self.cell_id_str, "label_index": label_index.astype(np.int64)})
        return None

    def get_cell_metadata(self, path: Path) -> pd.DataFrame:
        """Read ``cells.parquet`` and cross-check its cell_id against the zarr cell_id array.

        Parameters
        ----------
        path
            Xenium output folder (the directory that contains ``cells.parquet``).

        Returns
        -------
        DataFrame with the parquet contents; the ``cell_id`` column is already decoded to str.
        """
        metadata = _read_cell_metadata(path)
        if self.cell_id_str is not None:
            try:
                _assert_arrays_equal_sampled(metadata[XeniumKeys.CELL_ID].values, self.cell_id_str)
            except AssertionError:
                warnings.warn(
                    f"The cell_id column in {XeniumKeys.CELL_METADATA_FILE!r} does not match the "
                    "cell_id array in cells.zarr.zip. This could indicate a format version not yet "
                    "supported. Please report this issue at "
                    "https://github.com/scverse/spatialdata-io/issues.",
                    UserWarning,
                    stacklevel=2,
                )
        return metadata

    def get_cell_summary(self) -> pd.DataFrame | None:
        """Read cells summary table from cells.zarr.zip.

        ``cell_summary`` exists in all XOA versions.  Returns ``None`` only for
        v < 1.3.0 where ``cell_id_str`` is unavailable and the rows cannot be
        matched to string cell IDs.  The returned DataFrame contains whatever
        columns are present: v1.x has 7 columns (centroids, areas, z_level);
        v2.0.0+ adds ``nucleus_count`` as an 8th column.
        """
        if self.cell_id_str is None:
            return None
        cell_summary = _zarr_array(self.group, "cell_summary")
        column_names = cell_summary.attrs["column_names"]
        if not isinstance(column_names, list):
            raise TypeError(f"Expected 'column_names' to be a list, found {type(column_names).__name__}.")
        df = pd.DataFrame(np.asarray(cell_summary[...]), columns=column_names)
        df[XeniumKeys.CELL_ID] = self.cell_id_str
        return df


@deprecation_alias(
    cells_as_shapes="cells_as_circles",
    cell_boundaries="cells_boundaries",
    cell_labels="cells_labels",
)
@inject_docs(xx=XeniumKeys)
def xenium(
    path: str | Path,
    *,
    cells_boundaries: bool = True,
    nucleus_boundaries: bool = True,
    cells_as_circles: bool = False,
    cells_labels: bool = True,
    nucleus_labels: bool = True,
    transcripts: bool = True,
    morphology_mip: bool = True,
    morphology_focus: bool = True,
    aligned_images: bool = True,
    cells_table: bool = True,
    n_jobs: int | None = None,
    controls: Literal["keep", "drop"] = "keep",
    gex_only: bool | None = None,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
    labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> SpatialData:
    """Read a *10x Genomics Xenium* dataset into a SpatialData object.

    This function reads the following files:

        - ``{xx.XENIUM_SPECS!r}``: File containing specifications.
        - ``{xx.NUCLEUS_BOUNDARIES_FILE!r}``: Polygons of nucleus boundaries.
        - ``{xx.CELL_BOUNDARIES_FILE!r}``: Polygons of cell boundaries.
        - ``{xx.TRANSCRIPTS_FILE!r}``: File containing transcripts.
        - ``{xx.CELL_FEATURE_MATRIX_FILE!r}``: File containing cell feature matrix.
        - ``{xx.CELL_METADATA_FILE!r}``: File containing cell metadata.
        - ``{xx.MORPHOLOGY_MIP_FILE!r}``: File containing morphology mip.
        - ``{xx.MORPHOLOGY_FOCUS_FILE!r}``: File containing morphology focus.

    .. seealso::

        - `10x Genomics Xenium file format <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance>`_.
        - `Release notes for the Xenium format <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/release-notes/release-notes-for-xoa>`_.

    Parameters
    ----------
    path
        Path to the dataset.
    cells_boundaries
        Whether to read cell boundaries (polygons).
    nucleus_boundaries
        Whether to read nucleus boundaries (polygons).
    cells_as_circles
        Whether to read cells also as circles (the center and the radius of each circle is computed from the
        corresponding labels cell).
    cells_labels
        Whether to read cell labels (raster). The polygonal version of the cell labels are simplified
        for visualization purposes, and using the raster version is recommended for analysis.
    nucleus_labels
        Whether to read nucleus labels (raster). The polygonal version of the nucleus labels are simplified
        for visualization purposes, and using the raster version is recommended for analysis.
    transcripts
        Whether to read transcripts.
    morphology_mip
        Whether to read the morphology mip image (available in versions < 2.0.0).
    morphology_focus
        Whether to read the morphology focus image.
    aligned_images
        Whether to also parse, when available, additional H&E or IF aligned images. For more control over the aligned
        images being read, in particular, to specify the axes of the aligned images, please set this parameter to
        `False` and use the `xenium_aligned_image` function directly.
    cells_table
        Whether to read the cell annotations in the `AnnData` table.
    n_jobs
        .. deprecated::
            ``n_jobs`` is not used anymore and will be removed in a future release. The reading time of shapes is now
            greatly improved and does not require parallelization.
    controls
        ``"keep"`` keeps the control features (negative control probes and codewords, genomic controls, unassigned,
        deprecated and blank codewords) in ``table``, ``"drop"`` removes them. Every feature is typed by
        ``var["feature_types"]``, the 10x ``feature_type``. "Protein Expression" always goes to ``table_protein``
        and any other type to ``table_<type>``.
    gex_only
        .. deprecated::
            Use `controls`. `True` maps to ``controls="drop"``, `False` to ``controls="keep"``; protein and other
            feature types are never dropped.
    imread_kwargs
        Keyword arguments to pass to the image reader.
    image_models_kwargs
        Keyword arguments to pass to the image models.
    labels_models_kwargs
        Keyword arguments to pass to the labels models.

    Returns
    -------
    :class:`spatialdata.SpatialData`

    Notes
    -----
    Old versions. Until spatialdata-io v0.6.0: `cells_as_circles` was `True` by default; the table was associated to the
    circles when `cells_as_circles` was `True`, and the table was associated to the polygons when `cells_as_circles`
    was `False`; the radii of the circles were computed form the nuclei instead of the cells.

    Performance. You can improve visualization performance (at the cost of accuracy) by setting `cells_as_circles` to `True`.

    CSV-only bundles. Pre-1.3.0 (XOA < 1.3.0) outputs, and GEO deposits reduced to the `.csv.gz`
    files, ship no parquet and no `cells.zarr.zip`; these are read from the CSV outputs instead. The
    raster labels normally stored in `cells.zarr.zip` are reconstructed by rasterizing the boundary
    polygons. The cell feature matrix is read from `cell_feature_matrix.h5`, or, when that is absent,
    from a `cell_feature_matrix/` MatrixMarket directory or `cell_feature_matrix.tar.gz`. Such
    deposits usually also omit the morphology and aligned images, so set `morphology_mip=False`,
    `morphology_focus=False` and `aligned_images=False` when they are absent.

    Examples
    --------
    This code shows how to change the annotation target of the table from the cell circles to the cell labels.
    >>> from spatialdata_io import xenium
    >>> sdata = xenium("path/to/raw/data", cells_as_circles=True)
    >>> sdata["table"].obs["region"] = "cell_labels"
    >>> sdata.set_table_annotates_spatialelement(
    ...     table_name="table", region="cell_labels", region_key="region", instance_key="cell_labels"
    ... )
    >>> sdata.write("path/to/data.zarr")
    """
    if n_jobs is not None:
        warnings.warn(
            "The `n_jobs` parameter is deprecated and will be removed in a future release. "
            "The reading time of shapes is now greatly improved and does not require parallelization.",
            DeprecationWarning,
            stacklevel=2,
        )
    if gex_only is not None:
        warnings.warn(
            "The `gex_only` parameter is deprecated; use `controls`. "
            f"gex_only={gex_only} maps to controls={'drop' if gex_only else 'keep'!r}, and protein goes to "
            "`table_protein` either way.",
            DeprecationWarning,
            stacklevel=2,
        )
        controls = "drop" if gex_only else "keep"
    image_models_kwargs, labels_models_kwargs = _initialize_raster_models_kwargs(
        image_models_kwargs, labels_models_kwargs
    )
    path = Path(path)
    with open(path / XeniumKeys.XENIUM_SPECS) as f:
        specs = json.load(f)
    # to trigger the warning if the version cannot be parsed
    version = _parse_version_of_xenium_analyzer(specs, hide_warning=False)

    specs["region"] = "cell_circles" if cells_as_circles else "cell_labels"

    # --- cells.zarr.zip (shared resource for labels, boundaries, and table enrichment) ---
    # CSV-only bundles (pre-1.3.0 / stripped GEO deposits) ship no cells.zarr.zip, so we read
    # everything from the .csv.gz files instead and leave the context unset; the raster labels are
    # then reconstructed from the boundary polygons (see _get_labels_from_boundaries).
    if (path / XeniumKeys.CELLS_ZARR).is_file():
        cells_zarr_ctx: _XeniumCells | None = _XeniumCells.open(path, version)
    else:
        cells_zarr_ctx = None

    # cell_id <-> label_index mappings. The zarr provides them; without it the same information lives
    # in the boundary parquet's or CSV's ``label_id`` column (v2/v3). Pre-1.3.0 CSVs have no ``label_id``,
    # so the mappings stay None and labels are keyed directly by the integer cell_id.
    if (nucleus_boundaries or nucleus_labels) and _empty_boundaries(
        path, XeniumKeys.NUCLEUS_BOUNDARIES_FILE, XeniumKeys.NUCLEUS_BOUNDARIES_FILE_CSV
    ):
        # a run without nucleus segmentation ships an empty nucleus boundary file (header-less CSV, 0-row parquet)
        warnings.warn("The nucleus boundary file is empty: no nucleus layer is read.", UserWarning, stacklevel=2)
        nucleus_boundaries = nucleus_labels = False
    cell_im = nucleus_im = None
    if cells_zarr_ctx is not None:
        cell_im = cells_zarr_ctx.cell_indices_mapping
        nucleus_im = cells_zarr_ctx.nucleus_indices_mapping
    # without a parsed XOA version the zarr gives no cell ids (GSM9945420, sddb_fpkou2xyxf): the boundary file's
    # label_id maps the same, else the polygons would be keyed by label_id instead of cell_id
    if cell_im is None and (cells_zarr_ctx is None or version is None) and (cells_boundaries or cells_labels):
        cell_im = _boundary_indices_mapping(path, XeniumKeys.CELL_BOUNDARIES_FILE, XeniumKeys.CELL_BOUNDARIES_FILE_CSV)
    if nucleus_im is None and (cells_zarr_ctx is None or version is None) and (nucleus_boundaries or nucleus_labels):
        nucleus_im = _boundary_indices_mapping(
            path, XeniumKeys.NUCLEUS_BOUNDARIES_FILE, XeniumKeys.NUCLEUS_BOUNDARIES_FILE_CSV
        )

    # --- table (required when cells_as_circles or boundaries are requested) ---
    if not cells_table and (cells_as_circles or cells_boundaries or nucleus_boundaries):
        logging.info("Reading the table is required for the requested elements; setting cells_table=True.")
        cells_table = True

    table = None
    circles = None
    centroids = None  # cells without a size: points (see _get_tables_and_circles)
    if cells_table:
        table, circles = _get_tables_and_circles(path, specs, cells_zarr_ctx)
        if not isinstance(circles, GeoDataFrame):
            centroids, circles = circles, None
        # Map the table to the cell_labels element when a label_index mapping exists, so the instance
        # key resolves against the raster labels instead of the circles. If any table cell lacks a
        # boundary (so has no label), warn and leave the table on circles rather than crash.
        label_index = None
        if cells_labels and cell_im is not None:
            label_index = _cell_id_to_label_index(cell_im)
        elif cells_labels and cells_zarr_ctx is None:
            label_index = _hex_cell_id_to_label_index(table.obs[str(XeniumKeys.CELL_ID)])
        if label_index is not None and centroids is None:
            table_ids = table.obs[str(XeniumKeys.CELL_ID)].to_numpy()
            if pd.Index(table_ids).isin(label_index.index).all():
                table.obs["cell_labels"] = label_index.loc[table_ids].to_numpy()
                if not cells_as_circles:
                    table.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY] = "cell_labels"
            else:
                warnings.warn(
                    "Some table cells have no boundary polygon, so the table could not be mapped to cell_labels. "
                    "This may indicate an unsupported format version; please report it.",
                    UserWarning,
                    stacklevel=2,
                )

    # --- read elements ---
    polygons = {}
    labels = {}
    points = {}
    images = {}

    # Nucleus and cell share one pipeline, differing only by file, mapping and mask index. Boundary
    # polygons also seed the CSV-reconstructed labels, so they are read whenever boundaries or the
    # derived labels are requested.
    for name, want_boundaries, want_labels, pq_file, csv_file, indices_mapping in (
        (
            "nucleus",
            nucleus_boundaries,
            nucleus_labels,
            XeniumKeys.NUCLEUS_BOUNDARIES_FILE,
            XeniumKeys.NUCLEUS_BOUNDARIES_FILE_CSV,
            nucleus_im,
        ),
        (
            "cell",
            cells_boundaries,
            cells_labels,
            XeniumKeys.CELL_BOUNDARIES_FILE,
            XeniumKeys.CELL_BOUNDARIES_FILE_CSV,
            cell_im,
        ),
    ):
        is_nucleus = name == "nucleus"
        masks = cells_zarr_ctx is not None and cells_zarr_ctx.has_masks
        polys = None
        if want_boundaries or (want_labels and not masks):
            if cells_zarr_ctx is not None and not masks and not _has_boundary_file(path, pq_file, csv_file):
                polys = _zarr_polygons(cells_zarr_ctx, 0 if is_nucleus else 1, specs)
            else:
                polys = _get_polygons(
                    path,
                    pq_file,
                    csv_file,
                    specs,
                    indices_mapping=indices_mapping,
                    is_nucleus=is_nucleus,
                    joined=(joined := {}),
                    degenerate=(degenerate := {}),
                )
                if joined and table is not None:
                    note = table.uns.setdefault("spatialdata_io", {}).setdefault("split_polygons_joined", {})
                    note[f"{name}_boundaries"] = joined
                if degenerate and table is not None:
                    note = table.uns.setdefault("spatialdata_io", {}).setdefault("degenerate_polygons", {})
                    note[f"{name}_boundaries"] = degenerate
        if want_labels:
            if masks:
                labels[f"{name}_labels"] = _get_labels(
                    cells_zarr_ctx.group, 0 if is_nucleus else 1, specs, labels_models_kwargs
                )
            elif polys is not None:
                # v1.x nuclei map 1:1 to the cells, so without a nucleus mapping they take the cells'
                labels[f"{name}_labels"] = _get_labels_from_boundaries(
                    polys, specs, indices_mapping if indices_mapping is not None else cell_im, labels_models_kwargs
                )
        if want_boundaries and polys is not None:
            polygons[f"{name}_boundaries"] = polys

    if transcripts:
        points["transcripts"] = _get_points(path, specs)

    if morphology_mip and (version is None or version < packaging.version.parse("2.0.0")):
        images["morphology_mip"] = _get_images(path, XeniumKeys.MORPHOLOGY_MIP_FILE, imread_kwargs, image_models_kwargs)
    if morphology_focus:
        images["morphology_focus"] = _get_morphology_focus(path, version, imread_kwargs, image_models_kwargs)

    # --- assemble SpatialData ---
    # split after the instance key remap above, so every table annotates the same element
    tables = split_by_feature_type(table, controls=controls) if table is not None else {}
    shapes = polygons
    if circles is not None and cells_as_circles:
        shapes["cell_circles"] = circles
    if centroids is not None:
        points["cell_centroids"] = centroids

    sdata = SpatialData(images=images, labels=labels, points=points, tables=tables, shapes=shapes)

    if aligned_images:
        extra_images = _add_aligned_images(path, imread_kwargs, image_models_kwargs)
        for key, value in extra_images.items():
            sdata.images[key] = value

    for table in sdata.tables.values():
        _set_observation_unit(table, "cell", None)
    if cells_zarr_ctx is not None and cells_zarr_ctx.has_masks and (cells_labels or nucleus_labels):
        attrs = cells_zarr_ctx.group.attrs
        sdata.attrs["xenium_masks"] = {
            "cells_zarr_version": f"{attrs.get('major_version')}.{attrs.get('minor_version')}",
            "pixels_per_micron": _mask_um_to_pixel(cells_zarr_ctx.group),
            "scale_to_global": _mask_scale(cells_zarr_ctx.group, specs),
        }
    return _set_reader_metadata(sdata, "xenium")


def _assert_arrays_equal_sampled(a: ArrayLike, b: ArrayLike, n: int = 1000) -> None:
    """Assert two arrays are equal by checking a random sample of entries."""
    assert len(a) == len(b), f"Array lengths differ: {len(a)} != {len(b)}"
    idx = np.random.default_rng(0).choice(len(a), size=min(n, len(a)), replace=False)
    np.testing.assert_array_equal(np.asarray(a[idx]), np.asarray(b[idx]))


def _rows_by_id(ids: ArrayLike, wanted: ArrayLike, where: str) -> np.ndarray | None:
    """The row of ``ids`` for each of ``wanted``, None if they are equal as they are.

    All ids are compared: a sample would miss a few rows in another place.

    Raises
    ------
    ValueError
        If the two don't hold the same ids, each once: the values could not be joined to their cells.
    """
    have, want = pd.Index(np.asarray(ids).astype(str)), pd.Index(np.asarray(wanted).astype(str))
    if have.is_unique and have.equals(want):
        return None
    if len(have) != len(want) or not have.is_unique or not want.is_unique or len(have.difference(want)):
        raise ValueError(
            f"The cell_id column of {where} and the cells of the matrix are not the same cells: {len(have)} and "
            f"{len(want)} rows, {have.nunique()} and {want.nunique()} different ids, "
            f"{len(have.intersection(want))} in both. They may belong to different segmentations."
        )
    return have.get_indexer(want)


def _decode_cell_id_column(cell_id_column: pd.Series) -> pd.Series:
    if len(cell_id_column) and isinstance(cell_id_column.iloc[0], bytes):
        return cell_id_column.str.decode("utf-8")
    return cell_id_column


def _hex_cell_id_to_label_index(cell_ids: ArrayLike) -> pd.Series | None:
    """cell_id (str) -> label_index (int) for hex cell_ids that have no ``label_id`` mapping.

    XOA 1.3-1.x boundary files carry hex cell_ids but no ``label_id``; the mask values live only in
    cells.zarr.zip, which stripped (e.g. GEO) deposits omit. The shifted-hex prefix decodes to the
    cell's integer id, which is unique within a single dataset suffix, so it labels the reconstructed
    raster and the table consistently. It need not equal the original XOA mask value. Returns None
    when the ids are not decodable hex ids, span several dataset suffixes, decode to 0 (background)
    or are not unique.
    """
    ids = np.asarray(cell_ids).astype(str)
    if not len(ids):
        return None
    try:
        prefix, suffix = prefix_suffix_uint32_from_cell_id_str(ids)
    except (KeyError, ValueError):
        return None
    if len(np.unique(suffix)) != 1 or (prefix == 0).any() or len(np.unique(prefix)) != len(prefix):
        return None
    return pd.Series(prefix.astype(np.int64), index=ids)


def _cell_id_to_label_index(indices_mapping: pd.DataFrame) -> pd.Series:
    """cell_id (str) -> label_index (int) lookup from an indices mapping."""
    return indices_mapping.set_index("cell_id")["label_index"]


def _join_rings(ids: pa.ChunkedArray, coords: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The row order that joins polygons whose rows lie in two places, and the ids of those polygons.

    A file written in shuffled chunks (GSE334605) has polygons cut at a chunk's edge. The order of the two pieces is
    proved by the ring: exactly one order has its first vertex equal to its last. ``(None, None)`` if a polygon has more
    pieces, if a piece is a ring of its own, or if both orders close or neither does. The joined polygon takes the place
    of its first piece.
    """
    codes, names = pd.factorize(ids.to_pandas())
    starts = np.flatnonzero(np.concatenate([[True], codes[1:] != codes[:-1]]))
    ends = np.concatenate([starts[1:], [len(codes)]])
    runs = pd.Series(np.arange(len(starts))).groupby(codes[starts]).agg(["size", "first", "last"])
    cut = runs[runs["size"] > 1]
    if (cut["size"] > 2).any():
        return None, None

    def same(a: int, b: int) -> bool:
        return bool((coords[a] == coords[b]).all())

    parts = [np.arange(s, e) for s, e in zip(starts, ends, strict=True)]
    for a, b in zip(cut["first"], cut["last"], strict=True):
        (sa, ea), (sb, eb) = (starts[a], ends[a]), (starts[b], ends[b])
        if any(e - s > 1 and same(s, e - 1) for s, e in ((sa, ea), (sb, eb))):
            return None, None
        forward, backward = same(sa, eb - 1), same(sb, ea - 1)
        if forward == backward:
            return None, None
        parts[a] = np.concatenate([parts[a], parts[b]] if forward else [parts[b], parts[a]])
        parts[b] = parts[b][:0]
    return np.concatenate(parts), np.asarray(names)[cut.index.to_numpy()].astype(str)


def _get_polygons(
    path: Path,
    file: str,
    csv_file: str,
    specs: dict[str, Any],
    indices_mapping: pd.DataFrame | None = None,
    is_nucleus: bool = False,
    joined: dict[str, Any] | None = None,
    degenerate: dict[str, Any] | None = None,
) -> GeoDataFrame | None:
    """Parse boundary polygons from a parquet file.

    Parameters
    ----------
    indices_mapping
        When provided (from ``_XeniumCells``),
        contains ``cell_id`` and ``label_index`` columns. The parquet ``label_id`` column is used
        for fast integer-based change detection (to locate all the vertices of each polygon).
        When None, falls back to cell_id-based grouping from the parquet (Xenium < 2.0).
    is_nucleus
        When True (nucleus boundaries), use ``label_index`` as the GeoDataFrame index and store
        ``cell_id`` as a column. This gives each nucleus a distinct integer id matching the raster
        labels, correctly handling multinucleate cells.
        When False (cell boundaries), use ``cell_id`` as the GeoDataFrame index.

    Notes
    -----
    GeoDataFrame index type by version and element:

    **v2.0+ with label_id in parquet** (indices_mapping provided):

    - nuclei: ``label_index`` (int) from zarr, ``cell_id`` (str) stored as column.
    - cells: ``cell_id`` (str) from zarr.

    **v2.0.0 early builds without label_id** (indices_mapping can't be used for nuclei):

    - nuclei: skipped (returns None). The parquet merges multinucleate cells into
      degenerate polygons. A warning is emitted suggesting ``spatialdata.to_polygons()``.
    - cells: ``cell_id`` (str) from zarr (indices_mapping still provided).

    **v1.3.x** (indices_mapping is None for nuclei, provided for cells):

    - nuclei: ``cell_id`` (str) from parquet fallback.
    - cells: ``cell_id`` (str) from zarr via ``seg_mask_value``.

    **v < 1.3.0** (indices_mapping is None):

    - nuclei: ``cell_id`` (str) from parquet fallback.
    - cells: ``cell_id`` (str) from parquet fallback.
    """
    # Check whether the parquet has a label_id column (v2.0+). When present, use it for
    # fast integer-based change detection. Otherwise fall back to cell_id strings.
    if (path / file).is_file():
        parquet_schema = pq.read_schema(path / file)
        has_label_id = "label_id" in parquet_schema.names

        columns_to_read = [str(XeniumKeys.BOUNDARIES_VERTEX_X), str(XeniumKeys.BOUNDARIES_VERTEX_Y)]
        columns_to_read.append("label_id" if has_label_id else str(XeniumKeys.CELL_ID))
        table = pq.read_table(path / file, columns=columns_to_read)
    else:
        # CSV-only export. v2/v3 CSVs carry label_id (as the parquet does); pre-1.3.0 CSVs do not,
        # in which case rows are grouped by the integer cell_id.
        csv_path = _resolve_csv(path, csv_file)
        has_label_id = _has_label_id(csv_path)
        id_column = "label_id" if has_label_id else str(XeniumKeys.CELL_ID)
        df = pd.read_csv(
            csv_path,
            usecols=[id_column, str(XeniumKeys.BOUNDARIES_VERTEX_X), str(XeniumKeys.BOUNDARIES_VERTEX_Y)],
        )
        table = pa.Table.from_pandas(df, preserve_index=False)

    x = table.column(str(XeniumKeys.BOUNDARIES_VERTEX_X)).to_numpy()
    y = table.column(str(XeniumKeys.BOUNDARIES_VERTEX_Y)).to_numpy()
    coords = np.column_stack([x, y])

    n = len(x)

    if has_label_id:
        id_col = table.column("label_id")
        id_arr = id_col.to_numpy()
        change_mask = id_arr[1:] != id_arr[:-1]
    else:
        id_col = table.column(str(XeniumKeys.CELL_ID))
        change_mask = pc.not_equal(id_col.slice(0, n - 1), id_col.slice(1)).to_numpy(zero_copy_only=False)
    group_starts = np.where(np.concatenate([[True], change_mask]))[0]
    n_unique_ids = pc.count_distinct(id_col).as_py()
    split: np.ndarray | None = None
    if len(group_starts) != n_unique_ids:
        # without label_id, a mapping is applied by position, which a file written in pieces can't promise
        rows, split = (None, None) if indices_mapping is not None and not has_label_id else _join_rings(id_col, coords)
        if rows is None:
            raise ValueError(
                f"In {file}, rows belonging to the same polygon must be contiguous. "
                f"Expected {n_unique_ids} group starts, but found {len(group_starts)}. "
                f"This indicates non-consecutive polygon rows."
            )
        coords, id_col = coords[rows], id_col.take(pa.array(rows))
        if has_label_id:
            id_arr = id_col.to_numpy()
        codes = pd.factorize(id_col.to_pandas())[0]
        group_starts = np.where(np.concatenate([[True], codes[1:] != codes[:-1]]))[0]

    group_ends = np.concatenate([group_starts[1:], [n]])

    # A polygon ring needs >= 4 coordinates; XOA occasionally emits 2-3 vertex boundaries, which make
    # shapely raise. Drop them, except when indices_mapping must align 1:1 with the polygons.
    sizes = group_ends - group_starts
    keep = sizes >= 4
    if not keep.all() and (has_label_id or indices_mapping is None):
        # not a polygon, but deposited: its id and vertices go to the table's uns (``degenerate`` from the caller)
        bad = np.flatnonzero(~keep)
        if degenerate is not None:
            starts = group_starts[bad]
            verts = np.concatenate([coords[a:b] for a, b in zip(starts, group_ends[bad], strict=True)])
            degenerate.update(  # flat arrays: storable in the table's uns (a ragged list is not)
                {
                    "n": len(bad),
                    "ids": np.asarray([str(v) for v in id_col.take(pa.array(starts)).to_pylist()]),
                    "n_vertices": sizes[bad].astype(np.int64),
                    "vertex_x": verts[:, 0],
                    "vertex_y": verts[:, 1],
                }
            )
        warnings.warn(
            f"{len(bad)} boundaries with fewer than 4 vertices in {file} are no polygon; they are kept in "
            "table.uns['spatialdata_io']['degenerate_polygons'], not in the shapes.",
            UserWarning,
            stacklevel=3,
        )
        rows = np.repeat(keep, sizes)
        coords = coords[rows]
        id_col = id_col.filter(pa.array(rows))
        if has_label_id:
            id_arr = id_arr[rows]
        group_ends = np.cumsum(sizes[keep])
        group_starts = group_ends - sizes[keep]

    # offsets for ragged array:
    # offsets[0] (ring_offsets): describing to which rings the vertex positions belong to
    # offsets[1] (geom_offsets): describing to which polygons the rings belong to
    ring_offsets = np.concatenate([[0], group_ends])  # vertex positions
    geom_offsets = np.arange(len(group_starts) + 1)  # [0, 1, 2, ..., n_polygons]

    geoms = from_ragged_array(GeometryType.POLYGON, coords, offsets=(ring_offsets, geom_offsets))
    if split is not None and joined is not None:
        ids = pd.Series(id_col.take(pa.array(group_starts)).to_pandas().astype(str).to_numpy())
        bad = ids[ids.isin(split) & ~shapely.is_valid(geoms)]  # kept as deposited, not repaired
        joined |= {"n": len(split), "ids": sorted(split), "invalid": sorted(bad)}

    if indices_mapping is not None and not has_label_id and is_nucleus:
        # Xenium 2.0.0 early builds: parquet lacks label_id and groups nucleus boundaries by
        # cell_id, merging multiple nuclei of multinucleate cells into a single degenerate polygon.
        # The resulting geometry is invalid (two rings concatenated as one), so we skip nucleus
        # boundaries entirely for this format version.
        # See: https://github.com/scverse/spatialdata-io/discussions/387
        warnings.warn(
            "Nucleus boundaries are not supported for this Xenium format version (v2.0.0 early "
            "builds without label_id in the parquet). The parquet merges multinucleate cells into "
            "degenerate polygons. Skipping nucleus boundaries. You can derive nucleus polygons from "
            "the raster labels using spatialdata.to_polygons(). "
            "See https://github.com/scverse/spatialdata-io/discussions/387 for details.",
            UserWarning,
            stacklevel=3,
        )
        return None
    if indices_mapping is not None:
        if has_label_id:
            # The parquet may not contain all polygons present in the zarr (e.g. some cells lack
            # boundary data). Align indices_mapping to the actual parquet polygons using their
            # label_id values, which correspond to label_index in the zarr mapping.
            parquet_label_ids = id_arr[group_starts]  # one label_id per polygon, in parquet order
            indices_mapping = indices_mapping.set_index("label_index").loc[parquet_label_ids].reset_index()
        assert len(indices_mapping) == len(group_starts), (
            f"Expected {len(group_starts)} polygons, but indices_mapping has {len(indices_mapping)} entries."
        )
        if is_nucleus:
            # Use label_index (int) as GeoDataFrame index, cell_id as column.
            geo_df = GeoDataFrame(
                {"geometry": geoms, str(XeniumKeys.CELL_ID): indices_mapping["cell_id"].values},
                index=indices_mapping["label_index"].values,
            )
        else:
            # Use cell_id (str) as GeoDataFrame index.
            geo_df = GeoDataFrame({"geometry": geoms}, index=indices_mapping["cell_id"].values)
            geo_df.index.name = "cell_id"
    else:
        # Fall back to extracting unique cell IDs from parquet (slow for large_string columns).
        # Triggered when indices_mapping is None: v < 1.3.0 (both nuclei and cells, because
        # cell_id_str is unavailable from zarr) and v1.3.x nuclei (seg_mask_value covers
        # cells only, so nucleus_indices_mapping is None).
        # Possible improvement: for versions >= 1.3.0 and < 2.0.0, we know that the nuclei maps in a 1-to-1
        #   fashion to the cells, so we could modify get_indices_mapping NOT to return None
        #   in that case, which would imply that we don't fall into this slow fallback. This
        #   could be work for a future version.
        unique_ids = id_col.take(pa.array(group_starts)).to_pylist()
        index = _decode_cell_id_column(pd.Series(unique_ids))
        geo_df = GeoDataFrame({"geometry": geoms}, index=index.values)
        geo_df.index.name = "cell_id"

    scale = Scale([1.0 / specs["pixel_size"], 1.0 / specs["pixel_size"]], axes=("x", "y"))
    return ShapesModel.parse(geo_df, transformations={"global": scale})


def _has_boundary_file(path: Path, file: str, csv_file: str) -> bool:
    return any((path / n).is_file() for n in (file, csv_file, csv_file.removesuffix(".gz")))


def _zarr_polygons(cells: _XeniumCells, mask_index: int, specs: dict[str, Any]) -> GeoDataFrame:
    """Boundary polygons from cells.zarr ``polygon_vertices`` (v1.x: x, y interleaved, in microns), indexed by cell_id.

    For bundles whose cells.zarr has no raster ``masks`` and no boundary file beside it (an ROI subset export,
    Zenodo 17822301). Polygons with fewer than 3 vertices are dropped with a warning.
    """
    if cells.cell_id_str is None:
        raise ValueError("cells.zarr.zip has no masks and no boundary file, and its cell ids cannot be decoded")
    verts = np.asarray(_zarr_array(cells.group, "polygon_vertices")[mask_index])
    n_vertices = np.asarray(_zarr_array(cells.group, "polygon_num_vertices")[mask_index])
    keep = n_vertices >= 3
    if not keep.all():
        warnings.warn(f"Dropping {int((~keep).sum())} polygons with fewer than 3 vertices.", UserWarning, stacklevel=3)
    geoms = shapely.polygons([verts[i, : 2 * n].reshape(n, 2) for i, n in enumerate(n_vertices) if n >= 3])
    geo_df = GeoDataFrame({"geometry": geoms}, index=cells.cell_id_str[keep])
    geo_df.index.name = "cell_id"
    scale = Scale([1.0 / specs["pixel_size"], 1.0 / specs["pixel_size"]], axes=("x", "y"))
    return ShapesModel.parse(geo_df, transformations={"global": scale})


def _mask_um_to_pixel(cells_zarr: zarr.Group) -> float:
    """Mask pixels per micron, from ``masks/homogeneous_transform`` (diag(4.705882, 4.705882, 1, 1) in real bundles)."""
    if "homogeneous_transform" not in cells_zarr["masks"]:
        raise ValueError(
            "cells.zarr.zip has masks but no masks/homogeneous_transform, so their pixel size is unknown and they "
            "cannot be placed. Pass `cells_labels=False` and `nucleus_labels=False` to read the rest."
        )
    t = np.asarray(_zarr_array(cells_zarr, "masks/homogeneous_transform"), dtype=float)
    factor = float(t[0, 0]) if t.shape == (4, 4) else 0.0
    if not factor > 0 or not np.allclose(t, np.diag([factor, factor, 1.0, 1.0]), atol=1e-6):
        raise ValueError(f"cells.zarr.zip: masks/homogeneous_transform is not one xy scale: {t.tolist()}")
    return factor


def _mask_scale(cells_zarr: zarr.Group, specs: dict[str, Any]) -> float:
    """``global`` units per mask pixel: 1 when the bundle's ``pixel_size`` is the masks' own."""
    scale = 1.0 / (_mask_um_to_pixel(cells_zarr) * specs["pixel_size"])
    return 1.0 if abs(scale - 1.0) < 1e-5 else scale  # the transform is stored as float32


def _get_labels(
    cells_zarr: zarr.Group,
    mask_index: int,
    specs: dict[str, Any],
    labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> DataArray:
    """Read the labels raster from cells.zarr.zip masks/{mask_index}, scaled from mask pixels to ``global``.

    A bundle without a morphology image may state another ``pixel_size`` than the masks have (GEO / Zenodo deposits
    read with ``pixel_size`` 1.0, ``global`` in microns): the masks are then 4.7 times finer than ``global``.
    """
    if mask_index not in [0, 1]:
        raise ValueError(f"mask_index must be 0 or 1, found {mask_index}.")
    masks = da.from_array(_zarr_array(cells_zarr, f"masks/{mask_index}"))
    scale = _mask_scale(cells_zarr, specs)
    transform = Identity() if scale == 1.0 else Scale([scale, scale], axes=("x", "y"))
    return Labels2DModel.parse(masks, dims=("y", "x"), transformations={"global": transform}, **labels_models_kwargs)


_LABELS_TILE = (4096, 4096)  # tile of the labels rebuilt from boundary polygons (64 MB of uint32)


def _get_labels_from_boundaries(
    shapes: GeoDataFrame,
    specs: dict[str, Any],
    indices_mapping: pd.DataFrame | None = None,
    labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> DataArray:
    """Reconstruct a raster labels element from boundary polygons.

    CSV-only bundles have no cells.zarr.zip mask arrays, so the labels are rebuilt by filling each
    boundary polygon with its integer label into a ``uint32`` raster (as the zarr masks are). The
    label is the integer ``cell_id`` (the GeoDataFrame index) for pre-1.3.0 bundles, or the
    ``label_index`` that ``indices_mapping`` maps the string ``cell_id`` to for v2/v3 bundles. The
    raster spans the polygons' bounding box with a transform that keeps it aligned in ``global``.
    """
    if indices_mapping is not None and not pd.api.types.is_integer_dtype(shapes.index):
        label = _cell_id_to_label_index(indices_mapping).loc[shapes.index].to_numpy()
    elif pd.api.types.is_integer_dtype(shapes.index):
        label = shapes.index.to_numpy()
    elif (hex_label := _hex_cell_id_to_label_index(shapes.index)) is not None:
        label = hex_label.to_numpy()
    else:
        # Non-integer cell_ids that are neither mapped by ``label_id`` nor decodable as 10x hex ids:
        # we have no integer to fill the raster with, so fail clearly rather than on ``astype``.
        raise ValueError(
            "Cannot build raster labels: boundary polygons have non-integer cell_ids but no "
            "label_index mapping (missing 'label_id' column). Please report this at "
            "https://github.com/scverse/spatialdata-io/issues."
        )
    # geometry is in microns; global == pixels == microns / pixel_size
    inv = 1.0 / specs["pixel_size"]
    minx, miny, maxx, maxy = shapes.total_bounds * inv
    x0, y0 = math.floor(minx), math.floor(miny)
    shape = (math.ceil(maxy) - y0, math.ceil(maxx) - x0)
    rings = [np.asarray(g.exterior.coords) * inv - (x0, y0) for g in shapes.geometry.to_numpy()]
    lo = np.array([r.min(axis=0) for r in rings]).reshape(-1, 2)  # (x, y) bounding box per polygon
    hi = np.array([r.max(axis=0) for r in rings]).reshape(-1, 2)
    label = label.astype(np.uint32)
    if n_zero := int((label == 0).sum()):  # 0 is background: such a cell stays in the shapes and table, not the raster
        warnings.warn(
            f"{n_zero} polygon(s) have label 0 (background), so they are not drawn in the labels: "
            f"{list(shapes.index[label == 0][:5])}",
            UserWarning,
            stacklevel=2,
        )

    # Filled tile by tile: a whole-slide raster is ~18 GB of uint32 (GEO flat deposits without cells.zarr.zip).
    # Each tile fills the polygons whose box overlaps it, in order, so later polygons win as in one global fill.
    def fill(block_info: dict[Any, Any]) -> np.ndarray:
        (ya, yb), (xa, xb) = block_info[None]["array-location"]
        tile = np.zeros((yb - ya, xb - xa), dtype=np.uint32)
        hit = np.flatnonzero((lo[:, 0] < xb) & (hi[:, 0] >= xa) & (lo[:, 1] < yb) & (hi[:, 1] >= ya))
        for i in hit:
            rr, cc = polygon(rings[i][:, 1] - ya, rings[i][:, 0] - xa, shape=tile.shape)
            tile[rr, cc] = label[i]
        return tile

    raster = da.map_blocks(fill, dtype=np.uint32, chunks=da.core.normalize_chunks(_LABELS_TILE, shape))
    transform = Translation([x0, y0], axes=("x", "y"))
    return Labels2DModel.parse(raster, dims=("y", "x"), transformations={"global": transform}, **labels_models_kwargs)


def _get_points(path: Path, specs: dict[str, Any]) -> pa.Table:
    if (path / XeniumKeys.TRANSCRIPTS_FILE).is_file():
        table = read_parquet(path / XeniumKeys.TRANSCRIPTS_FILE)
    elif (
        not any((path / n).is_file() for n in (XeniumKeys.TRANSCRIPTS_FILE_CSV, "transcripts.csv"))
        and (path / XeniumKeys.TRANSCRIPTS_ZARR).is_file()
    ):
        table = _read_transcripts_zarr(path / XeniumKeys.TRANSCRIPTS_ZARR)
    else:
        # pre-1.3.0 (XOA < 1.3.0) CSV-only export; gzip is not splittable, so read as one partition.
        table = dask_read_csv(_resolve_csv(path, XeniumKeys.TRANSCRIPTS_FILE_CSV), blocksize=None)

    # check if we need to decode bytes
    sample = table[XeniumKeys.FEATURE_NAME].head(1)
    needs_decode = isinstance(sample.iloc[0], bytes)

    if isinstance(table[XeniumKeys.FEATURE_NAME].dtype, pd.CategoricalDtype):  # transcripts.zarr.zip: known genes
        cat_dtype = table[XeniumKeys.FEATURE_NAME].dtype
    else:
        # get unique categories (fast)
        # a null feature_name (GSE: GSM9638040 transcripts.parquet) stays a null row; it is no category
        categories = table[XeniumKeys.FEATURE_NAME].drop_duplicates().compute().dropna()
        if needs_decode:
            categories = categories.str.decode("utf-8")
        cat_dtype = pd.CategoricalDtype(categories=categories)

    # decode column if needed, then convert to categorical
    if needs_decode:
        table[XeniumKeys.FEATURE_NAME] = table[XeniumKeys.FEATURE_NAME].map_partitions(
            lambda s: s.str.decode("utf-8").astype(cat_dtype), meta=pd.Series(dtype=cat_dtype)
        )
    else:
        table[XeniumKeys.FEATURE_NAME] = table[XeniumKeys.FEATURE_NAME].astype(cat_dtype)

    transform = Scale([1.0 / specs["pixel_size"], 1.0 / specs["pixel_size"]], axes=("x", "y"))
    points = PointsModel.parse(
        table,
        coordinates={
            "x": XeniumKeys.TRANSCRIPTS_X,
            "y": XeniumKeys.TRANSCRIPTS_Y,
            "z": XeniumKeys.TRANSCRIPTS_Z,
        },
        feature_key=XeniumKeys.FEATURE_NAME,
        instance_key=XeniumKeys.CELL_ID if XeniumKeys.CELL_ID in table.columns else None,
        transformations={"global": transform},
        sort=True,
    )
    _check_columns_kept(
        list(table.columns),
        points,
        renamed={XeniumKeys.TRANSCRIPTS_X: "x", XeniumKeys.TRANSCRIPTS_Y: "y", XeniumKeys.TRANSCRIPTS_Z: "z"},
        file="transcripts",
    )
    return points


def _read_transcripts_zarr(zip_path: Path, rows_per_partition: int = 5_000_000) -> Any:
    """Read the transcripts of ``transcripts.zarr.zip`` as a dask DataFrame with the parquet column names.

    Level 0 of ``grids/`` holds every transcript once, split into spatial tiles. Tiles are grouped into
    partitions of about ``rows_per_partition`` rows. The zarr has no per-transcript ``cell_id`` or
    ``overlaps_nucleus``, so those columns are absent. ``transcript_id`` is rebuilt from the two ``uuid``
    words as in the parquet.

    See https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-zarr#transcripts
    """
    import dask
    import dask.dataframe as dd

    root = zarr.open_group(zarr.storage.ZipStore(zip_path, read_only=True), mode="r")
    genes = pd.CategoricalDtype(root.attrs["gene_names"])  # type: ignore[arg-type]
    grid = root["grids/0"]
    if not isinstance(grid, zarr.Group):
        raise TypeError(f"Expected 'grids/0' in {zip_path.name} to be a zarr group, found {type(grid).__name__}.")
    tiles = sorted(grid.group_keys())

    def frame(loc: np.ndarray, uuid: np.ndarray, gene: np.ndarray, qv: np.ndarray) -> pd.DataFrame:
        uuid = uuid.astype(np.uint64)
        return pd.DataFrame(
            {
                "transcript_id": (uuid[:, 1] << np.uint64(32)) | uuid[:, 0],
                XeniumKeys.FEATURE_NAME: pd.Categorical.from_codes(gene[:, 0].astype(np.int32), dtype=genes),
                XeniumKeys.TRANSCRIPTS_X: loc[:, 0],
                XeniumKeys.TRANSCRIPTS_Y: loc[:, 1],
                XeniumKeys.TRANSCRIPTS_Z: loc[:, 2],
                XeniumKeys.QUALITY_VALUE: qv[:, 0],
            }
        )

    def load(keys: list[str]) -> pd.DataFrame:
        arrays = ("location", "uuid", "gene_identity", "quality_score")
        frames = [frame(*(np.asarray(_zarr_array(grid, f"{k}/{a}")[:]) for a in arrays)) for k in keys]
        return pd.concat(frames, ignore_index=True)

    meta = frame(
        np.empty((0, 3), np.float32),
        np.empty((0, 2), np.uint32),
        np.empty((0, 1), np.uint16),
        np.empty((0, 1), np.float32),
    )
    batches: list[list[str]] = [[]]
    n = 0
    for key in tiles:
        if n >= rows_per_partition:
            batches.append([])
            n = 0
        batches[-1].append(key)
        n += _zarr_array(grid, f"{key}/location").shape[0]
    return dd.from_delayed([dask.delayed(load)(b) for b in batches], meta=meta, verify_meta=False)


def _resolve_csv(path: Path, gz_name: str) -> Path:
    """Return the ``.csv.gz`` file, or the uncompressed ``.csv`` a GEO deposit may ship instead."""
    for name in (gz_name, gz_name.removesuffix(".gz")):
        if (path / name).is_file():
            return path / name
    raise FileNotFoundError(f"Neither {gz_name} nor {gz_name.removesuffix('.gz')} found in {path}.")


def _empty_boundaries(path: Path, parquet_name: str, gz_name: str) -> bool:
    """Whether the boundary file the reader would read holds no polygon: a 0-row parquet or an empty CSV."""
    if (path / parquet_name).is_file():
        return pq.read_metadata(path / parquet_name).num_rows == 0
    try:
        return pd.read_csv(_resolve_csv(path, gz_name), nrows=1).empty
    except FileNotFoundError:
        return False
    except pd.errors.EmptyDataError:
        return True


def _has_label_id(csv: Path) -> bool:
    """Whether a boundary CSV carries the ``label_id`` column (present in v2/v3, absent pre-1.3.0)."""
    return "label_id" in pd.read_csv(csv, nrows=0).columns


def _boundary_indices_mapping(path: Path, parquet_name: str, gz_name: str) -> pd.DataFrame | None:
    """Build the cell_id <-> label_index mapping from a boundary file's ``label_id`` column.

    Reads the parquet when present (bundles without cells.zarr.zip, e.g. XOA 3.1 exports with parquet
    only), else the CSV. v2/v3 boundary files carry a ``label_id`` column (the same integer the zarr
    stores as ``label_index``); pre-1.3.0 files do not, in which case there is nothing to map and
    ``None`` is returned so labels fall back to the integer ``cell_id``.
    """
    columns = [str(XeniumKeys.CELL_ID), "label_id"]
    if (path / parquet_name).is_file():
        if "label_id" not in pq.read_schema(path / parquet_name).names:
            return None
        df = pq.read_table(path / parquet_name, columns=columns).to_pandas()
    else:
        csv = _resolve_csv(path, gz_name)
        if not _has_label_id(csv):
            return None
        df = pd.read_csv(csv, usecols=columns)
    df = df.drop_duplicates("label_id")
    return pd.DataFrame(
        {"cell_id": _decode_cell_id_column(df[XeniumKeys.CELL_ID]).to_numpy(), "label_index": df["label_id"].to_numpy()}
    )


def _read_cell_metadata(path: Path) -> pd.DataFrame:
    """Read the cell metadata table, preferring parquet and falling back to CSV.

    Pre-1.3.0 (XOA < 1.3.0) exports ship ``cells.csv[.gz]`` instead of ``cells.parquet``;
    both carry identical columns.
    """
    if (path / XeniumKeys.CELL_METADATA_FILE).is_file():
        metadata = pd.read_parquet(path / XeniumKeys.CELL_METADATA_FILE)
    else:
        metadata = pd.read_csv(_resolve_csv(path, XeniumKeys.CELL_METADATA_FILE_CSV))
    metadata[XeniumKeys.CELL_ID] = _decode_cell_id_column(metadata[XeniumKeys.CELL_ID])
    return metadata


def _warn_if_scaled_protein(adata: AnnData) -> AnnData:
    """Warn that protein counts read from a non-HDF5 matrix are left in raw (scaled) units.

    Xenium stores Protein Expression counts multiplied by a ``protein_scaling_factor`` that only the
    HDF5 file records (verified: the MatrixMarket export carries the same scaled integers, and neither
    ``experiment.xenium`` nor ``protein_panel.json`` holds the factor). Without the HDF5 we cannot undo
    it, so the values stay a constant factor too large; warn rather than return them silently.
    """
    if "feature_types" in adata.var and (adata.var["feature_types"] == "Protein Expression").any():
        warnings.warn(
            "Protein Expression counts were read from a non-HDF5 matrix (MatrixMarket) and are left in "
            "raw, scaled units: the protein_scaling_factor needed to descale them is only stored in "
            "cell_feature_matrix.h5, which this bundle lacks. Divide table_protein by the factor "
            "yourself if you have it.",
            UserWarning,
            stacklevel=3,
        )
    return adata


def _read_cell_feature_matrix(path: Path) -> AnnData:
    """Read the cell feature matrix with every feature type, preferring the HDF5 file.

    CSV-only bundles (e.g. GEO deposits) often drop ``cell_feature_matrix.h5`` and keep only the
    MatrixMarket form, as a ``cell_feature_matrix/`` directory or a ``cell_feature_matrix.tar.gz``.
    """
    h5 = path / XeniumKeys.CELL_FEATURE_MATRIX_FILE
    if h5.is_file():
        adata = sc.read_10x_h5(h5, gex_only=False)
        # Undo fixed-point scaling factor applied to Xenium Protein data stored in HDF5.
        with h5py.File(h5, "r") as f:
            if "protein_scaling_factor" in f.attrs:
                protein_feats = np.flatnonzero(adata.var["feature_types"] == "Protein Expression")
                if len(protein_feats) > 0:
                    adata.X[:, protein_feats] /= f.attrs["protein_scaling_factor"]
        return adata
    if (path / XeniumKeys.CELL_FEATURE_MATRIX_DIR).is_dir():
        return _warn_if_scaled_protein(sc.read_10x_mtx(path / XeniumKeys.CELL_FEATURE_MATRIX_DIR, gex_only=False))
    if (path / XeniumKeys.CELL_FEATURE_MATRIX_TAR).is_file():
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(path / XeniumKeys.CELL_FEATURE_MATRIX_TAR) as tar:
                tar.extractall(tmp, filter="data")
            # the matrix trio may sit at the root or inside a single top-level directory
            # (ignore archive cruft like __MACOSX/ and dotfiles)
            inner = [p for p in Path(tmp).iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
            return _warn_if_scaled_protein(sc.read_10x_mtx(inner[0] if len(inner) == 1 else Path(tmp), gex_only=False))
    raise FileNotFoundError(
        f"No cell feature matrix found in {path}: expected {XeniumKeys.CELL_FEATURE_MATRIX_FILE}, "
        f"a {XeniumKeys.CELL_FEATURE_MATRIX_DIR}/ directory, or {XeniumKeys.CELL_FEATURE_MATRIX_TAR}."
    )


def _get_tables_and_circles(
    path: Path,
    specs: dict[str, Any],
    cells_zarr_ctx: _XeniumCells | None,
) -> tuple[AnnData, GeoDataFrame]:
    adata = _read_cell_feature_matrix(path)
    # get_cell_metadata decodes cell_id and cross-checks it against cells.zarr.zip; without the
    # zarr (pre-1.3.0 / CSV-only bundles) read the metadata directly from parquet or CSV.
    if cells_zarr_ctx is not None:
        metadata = cells_zarr_ctx.get_cell_metadata(path)
    else:
        metadata = _read_cell_metadata(path)
    order = _rows_by_id(metadata[XeniumKeys.CELL_ID].astype(str), adata.obs_names, XeniumKeys.CELL_METADATA_FILE)
    if order is not None:  # the same cells in another order (GSE334605): the matrix order is kept
        logging.info(f"{XeniumKeys.CELL_METADATA_FILE} lists the cells in another order; joined by cell_id.")
        metadata = metadata.iloc[order].reset_index(drop=True)
        adata.uns.setdefault("spatialdata_io", {})["cells_reordered_by_id"] = True
    circ = metadata[[XeniumKeys.CELL_X, XeniumKeys.CELL_Y]].to_numpy()
    adata.obsm["spatial"] = circ
    metadata.drop([XeniumKeys.CELL_X, XeniumKeys.CELL_Y], axis=1, inplace=True)
    # avoids anndata's ImplicitModificationWarning
    metadata.index = adata.obs_names
    adata.obs = metadata
    transform = Scale([1.0 / specs["pixel_size"], 1.0 / specs["pixel_size"]], axes=("x", "y"))
    if XeniumKeys.CELL_AREA not in adata.obs or adata.obs[XeniumKeys.CELL_AREA].isna().all():
        # no size stated (cells derived from the transcripts): points, never circles of an invented radius; the
        # table annotates no element and keeps the centroids in obsm["spatial"]
        table = TableModel.parse(adata)
        table.uns.setdefault("spatialdata_io", {})["cell_shape"] = "points: no size stated"
        ids = adata.obs[XeniumKeys.CELL_ID].astype(str).to_numpy()
        df = pd.DataFrame({"x": circ[:, 0], "y": circ[:, 1], "cell_id": ids})
        return table, PointsModel.parse(df, transformations={"global": transform})
    adata.obs["region"] = pd.Series(specs["region"], index=adata.obs_names, dtype="category")
    table = TableModel.parse(
        adata,
        region=specs["region"],
        region_key="region",
        instance_key=str(XeniumKeys.CELL_ID),
    )
    radii = np.sqrt(adata.obs[XeniumKeys.CELL_AREA].to_numpy() / np.pi)
    circles = ShapesModel.parse(
        circ,
        geometry=0,
        radius=radii,
        transformations={"global": transform},
        index=adata.obs[XeniumKeys.CELL_ID].copy(),
    )
    # Add z_level and nucleus_count from cell_summary (unavailable for v < 1.3.0 and CSV-only bundles).
    cell_summary = cells_zarr_ctx.get_cell_summary() if cells_zarr_ctx is not None else None
    if cell_summary is not None:
        order = _rows_by_id(cell_summary[XeniumKeys.CELL_ID], table.obs_names, "cell_summary of cells.zarr.zip")
        if order is not None:
            cell_summary = cell_summary.iloc[order]
        for col_key in (XeniumKeys.Z_LEVEL, XeniumKeys.NUCLEUS_COUNT):
            if str(col_key) in cell_summary.columns:
                table.obs[str(col_key)] = cell_summary[str(col_key)].values
    return table, circles


def _get_images(
    path: Path,
    file: str,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> DataArray | DataTree:
    # without dask_image options, read by the file's own tiles: imread makes each whole plane one chunk, and a
    # 4-channel 81664x54001 morphology_focus then decodes 4 x 8.8 GB planes at once (GEO GSM8978583: OOM at 64 GB)
    image = imread(path / file, **imread_kwargs) if imread_kwargs else _tiled_imread(path / file)[0]
    if image.ndim == 2:  # tifffile drops a single channel (pre-2.0 morphology_mip); dask_image.imread kept it
        image = image[None]
    if "c_coords" in image_models_kwargs and "dummy" in image_models_kwargs["c_coords"]:
        # Napari currently interprets 4 channel images as RGB; a series of PRs to fix this is almost ready but they will
        # not be merged soon.
        # Here, since the new data from the xenium analyzer version 2.0.0 gives 4-channel images that are not RGBA,
        # let's add a dummy channel as a temporary workaround.
        image = da.concatenate([image, da.zeros_like(image[0:1])], axis=0)
    return Image2DModel.parse(
        image,
        transformations={"global": Identity()},
        dims=("c", "y", "x"),
        rgb=None,
        **image_models_kwargs,
    )


def _get_morphology_focus(
    path: Path,
    version: packaging.version.Version | None,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> DataArray | DataTree:
    """Read morphology focus images, handling v1.x, v2/v3, and v4 formats."""
    if version is None or version < packaging.version.parse("2.0.0"):
        return _get_images(path, XeniumKeys.MORPHOLOGY_FOCUS_FILE, imread_kwargs, image_models_kwargs)

    morphology_focus_dir = path / XeniumKeys.MORPHOLOGY_FOCUS_DIR
    files = {f for f in os.listdir(morphology_focus_dir) if f.endswith(".ome.tif") and not f.startswith("._")}

    if XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_IMAGE.value.format(0) in files:
        # v2 or v3
        first_tiff_path = morphology_focus_dir / XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_IMAGE.value.format(0)
        if len(files) not in [1, 4]:
            raise ValueError(
                "Expected 1 (no segmentation kit) or 4 (segmentation kit) files in the morphology focus directory, "
                f"found {len(files)}: {files}"
            )
        if files != {XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_IMAGE.value.format(i) for i in range(len(files))}:
            raise ValueError(
                "Expected files in the morphology focus directory to be named as "
                f"{XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_IMAGE.value.format(0)} to "
                f"{XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_IMAGE.value.format(len(files) - 1)}, found {files}"
            )
        if len(files) == 1:
            channel_names = {
                0: XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_0.value,
            }
        else:
            channel_names = {
                0: XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_0.value,
                1: XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_1.value,
                2: XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_2.value,
                3: XeniumKeys.MORPHOLOGY_FOCUS_CHANNEL_3.value,
            }
    else:
        # slow import
        from ome_types import from_xml

        # v4
        if XeniumKeys.MORPHOLOGY_FOCUS_V4_DAPI_FILENAME.value not in files:
            raise ValueError(
                "Expected files in the morphology focus directory to be named as "
                f"chNNNN_<name>.ome.tif starting with {XeniumKeys.MORPHOLOGY_FOCUS_V4_DAPI_FILENAME.value}"
            )
        first_tiff_path = morphology_focus_dir / XeniumKeys.MORPHOLOGY_FOCUS_V4_DAPI_FILENAME.value
        ome_xml = tifffile.tiffcomment(first_tiff_path)
        if ome_xml is None:
            raise ValueError(f"Expected OME-XML metadata in {first_tiff_path}, found none.")
        ome = from_xml(ome_xml, validate=False)

        # Get channel names from the OME XML
        ome_channels = ome.images[0].pixels.channels
        channels = []
        for ome_ch in ome_channels:
            if ome_ch.name is None:
                raise ValueError(f"Found a channel without a name in {first_tiff_path}")
            # Parse the channel index from the channel id
            match = re.match(r"Channel:(\d+)", ome_ch.id)
            invalid_format_msg: str = (
                "Expected OME channel ID to be of the form 'Channel:<index>'. "
                + f"Found: {ome_ch.id} in file {first_tiff_path}"
            )
            if match is None:
                raise ValueError(invalid_format_msg)
            try:
                channel_idx = int(match.group(1))
            except ValueError as e:
                raise ValueError(invalid_format_msg) from e
            channels.append((channel_idx, ome_ch.name))
        channel_names = dict(sorted(channels))

    # this reads the scale 0 for all the 1 or 4 channels (the other files are parsed automatically)
    # dask.image.imread will call tifffile.imread which will give a warning saying that reading multi-file
    # pyramids is not supported; since we are reading the full scale image and reconstructing the pyramid, we
    # can ignore this
    class IgnoreSpecificMessage(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            # Ignore specific log message
            if "OME series cannot read multi-file pyramids" in record.getMessage():
                return False
            return True

    tf_logger = tifffile.logger()
    tf_logger.addFilter(IgnoreSpecificMessage())
    image_models_kwargs = dict(image_models_kwargs)
    assert "c_coords" not in image_models_kwargs, (
        "The channel names for the morphology focus images are handled internally"
    )
    image_models_kwargs["c_coords"] = list(channel_names.values())
    result = _get_images(
        morphology_focus_dir,
        first_tiff_path.name,
        imread_kwargs,
        image_models_kwargs,
    )
    tf_logger.removeFilter(IgnoreSpecificMessage())
    return result


def _add_aligned_images(
    path: Path,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> dict[str, DataTree]:
    """Discover and parse aligned images."""
    images = {}
    ome_tif_files = list(path.glob("*.ome.tif"))
    csv_files = list(path.glob("*.csv"))
    for file in ome_tif_files:
        element_name = None
        for suffix in [
            XeniumKeys.ALIGNED_HE_IMAGE_SUFFIX,
            XeniumKeys.ALIGNED_IF_IMAGE_SUFFIX,
        ]:
            if file.name.endswith(suffix):
                element_name = suffix.replace(XeniumKeys.ALIGNMENT_FILE_SUFFIX_TO_REMOVE, "")
                break
        if element_name is not None:
            # check if an alignment file exists
            expected_filename = file.name.replace(
                XeniumKeys.ALIGNMENT_FILE_SUFFIX_TO_REMOVE,
                XeniumKeys.ALIGNMENT_FILE_SUFFIX_TO_ADD,
            )
            alignment_files = [f for f in csv_files if f.name == expected_filename]
            assert len(alignment_files) <= 1, f"Found more than one alignment file for {file.name}."
            alignment_file = alignment_files[0] if alignment_files else None

            # parse the image
            image = xenium_aligned_image(file, alignment_file, imread_kwargs, image_models_kwargs)
            keypoints = [f for f in csv_files if f.name.endswith("keypoints.csv")]
            if alignment_file is None and element_name == "he_image" and len(keypoints) == 1:
                # bundles with keypoints but no alignment CSV (the Atera previews): 10x's alignment CSV is the
                # least-squares fit to the keypoints, so an affine fit to them places the image
                set_transformation(image, _affine_from_keypoints(keypoints[0]), "global")
                logging.info(f"{file.name} placed by an affine fit to {keypoints[0].name} (no alignment CSV).")
            images[element_name] = image
    return images


def _affine_from_keypoints(kp_file: Path) -> Affine:
    """Fit the least-squares affine from the keypoints' aligned-image px onto their morphology px.

    ``alignmentX/Y`` -> ``fixedX/Y``. A full affine rather than a similarity: the Atera preview scans carry about 0.2% anisotropy, which leaves 22 px
    residuals under a similarity fit and under 8 px under an affine (the Atera preview bundles).
    """
    kp = pd.read_csv(kp_file)
    src = np.c_[kp[["alignmentX", "alignmentY"]].to_numpy(dtype=float), np.ones(len(kp))]
    coef, *_ = np.linalg.lstsq(src, kp[["fixedX", "fixedY"]].to_numpy(dtype=float), rcond=None)
    return Affine(np.r_[coef.T, [[0.0, 0.0, 1.0]]], input_axes=("x", "y"), output_axes=("x", "y"))


def xenium_aligned_image(
    image_path: str | Path,
    alignment_file: str | Path | None,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
    dims: tuple[str, ...] | None = None,
    rgba: bool = False,
    c_coords: list[str] | None = None,
) -> DataTree:
    """Read an image aligned to a Xenium dataset, with an optional alignment file.

    Parameters
    ----------
    image_path
        Path to the image.
    alignment_file
        Path to the alignment file, if not passed it is assumed that the image is aligned.
    image_models_kwargs
        Keyword arguments to pass to the image models.
    dims
        Dimensions of the image (tuple of axes names); valid strings are "c", "x" and "y". If not passed, the function
        will try to infer the dimensions from the image shape. Please use this argument when the default behavior fails.
        Example: for an image with shape (1, y, 1, x, 3), use dims=("anystring", "y", "dummy", "x", "c"). Values that
        are not "c", "x" or "y" are considered dummy dimensions and will be squeezed (the data must have len 1 for
        those axes).
    rgba
        Interprets the `c` channel as RGBA, by setting the channel names to `r`, `g`, `b` (`a`). When `c_coords` is not
        `None`, this argument is ignored.
    c_coords
        Channel names for the image. By default, the function will try to infer the channel names from the image
        shape and name (by detecting if the name suggests that the image is a H&E image). Example: for an RGB image with
        shape (3, y, x), use c_coords=["r", "g", "b"].

    Returns
    -------
    The single-scale or multi-scale aligned image element.
    """
    image_path = Path(image_path)
    assert image_path.exists(), f"File {image_path} does not exist."
    image = imread(image_path, **imread_kwargs)

    # Depending on the version of pipeline that was used, some images have shape (1, y, x, 3) and others (3, y, x) or
    # (4, y, x).
    # since y and x are always different from 1, let's differentiate from the two cases here, independently of the
    # pipeline version.
    # Note that a more robust approach is to look at the xml metadata in the ome.tif; we should use this in a future PR.
    # In fact, it could be that the len(image.shape) == 4 has actually dimes (1, x, y, c) and not (1, y, x, c). This is
    # not a problem because the transformation is constructed to be consistent, but if is the case, the data orientation
    # would be transposed compared to the original image, not ideal.
    if dims is None:
        if len(image.shape) == 4:
            assert image.shape[0] == 1
            image = image.squeeze(0)
            # interleaved RGB reads as (1, y, x, 3); planar RGB (OME axes SYX, Atera v1 Onboard 1.1.1) as (1, 3, y, x)
            if image.shape[-1] in [3, 4]:
                dims = ("y", "x", "c")
            else:
                assert image.shape[0] in [3, 4]
                dims = ("c", "y", "x")
        else:
            assert len(image.shape) == 3
            assert image.shape[0] in [3, 4]
            dims = ("c", "y", "x")
    else:
        logging.info(f"Image has shape {image.shape}, parsing with dims={dims}.")
        image = DataArray(image, dims=dims)
        # squeeze spurious dimensions away
        to_squeeze = [dim for dim in dims if dim not in ["c", "x", "y"]]
        dims = tuple(dim for dim in dims if dim in ["c", "x", "y"])
        for dim in to_squeeze:
            image = image.squeeze(dim)

    if alignment_file is None:
        transformation = Identity()
    else:
        alignment_file = Path(alignment_file)
        assert alignment_file.exists(), f"File {alignment_file} does not exist."
        alignment = pd.read_csv(alignment_file, header=None).values
        transformation = Affine(alignment, input_axes=("x", "y"), output_axes=("x", "y"))

    if c_coords is None and (rgba or image_path.name.endswith(XeniumKeys.ALIGNED_HE_IMAGE_SUFFIX)):
        c_index = dims.index("c")
        n_channels = image.shape[c_index]
        if n_channels == 3:
            c_coords = ["r", "g", "b"]
        elif n_channels == 4:
            c_coords = ["r", "g", "b", "a"]

    return Image2DModel.parse(
        image,
        dims=dims,
        transformations={"global": transformation},
        c_coords=c_coords,
        **image_models_kwargs,
    )


def _selection_to_polygon(df: pd.DataFrame, pixel_size: float) -> Polygon:
    xy_keys = [XeniumKeys.EXPLORER_SELECTION_X, XeniumKeys.EXPLORER_SELECTION_Y]
    return Polygon(df[xy_keys].values / pixel_size)


def xenium_explorer_selection(
    path: str | Path, pixel_size: float = 0.2125, return_list: bool = False
) -> Polygon | list[Polygon]:
    """Read the coordinates of a selection `.csv` file exported from the `Xenium Explorer  <https://www.10xgenomics.com/support/software/xenium-explorer/latest>`_.

    This file can be generated by the "Freehand Selection" or the "Rectangular Selection".
    The output `Polygon` can be used for a polygon query on the pixel coordinate
    system (by default, this is the `"global"` coordinate system for Xenium data).
    If `spatialdata_xenium_explorer  <https://github.com/quentinblampey/spatialdata_xenium_explorer>`_ was used,
    the `pixel_size` argument must be set to the one used during conversion with `spatialdata_xenium_explorer`.

    In case multiple polygons were selected on the Explorer and exported into a single file, it will return a list of polygons.

    Parameters
    ----------
    path
        Path to the `.csv` file containing the selection coordinates
    pixel_size
        Size of a pixel in microns. By default, the Xenium pixel size is used.
    return_list
        If `True`, returns a list of Polygon even if only one polygon was selected

    Returns
    -------
    :class:`shapely.geometry.polygon.Polygon`
    """
    df = pd.read_csv(path, skiprows=2)

    if XeniumKeys.EXPLORER_SELECTION_KEY not in df:
        polygon = _selection_to_polygon(df, pixel_size)
        return [polygon] if return_list else polygon

    return [_selection_to_polygon(sub_df, pixel_size) for _, sub_df in df.groupby(XeniumKeys.EXPLORER_SELECTION_KEY)]


def _parse_version_of_xenium_analyzer(
    specs: dict[str, Any],
    hide_warning: bool = True,
) -> packaging.version.Version | None:
    # After using xeniumranger (e.g. 3.0.1.1) to resegment data from previous versions (e.g. xenium-1.6.0.7), a new dict is added to
    # `specs`, named 'xenium_ranger', which contains the key 'version' and whose value specifies the version of xeniumranger used to
    # resegment the data (e.g. 'xenium-3.0.1.1').
    # When parsing the outs/ folder from the resegmented data, this version (rather than the original 'analysis_sw_version') is used
    # whenever a code branch is dependent on the data version
    ranger = specs.get(XeniumKeys.XENIUM_RANGER) or {}
    # `xeniumranger rename` only renames the run and region: the data keep the analyzer's layout (GSE297945, XOA
    # 1.6.0.8 renamed by Xenium Ranger 3.1.1 still ships seg_mask_value)
    if ranger and not str(ranger.get("command_line", "")).split()[1:2] == ["rename"]:
        string = ranger["version"]
    else:
        string = specs[XeniumKeys.ANALYSIS_SW_VERSION]

    pattern = r"^(?:x|X)enium-(\d+\.\d+\.\d+(\.\d+-\d+)?)"

    result = re.search(pattern, string)
    # Example
    # Input: xenium-2.0.0.6-35-ga7e17149a
    # Output: 2.0.0.6-35

    warning_message = (
        f"Could not parse the version of the Xenium Analyzer from the string: {string}. This may happen for "
        "experimental version of the data. Please report in GitHub https://github.com/scverse/spatialdata-io/issues.\n"
        "The reader will continue assuming the latest version of the Xenium Analyzer."
    )

    if result is None:
        if not hide_warning:
            warnings.warn(warning_message, stacklevel=2)
        return None

    group = result.groups()[0]
    try:
        return packaging.version.parse(group)
    except packaging.version.InvalidVersion:
        if not hide_warning:
            warnings.warn(warning_message, stacklevel=2)
        return None


def _cell_id_str_from_prefix_suffix_uint32_reference(cell_id_prefix: ArrayLike, dataset_suffix: ArrayLike) -> ArrayLike:
    """Reference implementation of cell_id_str_from_prefix_suffix_uint32.

    Readable but slow for large arrays due to Python-level string operations.
    Kept as ground truth for testing the optimized version.

    See https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-zarr#cellID
    """
    # convert to hex, remove the 0x prefix
    cell_id_prefix_hex = [hex(x)[2:] for x in cell_id_prefix]

    # shift the hex values: '0'->'a', ..., '9'->'j', 'a'->'k', ..., 'f'->'p'
    hex_shift = {str(i): chr(ord("a") + i) for i in range(10)} | {
        chr(ord("a") + i): chr(ord("a") + 10 + i) for i in range(6)
    }
    cell_id_prefix_hex_shifted = ["".join([hex_shift[c] for c in x]) for x in cell_id_prefix_hex]

    # merge the prefix and the suffix
    cell_id_str = [
        str(x[0]).rjust(8, "a") + f"-{x[1]}" for x in zip(cell_id_prefix_hex_shifted, dataset_suffix, strict=False)
    ]

    return np.array(cell_id_str)


def cell_id_str_from_prefix_suffix_uint32(cell_id_prefix: ArrayLike, dataset_suffix: ArrayLike) -> ArrayLike:
    """Convert cell ID prefix/suffix uint32 pairs to the Xenium string representation.

    Each uint32 prefix is converted to 8 hex nibbles, each mapped to a character
    (0->'a', 1->'b', ..., 15->'p'), then joined with "-{suffix}".

    See https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-zarr#cellID
    """
    cell_id_prefix = np.asarray(cell_id_prefix, dtype=np.uint32)
    dataset_suffix = np.asarray(dataset_suffix)

    # Extract 8 hex nibbles (4 bits each) from each uint32, most significant first.
    # Each nibble maps to a character: 0->'a', 1->'b', ..., 9->'j', 10->'k', ..., 15->'p'.
    # Leading zero nibbles become 'a', equivalent to rjust(8, 'a') padding.
    shifts = np.array([28, 24, 20, 16, 12, 8, 4, 0], dtype=np.uint32)
    nibbles = (cell_id_prefix[:, np.newaxis] >> shifts) & 0xF
    char_codes = (nibbles + ord("a")).astype(np.uint8)

    # View the (n, 8) uint8 array as n byte-strings of length 8
    prefix_strs = char_codes.view("S8").ravel().astype("U8")

    suffix_strs = np.char.add("-", dataset_suffix.astype("U"))
    return np.char.add(prefix_strs, suffix_strs)


def prefix_suffix_uint32_from_cell_id_str(
    cell_id_str: ArrayLike,
) -> tuple[ArrayLike, ArrayLike]:
    # parse the string into the prefix and suffix
    cell_id_prefix_str, dataset_suffix = zip(*[x.split("-") for x in cell_id_str], strict=False)
    dataset_suffix_int = [int(x) for x in dataset_suffix]

    # reverse the shifted hex conversion
    hex_unshift = {chr(ord("a") + i): str(i) for i in range(10)} | {
        chr(ord("a") + 10 + i): chr(ord("a") + i) for i in range(6)
    }
    cell_id_prefix_hex = ["".join([hex_unshift[c] for c in x]) for x in cell_id_prefix_str]

    # Convert hex (no need to add the 0x prefix)
    cell_id_prefix = [int(x, 16) for x in cell_id_prefix_hex]

    return np.array(cell_id_prefix, dtype=np.uint32), np.array(dataset_suffix_int)
