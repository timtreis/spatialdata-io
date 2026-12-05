from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata._core.validation import check_valid_name
from spatialdata.models import PointsModel, ShapesModel, TableModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils._utils import _set_observation_unit, _set_reader_metadata
from spatialdata_io.readers.stereoseq import _bin_name, _default_dataset_id

__all__ = ["stereoseq_h5ad"]


def stereoseq_h5ad(
    path: str | Path,
    dataset_id: str | None = None,
    *,
    layer: str | None = None,
    positions: Literal["auto", "corner", "center"] = "auto",
    resolution_nm: float | None = None,
    resolution_source: str | None = None,
) -> SpatialData:
    """Read a *Stereo-seq* AnnData exported by stereopy (``stereo_to_anndata``): square bins, or cells without borders.

    stereopy writes the DNB position of each bin to ``obs["x"]``/``obs["y"]`` and ``obsm["spatial"]`` and the bin size,
    DNB pitch and chip id to ``uns["bin_size"]``, ``uns["resolution"]`` (nm) and ``uns["sn"]``. A bin's position is its
    corner (``(x // bin_size) * bin_size``) unless the export used ``center_coordinates=True``. The output is laid
    out as :func:`spatialdata_io.stereoseq_gef`: square shapes ``"{dataset_id}_square_XXXum"`` in DNB under a
    ``Scale`` of the pitch in µm, and the table ``"table"`` annotating them with every ``obs``/``var`` column, the
    layers and ``obsm["spatial"]`` (bin centres, DNB).

    A cell export (``uns["bin_type"] == "cell_bins"``, or the Seurat flavour's ``uns["sn"]`` of ``"cells"`` with no
    ``bin_size``) without ``obsm["cell_border"]`` has centroids and no size: its cells become the points
    ``"{dataset_id}_cell_centroids"`` (``x``, ``y``, ``cell_id``), and the table carries no region. An export with
    ``cell_border`` raises until that layout is checked. The Seurat flavour also drops ``uns["resolution"]``, so
    ``resolution_nm`` must be stated.

    Parameters
    ----------
    path
        The ``.h5ad`` file.
    dataset_id
        Defaults to the chip id in ``uns["sn"]``, else the first ``.``-separated token of the file name.
    layer
        Counts source: ``None`` reads ``X``, ``"raw"`` reads ``.raw.X``, any other name reads that layer. The counts must
        be integers (a normalized ``X`` raises; pass the layer holding the raw counts).
    positions
        ``"auto"`` reads the positions as bin corners when all are multiples of the bin size and raises otherwise;
        ``"corner"`` or ``"center"`` states it.
    resolution_nm
        DNB pitch in nm when ``uns["resolution"]`` is missing (needs ``resolution_source``); it may not contradict it.
    resolution_source
        Where ``resolution_nm`` comes from.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    path = Path(path)
    adata = ad.read_h5ad(path)
    uns = adata.uns
    sn = uns.get("sn")
    chip = str(sn["sn"].iloc[0]) if isinstance(sn, pd.DataFrame) and len(sn) and "sn" in sn else None
    # stereopy's Seurat flavour drops bin_type/bin_size/resolution; its cell export keeps sn = "cells" (GSE293043)
    cells = uns.get("bin_type") == "cell_bins" or ("bin_size" not in uns and chip == "cells")
    bin_type = "cell_bins" if cells else str(uns.get("bin_type", "bins"))
    if "cell_border" in adata.obsm:
        raise NotImplementedError(f"{path.name}: cell borders are not read yet (the cell_border frame is unchecked).")
    if not cells and "bin_size" not in uns:
        raise ValueError(f"{path.name}: uns has no 'bin_size' and is not a cell export; not a stereopy h5ad.")
    bin_size = 1 if cells else int(uns["bin_size"])
    if (resolution_nm is None) != (resolution_source is None):
        raise ValueError("`resolution_nm` and `resolution_source` go together: a stated pitch needs its source.")
    stated = uns.get("resolution")
    if stated is not None and resolution_nm is not None and float(stated) != float(resolution_nm):
        raise ValueError(f"{path.name}: uns['resolution'] is {stated} nm, not the stated {resolution_nm}.")
    if stated is None and resolution_nm is None:
        raise ValueError(f"{path.name}: uns has no 'resolution' (DNB pitch); pass resolution_nm with its source.")
    nm = float(stated) if stated is not None else float(resolution_nm)  # type: ignore[arg-type]
    nm = int(nm) if nm.is_integer() else nm
    source = "h5ad uns['resolution']" if stated is not None else str(resolution_source)

    if chip == "cells":
        chip = None
    dataset_id = dataset_id or chip or _default_dataset_id(path)
    region = f"{dataset_id}_cell_centroids" if cells else f"{dataset_id}_{_bin_name(bin_size, nm)}"
    check_valid_name(region)

    if layer is None:
        X = adata.X
    elif layer == "raw":
        if adata.raw is None:
            raise ValueError(f"{path.name} has no .raw.")
        X = adata.raw.X
    else:
        X = adata.layers[layer]
    data = X.data if hasattr(X, "data") else np.asarray(X)
    if not np.all(np.mod(data, 1) == 0):
        raise ValueError(
            f"{path.name}: the counts in {layer or 'X'} are not integers; pass layer= with the raw counts."
        )

    xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    r = nm / 1000
    transform = {"global": Scale([r, r], axes=("x", "y"))}
    var = adata.var.copy() if layer != "raw" else adata.raw.var.copy()
    layers = {k: v for k, v in adata.layers.items() if isinstance(k, str)}
    raw_note = None
    if adata.raw is not None and layer != "raw":  # never dropped: noted when equal to X, else kept as a layer
        same_axes = adata.raw.shape == adata.shape and (adata.raw.var_names == adata.var_names).all()
        if same_axes and (sp.csr_matrix(adata.raw.X) != sp.csr_matrix(X)).nnz == 0:
            raw_note = "equal to X"
        elif same_axes:
            layers["raw"], raw_note = adata.raw.X, "kept as layer 'raw'"
        else:
            raise ValueError(f"{path.name}: .raw has other genes than X; pass layer='raw' to read it.")
    meta = {
        "reader": "stereoseq_h5ad",
        "bin_type": bin_type,
        "resolution_nm": nm,
        "resolution_source": source,
        "counts": layer or "X",
        "chip": chip,
        "stereopy_uns_keys": sorted(map(str, uns.keys())),
        "layers_not_kept": [repr(k) for k in adata.layers.keys() if not isinstance(k, str)],  # not storable names
        "raw": raw_note,
    }
    if cells:  # centroids only, no border or area: points, never circles of an invented size
        table = ad.AnnData(X=X, obs=adata.obs.copy(), var=var, layers=layers)
        table.obsm["spatial"] = xy
        table.uns["spatialdata_io"] = meta | {"cell_shape": "points: no size stated"}
        _set_observation_unit(table, "cell", None)
        pts = PointsModel.parse(
            pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell_id": adata.obs_names.astype(str)}),
            transformations=transform,
        )
        return _set_reader_metadata(
            SpatialData(tables={"table": TableModel.parse(table)}, points={region: pts}), "stereoseq_h5ad"
        )
    if positions == "auto":
        if not np.all(np.mod(xy, bin_size) == 0):
            raise ValueError(
                f"{path.name}: the positions are not all multiples of bin_size {bin_size}, so they are not bin corners; "
                "state positions='center' or 'corner'."
            )
        positions = "corner"
    lo = xy if positions == "corner" else xy - bin_size / 2

    obs = adata.obs.copy()
    obs["bin_id"] = np.arange(len(obs), dtype=np.int64)
    obs["region"] = pd.Categorical([region] * len(obs))
    table = ad.AnnData(X=X, obs=obs, var=var, layers=layers)
    table.obsm["spatial"] = lo + bin_size / 2
    gdf = GeoDataFrame(
        geometry=shapely.box(lo[:, 0], lo[:, 1], lo[:, 0] + bin_size, lo[:, 1] + bin_size), index=obs["bin_id"].values
    )
    squares = ShapesModel.parse(gdf, transformations=transform)
    table.uns["spatialdata_io"] = meta | {"bin_size_dnb": bin_size, "bin_size_um": bin_size * r, "positions": positions}
    _set_observation_unit(table, None, bin_size * r)
    tables: dict[str, Any] = {
        "table": TableModel.parse(table, region=region, region_key="region", instance_key="bin_id")
    }
    return _set_reader_metadata(SpatialData(tables=tables, shapes={region: squares}), "stereoseq_h5ad")
