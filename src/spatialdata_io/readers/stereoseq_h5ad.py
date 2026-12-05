from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata._core.validation import check_valid_name
from spatialdata.models import ShapesModel, TableModel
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
    """Read a *Stereo-seq* AnnData exported by stereopy (``stereo_to_anndata``), square bins.

    stereopy writes the DNB position of each bin to ``obs["x"]``/``obs["y"]`` and ``obsm["spatial"]`` and the bin size,
    DNB pitch and chip id to ``uns["bin_size"]``, ``uns["resolution"]`` (nm) and ``uns["sn"]``. A bin's position is its
    corner (``(x // bin_size) * bin_size``) unless the export used ``center_coordinates=True``. The output is laid
    out as :func:`spatialdata_io.stereoseq_gef`: square shapes ``"{dataset_id}_square_XXXum"`` in DNB under a
    ``Scale`` of the pitch in µm, and the table ``"table"`` annotating them with every ``obs``/``var`` column, the
    layers and ``obsm["spatial"]`` (bin centres, DNB).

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
    bin_type = str(uns.get("bin_type", "bins"))
    if bin_type == "cell_bins" or "cell_border" in adata.obsm:
        raise NotImplementedError(f"{path.name}: cell bins are not read yet (the cell_border frame is unchecked).")
    if "bin_size" not in uns:
        raise ValueError(f"{path.name}: uns has no 'bin_size'; it is not a stereopy bin export.")
    bin_size = int(uns["bin_size"])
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

    sn = uns.get("sn")
    chip = str(sn["sn"].iloc[0]) if isinstance(sn, pd.DataFrame) and len(sn) and "sn" in sn else None
    dataset_id = dataset_id or chip or _default_dataset_id(path)
    region = f"{dataset_id}_{_bin_name(bin_size, nm)}"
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
    table = ad.AnnData(X=X, obs=obs, var=adata.var.copy() if layer != "raw" else adata.raw.var.copy())
    for k, v in adata.layers.items():
        table.layers[k] = v
    table.obsm["spatial"] = lo + bin_size / 2
    r = nm / 1000
    transform = {"global": Scale([r, r], axes=("x", "y"))}
    gdf = GeoDataFrame(
        geometry=shapely.box(lo[:, 0], lo[:, 1], lo[:, 0] + bin_size, lo[:, 1] + bin_size), index=obs["bin_id"].values
    )
    squares = ShapesModel.parse(gdf, transformations=transform)
    table.uns["spatialdata_io"] = {
        "reader": "stereoseq_h5ad",
        "bin_type": bin_type,
        "bin_size_dnb": bin_size,
        "bin_size_um": bin_size * r,
        "resolution_nm": nm,
        "resolution_source": source,
        "positions": positions,
        "counts": layer or "X",
        "chip": chip,
        "stereopy_uns_keys": sorted(map(str, uns.keys())),
    }
    _set_observation_unit(table, None, bin_size * r)
    tables: dict[str, Any] = {
        "table": TableModel.parse(table, region=region, region_key="region", instance_key="bin_id")
    }
    return _set_reader_metadata(SpatialData(tables=tables, shapes={region: squares}), "stereoseq_h5ad")
