"""A cells table without cell_area (cells derived from transcripts): the cells are points, never invented circles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spatialdata_io import xenium
from tests.test_xenium_cell_order import OFF, _bundle, _ids

N = 50


def _no_area(path: Path) -> Path:
    ids = _ids(N)
    _bundle(path, ids, ids)
    cells = pd.read_parquet(path / "cells.parquet").drop(columns="cell_area")
    cells.to_parquet(path / "cells.parquet")
    (path / "cell_boundaries.parquet").unlink()
    return path


@pytest.mark.parametrize("cells_as_circles", [False, True])
def test_cells_without_an_area_are_centroid_points(tmp_path: Path, cells_as_circles: bool) -> None:
    sdata = xenium(_no_area(tmp_path), **OFF, cells_boundaries=False, cells_as_circles=cells_as_circles)
    assert "cell_circles" not in sdata.shapes
    pts = sdata.points["cell_centroids"].compute()
    assert pts["cell_id"].tolist() == _ids(N).tolist()
    assert pts["x"].tolist() == list(np.arange(N, dtype=float)) and pts["y"].tolist() == list(
        -np.arange(N, dtype=float)
    )
    t = sdata.tables["table"]
    assert t.obsm["spatial"].tolist() == pts[["x", "y"]].to_numpy().tolist()
    assert "spatialdata_attrs" not in t.uns  # annotates no element
    assert t.uns["spatialdata_io"]["cell_shape"] == "points: no size stated"
    sdata.write(tmp_path / "s.zarr")


def test_cells_with_an_area_stay_circles(tmp_path: Path) -> None:
    ids = _ids(N)
    sdata = xenium(_bundle(tmp_path, ids, ids), **OFF, cells_boundaries=False, cells_as_circles=True)
    assert "cell_circles" in sdata.shapes and "cell_centroids" not in sdata.points
