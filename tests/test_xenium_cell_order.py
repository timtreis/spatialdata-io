"""The matrix and the cells table are joined by cell id, whatever their order (GSE334605), or refused."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from spatialdata_io import xenium
from spatialdata_io.readers.xenium import cell_id_str_from_prefix_suffix_uint32

N = 5000
OFF = dict.fromkeys(("nucleus_boundaries", "nucleus_labels", "cells_labels", "transcripts"), False)
OFF |= dict.fromkeys(("morphology_mip", "morphology_focus", "aligned_images"), False)


def _ids(n: int) -> np.ndarray:
    return cell_id_str_from_prefix_suffix_uint32(np.arange(1, n + 1, dtype=np.uint32), np.ones(n, dtype=np.uint32))


def _bundle(path: Path, cells: np.ndarray, barcodes: np.ndarray) -> Path:
    """Cell ``i`` (of ``_ids``) has the counts (i, 2i), the centroid (i, -i) and the area i + 1, in any row order."""
    number = {c: i for i, c in enumerate(_ids(N + 10))}
    json.dump(
        {"pixel_size": 1.0, "analysis_sw_version": "xenium-2.0.0", "region_name": "r"},
        (path / "experiment.xenium").open("w"),
    )
    k = np.array([number[c] for c in cells], dtype=float)
    pd.DataFrame({"cell_id": cells, "x_centroid": k, "y_centroid": -k, "cell_area": k + 1}).to_parquet(
        path / "cells.parquet"
    )
    rows = [(c, number[c] + dx, number[c] + dy) for c in _ids(N) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 0))]
    box = pd.DataFrame(rows, columns=["cell_id", "vertex_x", "vertex_y"])
    box["label_id"] = box["cell_id"].map(number) + 1
    box.to_parquet(path / "cell_boundaries.parquet")
    k = np.array([number[c] for c in barcodes])
    m = sp.csc_matrix(np.vstack([k, 2 * k]))
    with h5py.File(path / "cell_feature_matrix.h5", "w") as f:
        g = f.create_group("matrix")
        for name in ("data", "indices", "indptr"):
            g[name] = getattr(m, name)
        g["shape"], g["barcodes"] = np.array(m.shape), np.array(barcodes, dtype="S")
        names = {
            "id": [b"E1", b"E2"],
            "name": [b"A", b"B"],
            "feature_type": [b"Gene Expression"] * 2,
            "genome": [b"x"] * 2,
        }
        for name, v in names.items():
            g[f"features/{name}"] = np.array(v)
    return path


def _swap(ids: np.ndarray, i: int, j: int) -> np.ndarray:
    out = ids.copy()
    out[[i, j]] = out[[j, i]]
    return out


ORDERS = {
    "same": lambda ids: ids,
    "reversed": lambda ids: ids[::-1],
    "shuffled": lambda ids: np.random.default_rng(1).permutation(ids),
    "two swapped": lambda ids: _swap(ids, 3, 4),  # a sample of 1,000 rows misses it
}


@pytest.mark.parametrize("order", ORDERS)
def test_every_value_belongs_to_its_cell(tmp_path: Path, order: str) -> None:
    ids = _ids(N)
    sdata = xenium(_bundle(tmp_path, ORDERS[order](ids), ids), **OFF)
    table = sdata.tables["table"]
    k = np.arange(N)
    assert table.obs["cell_id"].tolist() == ids.tolist()  # the matrix order is kept
    assert np.array_equal(table.X.toarray(), np.c_[k, 2 * k])
    assert np.array_equal(table.obsm["spatial"], np.c_[k, -k])
    assert np.array_equal(table.obs["cell_area"], k + 1)
    circles = xenium(tmp_path, cells_as_circles=True, **OFF).shapes["cell_circles"]
    assert np.array_equal(circles.loc[ids].geometry.x, k)
    assert np.allclose(circles.loc[ids]["radius"], np.sqrt((k + 1) / np.pi))
    polygons = sdata.shapes["cell_boundaries"]
    assert np.array_equal(polygons.loc[ids].geometry.bounds["minx"], k)
    assert bool(table.uns.get("spatialdata_io", {}).get("cells_reordered_by_id")) is (order != "same")


def _bad(case: str) -> tuple[np.ndarray, np.ndarray]:
    ids, more = _ids(N), _ids(N + 10)
    other = ids.copy()
    other[7] = more[N + 3]
    return {
        "one other id": (other, ids),
        "one cell more": (more[: N + 1], ids),
        "one cell less": (ids[:-1], ids),
        "a repeated id": (np.r_[ids[:-1], ids[:1]], np.r_[ids[:-1], ids[:1]]),
        "a repeated id, other order": (np.r_[ids[:1], ids[:-1]], np.r_[ids[:-1], ids[:1]]),
    }[case]


@pytest.mark.parametrize(
    "case", ["one other id", "one cell more", "one cell less", "a repeated id", "a repeated id, other order"]
)
def test_cells_that_are_not_the_matrix_cells_are_refused(tmp_path: Path, case: str) -> None:
    with pytest.raises(ValueError, match="cell_id"):
        xenium(_bundle(tmp_path, *_bad(case)), **OFF)


@pytest.mark.parametrize("case", ["same", "two swapped", "reversed", "other cells"])
def test_the_cell_summary_is_joined_by_id(tmp_path: Path, case: str) -> None:
    from spatialdata_io.readers.xenium import _get_tables_and_circles, _read_cell_metadata

    ids = _ids(N)
    rows = _ids(N + 10)[10:] if case == "other cells" else ORDERS[case](ids)
    number = {c: i for i, c in enumerate(_ids(N + 10))}

    class Zarr:
        def get_cell_metadata(self, path: Path) -> pd.DataFrame:
            return _read_cell_metadata(path)

        def get_cell_summary(self) -> pd.DataFrame:
            k = [number[c] for c in rows]
            return pd.DataFrame({"cell_id": rows, "z_level": k, "nucleus_count": [2 * i for i in k]})

    specs = {"region": "cell_circles", "pixel_size": 1.0}
    if case == "other cells":
        with pytest.raises(ValueError, match="cell_summary"):
            _get_tables_and_circles(_bundle(tmp_path, ids, ids), specs, Zarr())  # type: ignore[arg-type]
        return
    table, _ = _get_tables_and_circles(_bundle(tmp_path, ids, ids), specs, Zarr())  # type: ignore[arg-type]
    assert table.obs["z_level"].tolist() == list(range(N))
    assert table.obs["nucleus_count"].tolist() == list(range(0, 2 * N, 2))
