"""The matrix and the cells table are joined by cell id, whatever their order (GSE334605), or refused."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from spatialdata import read_zarr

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


# a polygon whose rows lie in two places (GSE334605: the file was written in shuffled chunks)


def _cells(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path / "cell_boundaries.parquet")


def _rewrite(path: Path, rows: list[int]) -> None:
    _cells(path).iloc[rows].reset_index(drop=True).to_parquet(path / "cell_boundaries.parquet")


def _joined(sdata) -> dict:  # type: ignore[type-arg]
    return sdata.tables["table"].uns.get("spatialdata_io", {}).get("split_polygons_joined", {})


# cell i has the rows 4i to 4i + 3; cell 10 is cut after its first, second or third vertex
REST = [r for r in range(4 * N) if r // 4 != 10]
CUTS = {
    "tail at the end": lambda k: [*REST[:40], *range(40, 40 + k), *REST[40:], *range(40 + k, 44)],
    "tail first": lambda k: [*range(40 + k, 44), *REST, *range(40, 40 + k)],
}


@pytest.mark.parametrize("label_id", [True, False])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("cut", CUTS)
def test_a_split_polygon_is_joined(tmp_path: Path, cut: str, k: int, label_id: bool) -> None:
    ids = _ids(N)
    _bundle(tmp_path, ids, ids)
    if not label_id:
        _cells(tmp_path).drop(columns="label_id").to_parquet(tmp_path / "cell_boundaries.parquet")
    whole = xenium(tmp_path, **OFF).shapes["cell_boundaries"]
    _rewrite(tmp_path, CUTS[cut](k))
    sdata = xenium(tmp_path, **OFF)
    got = sdata.shapes["cell_boundaries"]
    assert len(got) == N
    assert got.geometry.loc[ids].geom_equals_exact(whole.geometry.loc[ids], 0).all()
    assert _joined(sdata)["cell_boundaries"] == {"n": 1, "ids": ["11" if label_id else ids[10]], "invalid": []}
    sdata.write(tmp_path / "s.zarr")
    assert (
        read_zarr(tmp_path / "s.zarr")
        .tables["table"]
        .uns["spatialdata_io"]["split_polygons_joined"]["cell_boundaries"]["n"]
        == 1
    )


def test_nothing_is_recorded_for_a_whole_file(tmp_path: Path) -> None:
    ids = _ids(N)
    assert _joined(xenium(_bundle(tmp_path, ids, ids), **OFF)) == {}


def _pieces(a: list[tuple[int, int]], b: list[tuple[int, int]], path: Path) -> None:
    df = _cells(path)
    other = df[df.label_id != 11]
    piece = [
        pd.DataFrame(
            {
                "cell_id": df.cell_id.iat[40],
                "vertex_x": [float(x) for x, _ in p],
                "vertex_y": [float(y) for _, y in p],
                "label_id": 11,
            }
        )
        for p in (a, b)
    ]
    pd.concat([piece[0], other, piece[1]], ignore_index=True).to_parquet(path / "cell_boundaries.parquet")


REFUSED = {
    "both orders close": ([(0, 0), (1, 0), (1, 1)], [(1, 1), (0, 1), (0, 0)]),
    "neither order closes": ([(0, 0), (1, 0)], [(1, 1), (0, 1)]),
    "a ring and an open piece that ends on it": ([(0, 0), (1, 0), (1, 1), (0, 0)], [(5, 0), (5, 5), (0, 0)]),
    "two rings of their own": ([(0, 0), (1, 0), (1, 1), (0, 0)], [(0, 0), (5, 0), (5, 5), (0, 0)]),
}


@pytest.mark.parametrize("case", REFUSED)
def test_pieces_whose_order_is_not_proved_are_refused(tmp_path: Path, case: str) -> None:
    ids = _ids(N)
    _pieces(*REFUSED[case], _bundle(tmp_path, ids, ids))
    with pytest.raises(ValueError, match="contiguous"):
        xenium(tmp_path, **OFF)


def test_three_pieces_are_refused(tmp_path: Path) -> None:
    ids = _ids(N)
    _bundle(tmp_path, ids, ids)
    _rewrite(tmp_path, [40, *REST[:8], 41, *REST[8:], 42, 43])
    with pytest.raises(ValueError, match="contiguous"):
        xenium(tmp_path, **OFF)


def test_an_invalid_ring_is_kept_as_deposited_and_named(tmp_path: Path) -> None:
    ids = _ids(N)
    bow = [(0, 0), (2, 2), (2, 0), (0, 2), (0, 0)]  # crosses itself
    _pieces(bow[:2], bow[2:], _bundle(tmp_path, ids, ids))
    sdata = xenium(tmp_path, **OFF)
    assert list(sdata.shapes["cell_boundaries"].geometry.loc[ids[10]].exterior.coords) == bow
    assert _joined(sdata)["cell_boundaries"] == {"n": 1, "ids": ["11"], "invalid": ["11"]}


def test_boundaries_keep_cell_ids_when_the_xoa_version_is_unparsed(tmp_path: Path) -> None:
    """GSM9945420 (sddb_fpkou2xyxf): cells.zarr.zip present, experiment.xenium without a parsable version."""
    ids = _ids(N)
    _bundle(tmp_path, ids, ids)
    spec = json.loads((tmp_path / "experiment.xenium").read_text())
    (tmp_path / "experiment.xenium").write_text(json.dumps(spec | {"analysis_sw_version": "unknown"}))
    store = zarr.storage.ZipStore(tmp_path / "cells.zarr.zip", mode="w")
    zarr.open_group(store, mode="w").create_group("polygon_sets")
    store.close()
    got = xenium(tmp_path, **OFF).shapes["cell_boundaries"]
    assert list(got.index) == list(ids)


@pytest.mark.parametrize(
    ("command", "version"),
    [("xeniumranger rename --xenium-bundle x/outs --id y", "1.6.0"), ("xeniumranger resegment --xenium-bundle x", "3.1.1")],
)
def test_a_xenium_ranger_rename_keeps_the_analyzer_version(command: str, version: str) -> None:
    # GSE297945: XOA 1.6.0.8 output renamed by Xenium Ranger 3.1.1 keeps the 1.6 layout (seg_mask_value)
    from spatialdata_io.readers.xenium import _parse_version_of_xenium_analyzer

    specs = {
        "analysis_sw_version": "xenium-1.6.0.8",
        "xenium_ranger": {"command_line": command, "version": "xenium-3.1.1.0"},
    }
    assert str(_parse_version_of_xenium_analyzer(specs)) == version


def test_transcripts_with_a_null_feature_name_keep_every_row(tmp_path: Path) -> None:
    # GSM9638040 (sddb_3qh3t7jdbw): "Categorical categories cannot be null" from a transcript without feature_name
    from spatialdata_io.readers.xenium import _get_points

    pd.DataFrame(
        {
            "feature_name": ["A", None, "B"],
            "x_location": [1.0, 2.0, 3.0],
            "y_location": [1.0, 2.0, 3.0],
            "z_location": [0.0, 0.0, 0.0],
            "cell_id": ["c1", "c1", "c2"],
        }
    ).to_parquet(tmp_path / "transcripts.parquet")
    pts = _get_points(tmp_path, {"pixel_size": 1.0}).compute()
    assert len(pts) == 3 and pts["feature_name"].isna().sum() == 1
    assert list(pts["feature_name"].cat.categories) == ["A", "B"]
