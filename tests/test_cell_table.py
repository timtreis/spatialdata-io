from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from spatialdata import SpatialData, join_spatialelement_table
from spatialdata._logging import logger
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io import cell_table
from spatialdata_io.readers.cell_table import _build

HEADER = ",fov,volume,center_x,center_y,min_x,GeneA,GeneB,Blank-1"
ROWS = [
    "c1,0,523.6,10.5,20.5,9,1,2,0",
    "c2,0,904.8,30.0,40.0,29,3,0,1",
    "c3,1,113.1,50.25,60.75,49,0,5,2",
]


def _write(path: Path, rows: list[str] = ROWS, header: str = HEADER, junk: bool = False) -> Path:
    lines = ([] if not junk else ["junk title"]) + [header, *rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def _dense(X: Any) -> np.ndarray:
    return sp.csr_matrix(X).toarray()


@pytest.fixture
def csv(tmp_path: Path) -> Path:
    return _write(tmp_path / "counts.csv")


def test_wide_csv_basic(csv: Path) -> None:
    sdata = cell_table(csv, unit="um")
    uns = sdata["table"].uns["spatialdata_io"]
    assert (uns["observation_unit"], uns["unit_size_um"]) == ("cell", None)
    table = sdata.tables["table"]
    assert table.shape == (3, 3)
    assert list(table.var_names) == ["GeneA", "GeneB", "Blank-1"]
    assert list(table.var["feature_types"]) == ["Gene Expression", "Gene Expression", "Blank Codeword"]
    assert table.X.toarray().tolist() == [[1, 2, 0], [3, 0, 1], [0, 5, 2]]
    assert table.var["feature_types"].tolist().count("Blank Codeword") == 1
    assert "cells" in sdata.shapes
    assert isinstance(get_transformation(sdata["cells"], "global"), Identity)
    assert list(table.obs.index) == ["c1", "c2", "c3"]
    assert list(table.obs["cell_id"]) == [0, 1, 2]
    assert list(sdata["cells"].index) == [0, 1, 2]
    assert set(table.obs["region"]) == {"cells"}


def test_unit_unknown_keeps_native_coordinates(csv: Path) -> None:
    # Tim 2026-12-13: no stated unit and no decisive scale check -> native coordinates, no µm, flagged
    sdata = cell_table(csv, unit="unknown")
    assert isinstance(get_transformation(sdata["cells"], "global"), Identity)
    assert list(sdata["cells"].geometry.x) == [10.5, 30.0, 50.25]
    uns = sdata.tables["table"].uns["spatialdata_io"]
    assert uns["coordinates"]["unit"] == "unknown" and uns["radius"]["source"] == "derived:half_median_nearest_neighbour"
    with pytest.raises(ValueError, match="takes no pixel_size"):
        cell_table(csv, unit="unknown", pixel_size=0.1)


def test_unit_mm_scale(csv: Path) -> None:
    sdata = cell_table(csv, unit="mm")
    tf = get_transformation(sdata["cells"], "global")
    assert isinstance(tf, Scale)
    assert list(tf.scale) == [1000, 1000]
    assert list(sdata["cells"].geometry.x) == [10.5, 30.0, 50.25]

    sdata = cell_table(csv, unit="px", pixel_size=0.108)
    tf = get_transformation(sdata["cells"], "global")
    assert isinstance(tf, Scale)
    assert list(tf.scale) == [0.108, 0.108]
    assert list(sdata["cells"].geometry.x) == [10.5, 30.0, 50.25]


def test_unit_required(csv: Path) -> None:
    with pytest.raises(TypeError):
        cell_table(csv)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="pixel_size"):
        cell_table(csv, unit="px")
    with pytest.raises(ValueError, match="inch"):
        cell_table(csv, unit="inch")  # type: ignore[arg-type]


def test_feature_types_split_columns_of_another_unit(tmp_path: Path) -> None:
    # zenodo:4953173: sequential-FISH intensities (fluorescence per µm³) in the same matrix as the MERFISH genes
    units = {"Gene Expression": "counts", "Blank Codeword": "counts", "Fluorescence": "fluorescence per µm³"}
    sdata = cell_table(
        _write(tmp_path / "f.csv"), unit="um", feature_types={"GeneB": "Fluorescence"}, feature_units=units
    )
    main, fl = sdata.tables["table"], sdata.tables["table_fluorescence"]
    assert list(main.var_names) == ["GeneA", "Blank-1"] and list(fl.var_names) == ["GeneB"]
    assert fl.X.toarray().ravel().tolist() == [2, 0, 5] and fl.var["unit"].tolist() == ["fluorescence per µm³"]
    assert "split by unit" in fl.uns["spatialdata_io"]["feature_split"]
    with pytest.raises(ValueError, match="does not have"):
        cell_table(_write(tmp_path / "f.csv"), unit="um", feature_types={"Fos": "Fluorescence"})
    with pytest.raises(ValueError, match="no unit"):
        cell_table(_write(tmp_path / "f.csv"), unit="um", feature_types={"GeneB": "Fluorescence"}, feature_units={})


def test_feature_types_keep_missing_values_of_typed_columns(tmp_path: Path) -> None:
    # zenodo:4953173: Fos is empty for the naive animals (not measured); a missing gene count still raises
    rows = [r.rsplit(",", 2)[0] + ",," + r.rsplit(",", 1)[1] if i == 0 else r for i, r in enumerate(ROWS)]
    sdata = cell_table(
        _write(tmp_path / "f.csv", rows), unit="um", keep_noninteger=True, feature_types={"GeneB": "Fluorescence"}
    )
    assert np.isnan(sdata.tables["table_fluorescence"].X.toarray()[0, 0])
    with pytest.raises(ValueError, match="missing values"):
        cell_table(_write(tmp_path / "f.csv", rows), unit="um", keep_noninteger=True)


def test_normalized_counts_rejected(tmp_path: Path) -> None:
    rows = [ROWS[0].replace(",1,2,0", ",0.5,2,0"), *ROWS[1:]]
    with pytest.raises(ValueError, match="non-integer"):
        cell_table(_write(tmp_path / "n.csv", rows), unit="um")


def test_keep_noninteger(tmp_path: Path) -> None:
    rows = [ROWS[0].replace(",1,2,0", ",0.5,2.25,0"), *ROWS[1:]]
    sdata = cell_table(_write(tmp_path / "n.csv", rows), unit="um", keep_noninteger=True)
    table = sdata.tables["table"]
    assert table.X.dtype == np.float32
    assert table.X.toarray().tolist() == [[0.5, 2.25, 0], [3, 0, 1], [0, 5, 2]]
    uns = table.uns["spatialdata_io"]
    assert (uns["x_dtype"], uns["integer_counts"]) == ("float32", False)


@pytest.mark.parametrize("value", ["-0.5", "nan", "inf"])
def test_keep_noninteger_rejects_negative_nan_inf(tmp_path: Path, value: str) -> None:
    X = pd.DataFrame([[0.5, float(value), 0.0]], columns=["GeneA", "GeneB", "GeneC"])
    obs = pd.DataFrame({"center_x": [1.0], "center_y": [2.0]}, index=["c1"])
    with pytest.raises(ValueError, match="negative, NaN or infinite"):
        _build(
            X,
            X.columns,
            obs,
            unit="um",
            pixel_size=None,
            x="center_x",
            y="center_y",
            split_by=None,
            cell_radius=None,
            n_coordinates_unmatched=0,
            keep_noninteger=True,
        )
    if value != "nan":  # a wide CSV refuses missing values before the matrix check
        rows = [ROWS[0].replace(",1,2,0", f",0.5,{value},0"), *ROWS[1:]]
        with pytest.raises(ValueError, match="negative, NaN or infinite"):
            cell_table(_write(tmp_path / "n.csv", rows), unit="um", keep_noninteger=True)


def test_keep_noninteger_integer_counts_unchanged(csv: Path) -> None:
    table = cell_table(csv, unit="um", keep_noninteger=True).tables["table"]
    assert table.X.dtype == np.int32
    assert table.X.toarray().tolist() == [[1, 2, 0], [3, 0, 1], [0, 5, 2]]
    uns = table.uns["spatialdata_io"]
    assert (uns["x_dtype"], uns["integer_counts"]) == ("int32", True)


def test_integral_floats_accepted(tmp_path: Path) -> None:
    rows = [r.replace(",1,2,0", ",3.0,2.0,0") for r in ROWS[:1]] + ROWS[1:]
    sdata = cell_table(_write(tmp_path / "f.csv", rows), unit="um")
    assert sdata.tables["table"].X[0, 0] == 3


def test_missing_xy_rejected(csv: Path) -> None:
    with pytest.raises(ValueError, match="nope"):
        cell_table(csv, unit="um", x="nope")


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    rows = [ROWS[0], ROWS[0], ROWS[2]]
    with pytest.raises(ValueError, match="duplicate"):
        cell_table(_write(tmp_path / "d.csv", rows), unit="um")


def test_radius_sources(csv: Path) -> None:
    sdata = cell_table(csv, unit="um")
    radius = sdata.tables["table"].uns["spatialdata_io"]["radius"]
    assert radius["source"] == "derived:volume"
    per_cell = sdata["cells"]["radius"].to_numpy()
    assert np.all(per_cell > 0)
    assert np.allclose(per_cell[0], (3 * 523.6 / (4 * np.pi)) ** (1 / 3))
    assert np.allclose(
        [radius["median"], radius["min"], radius["max"]], [np.median(per_cell), per_cell.min(), per_cell.max()]
    )

    sdata = cell_table(csv, unit="um", cell_radius=7.0)
    assert sdata.tables["table"].uns["spatialdata_io"]["radius"] == {
        "source": "stated",
        "median": 7.0,
        "min": 7.0,
        "max": 7.0,
    }

    sdata = cell_table(csv, unit="mm")
    assert sdata.tables["table"].uns["spatialdata_io"]["radius"] == {
        "source": "default",
        "median": 5.0,
        "min": 5.0,
        "max": 5.0,
    }
    assert np.allclose(sdata["cells"]["radius"].to_numpy(), 5.0 / 1000)


def test_radius_summary_keys_and_values(csv: Path) -> None:
    sdata = cell_table(csv, unit="um")
    radius = sdata.tables["table"].uns["spatialdata_io"]["radius"]
    assert set(radius) == {"source", "median", "min", "max"}
    assert all(type(radius[k]) is float for k in ("median", "min", "max"))
    expected = np.cbrt(3 * np.array([523.6, 904.8, 113.1]) / (4 * np.pi))
    assert radius["median"] == pytest.approx(np.median(expected))
    assert radius["min"] == pytest.approx(expected.min())
    assert radius["max"] == pytest.approx(expected.max())
    assert sdata["cells"]["radius"].nunique() == 3  # shapes keep the per-cell radius
    assert np.allclose(np.sort(sdata["cells"]["radius"].to_numpy()), np.sort(expected))


def test_x_integer_dtype(csv: Path, tmp_path: Path) -> None:
    sdata = cell_table(csv, unit="um")
    table = sdata.tables["table"]
    assert table.X.dtype == np.int32
    assert table.uns["spatialdata_io"]["x_dtype"] == "int32"
    sdata.write(tmp_path / "out.zarr")
    back = SpatialData.read(tmp_path / "out.zarr").tables["table"]
    assert back.X.dtype == np.int32
    assert back.uns["spatialdata_io"]["x_dtype"] == "int32"


def test_x_int64_when_values_exceed_int32(tmp_path: Path) -> None:
    rows = [ROWS[0].replace(",1,2,0", f",{2**31},2,0"), *ROWS[1:]]
    table = cell_table(_write(tmp_path / "big.csv", rows), unit="um").tables["table"]
    assert table.X.dtype == np.int64
    assert table.uns["spatialdata_io"]["x_dtype"] == "int64"
    assert table.X.max() == 2**31


def test_radius_from_area(tmp_path: Path) -> None:
    rows = [r.replace(",523.6,", ",78.5398,", 1) for r in ROWS[:1]] + ROWS[1:]
    header = HEADER.replace("volume", "area")
    sdata = cell_table(
        _write(tmp_path / "a.csv", rows, header), unit="um", metadata_columns=["area", "center_x", "center_y"]
    )
    radius = sdata.tables["table"].uns["spatialdata_io"]["radius"]
    assert radius["source"] == "derived:area"
    assert np.isclose(sdata["cells"]["radius"].to_numpy()[0], 5.0, atol=1e-3)
    assert np.isclose(radius["min"], 5.0, atol=1e-3)


def test_radius_from_area_column(tmp_path: Path) -> None:
    # CosMx-style: px coordinates, area in px^2 under its own name; radius = sqrt(A / pi) px = 10 px = 5 um
    rows = [r.replace(",523.6,", ",314.159265,", 1) for r in ROWS[:1]] + ROWS[1:]
    path = _write(tmp_path / "a.csv", rows, HEADER.replace("volume", "Area"))
    kw = {"unit": "px", "pixel_size": 0.5, "metadata_columns": ["Area", "center_x", "center_y"]}
    sdata = cell_table(path, area_column="Area", **kw)
    radius = sdata.tables["table"].uns["spatialdata_io"]["radius"]
    assert radius["source"] == "derived:Area"
    assert np.isclose(sdata["cells"]["radius"].to_numpy()[0], 10.0)
    assert np.isclose(radius["min"], 0.5 * np.sqrt(113.1 / np.pi))  # c3, in um
    with pytest.raises(ValueError, match="not both"):
        cell_table(path, area_column="Area", cell_radius=3.0, **kw)
    with pytest.raises(ValueError, match="Missing"):
        cell_table(path, area_column="Area.um2", **kw)


def test_cell_without_area_keeps_its_row_but_gets_no_circle(tmp_path: Path) -> None:
    # GSE227044 Baysor: cells of 1-3 transcripts have no area; their rows stay, no size is guessed for them
    path = _write(tmp_path / "a.csv", ROWS, HEADER.replace("volume", "Area"))
    df = pd.read_csv(path)
    df.loc[1, "Area"] = np.nan
    df.to_csv(path, index=False)
    kw = {"unit": "px", "pixel_size": 0.5, "metadata_columns": ["Area", "center_x", "center_y"]}
    sdata = cell_table(path, area_column="Area", **kw)
    table = sdata.tables["table"]
    assert table.n_obs == len(ROWS) and len(sdata["cells"]) == len(ROWS) - 1
    assert table.obs["cell_id"].iloc[1] not in set(sdata["cells"].index)
    assert table.uns["spatialdata_io"]["radius"]["rows_without_shape"] == 1
    df["Area"] = np.nan
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="no cell radius"):
        cell_table(path, area_column="Area", **kw)


def test_uns_metadata(csv: Path) -> None:
    uns = cell_table(csv, unit="px", pixel_size=0.108).tables["table"].uns["spatialdata_io"]
    assert uns["reader"] == "cell_table"
    assert uns["coordinates"] == {"x": "center_x", "y": "center_y", "unit": "px", "pixel_size": 0.108}
    assert uns["radius"]["source"] == "default"
    assert uns["n_coordinates_unmatched"] == 0


def test_skiprows(tmp_path: Path, csv: Path) -> None:
    junk = _write(tmp_path / "junk.csv", junk=True)
    a = cell_table(csv, unit="um").tables["table"]
    b = cell_table(junk, unit="um", skiprows=1).tables["table"]
    assert a.shape == b.shape
    assert list(a.obs.index) == list(b.obs.index)
    assert np.array_equal(_dense(a.X), _dense(b.X))


def test_metadata_columns_override(csv: Path) -> None:
    default = cell_table(csv, unit="um").tables["table"]
    assert "min_x" in default.obs.columns
    sdata = cell_table(csv, unit="um", metadata_columns=["fov", "volume", "center_x", "center_y"])
    table = sdata.tables["table"]
    assert "min_x" not in table.obs.columns
    assert "min_x" in table.var_names


SPLIT_HEADER = "id,sample,volume,center_x,center_y,GeneA,GeneB"


def _split_csv(tmp_path: Path, samples: list[str], ids: list[str] | None = None) -> Path:
    ids = ids or [f"c{i}" for i in range(len(samples))]
    rows = [f"{i},{s},{100.0 + k},{k}.5,{k}.25,{k},1" for k, (i, s) in enumerate(zip(ids, samples, strict=True))]
    return _write(tmp_path / "split.csv", rows, SPLIT_HEADER)


def test_split_by(tmp_path: Path) -> None:
    sdata = cell_table(_split_csv(tmp_path, ["a", "b", "a", "b", "b"]), unit="um", split_by="sample")
    assert set(sdata.shapes) == {"cells_a", "cells_b"}
    assert list(sdata.tables) == ["table"]
    table = sdata["table"]
    assert set(table.obs["region"].cat.categories) == {"cells_a", "cells_b"}
    attrs = table.uns["spatialdata_attrs"]
    assert set(attrs["region"]) == {"cells_a", "cells_b"}
    assert (len(sdata["cells_a"]), len(sdata["cells_b"])) == (2, 3)
    for name in sdata.shapes:
        ids = table.obs.loc[table.obs["region"] == name, "cell_id"]
        assert sorted(ids) == sorted(sdata[name].index)
    # per-cell radius stays aligned with the cell it came from
    summary = table.uns["spatialdata_io"]["radius"]
    all_r = np.concatenate([sdata[n]["radius"].to_numpy() for n in sdata.shapes])
    assert all_r.shape == (5,)
    assert np.allclose(
        [summary["median"], summary["min"], summary["max"]], [np.median(all_r), all_r.min(), all_r.max()]
    )
    assert np.allclose(
        sdata["cells_b"]["radius"].to_numpy(), np.cbrt(3 * np.array([101.0, 103.0, 104.0]) / (4 * np.pi))
    )


def test_split_sanitizes_names(tmp_path: Path) -> None:
    sdata = cell_table(_split_csv(tmp_path, ["slice 1", "x/y", "slice 1"]), unit="um", split_by="sample")
    assert set(sdata.shapes) == {"cells_slice_1", "cells_x_y"}
    sdata.write(tmp_path / "out.zarr")
    back = SpatialData.read(tmp_path / "out.zarr")
    assert set(back["table"].obs["region"].cat.categories) == {"cells_slice_1", "cells_x_y"}


def test_split_name_collision_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="same element name"):
        cell_table(_split_csv(tmp_path, ["a b", "a_b"]), unit="um", split_by="sample")


@pytest.mark.parametrize("values", [["A", "a"], ["S1", "s1"]])
def test_split_case_collision_rejected(tmp_path: Path, values: list[str]) -> None:
    with pytest.raises(ValueError, match="same element name") as e:
        cell_table(_split_csv(tmp_path, values), unit="um", split_by="sample")
    assert values[0] in str(e.value)
    assert values[1] in str(e.value)


def test_split_prefix_collision_rejected(tmp_path: Path) -> None:
    # "b_x" in split "a" and "x" in split "a_b" both become "a_b_x"; "x" repeats, so prefixing kicks in
    rows = ["b_x,a,1,1,1,1,1", "x,a_b,1,2,2,1,1", "x,a,1,3,3,1,1"]
    with pytest.raises(ValueError, match="not unique after prefixing"):
        cell_table(_write(tmp_path / "q.csv", rows, SPLIT_HEADER), unit="um", split_by="sample")


def test_split_by_roundtrip_join(tmp_path: Path) -> None:
    sdata = cell_table(_split_csv(tmp_path, ["a", "b", "a", "b", "b"]), unit="um", split_by="sample")
    sdata.write(tmp_path / "out.zarr")
    back = SpatialData.read(tmp_path / "out.zarr")
    table = back["table"]
    for name in ("cells_a", "cells_b"):
        expected = table.obs.loc[table.obs["region"] == name, "cell_id"]
        assert sorted(back[name].index) == sorted(expected)
        _, joined = join_spatialelement_table(back, name, table_name="table", how="inner")
        assert joined.n_obs == len(expected)
        assert sorted(joined.obs["cell_id"]) == sorted(expected)


def test_split_by_in_coordinates_file(tmp_path: Path) -> None:
    counts, coords, _ = _split_files(tmp_path, n=6)
    df = pd.read_csv(coords, sep="\t")
    df["sample"] = ["s 1" if int(c[1:]) % 2 else "s2" for c in df["cells"]]
    df.to_csv(coords, sep="\t", index=False)
    sdata = cell_table(counts, coords, unit="um", x="X", y="Y", split_by="sample")
    assert set(sdata.shapes) == {"cells_s_1", "cells_s2"}
    assert sdata["table"].n_obs == 6
    assert len(sdata["cells_s_1"]) == 3


def test_split_by_missing_column(csv: Path) -> None:
    with pytest.raises(ValueError, match="nope"):
        cell_table(csv, unit="um", split_by="nope")


def test_duplicate_ids_across_splits_allowed(tmp_path: Path) -> None:
    sdata = cell_table(_split_csv(tmp_path, ["a", "b"], ids=["c1", "c1"]), unit="um", split_by="sample")
    table = sdata["table"]
    assert table.obs.index.is_unique
    assert table.n_obs == 2
    assert set(table.obs.index) == {"a_c1", "b_c1"}


def test_duplicate_ids_within_split_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        cell_table(_split_csv(tmp_path, ["a", "a"], ids=["c1", "c1"]), unit="um", split_by="sample")


def test_split_by_missing_values_rejected(tmp_path: Path) -> None:
    f = _write(tmp_path / "s.csv", ["c1,a,1,1,1,1,1", "c2,,1,2,2,1,1"], SPLIT_HEADER)
    with pytest.raises(ValueError, match="missing"):
        cell_table(f, unit="um", split_by="sample")


def test_split_by_h5ad(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obsm={"spatial": np.array([[1.0, 3.0], [2.0, 4.0]])})
    adata = ad.read_h5ad(f)
    adata.obs["batch"] = ["p", "q"]
    adata.write_h5ad(f)
    sdata = cell_table(f, unit="um", split_by="batch")
    assert set(sdata.shapes) == {"cells_p", "cells_q"}


def test_roundtrip(csv: Path, tmp_path: Path) -> None:
    sdata = cell_table(csv, unit="um")
    p = tmp_path / "out.zarr"
    sdata.write(p)
    back = SpatialData.read(p)
    assert back.tables["table"].shape == (3, 3)
    assert back.tables["table"].uns["spatialdata_io"]["coordinates"]["unit"] == "um"


def test_build_sparse() -> None:
    obs = pd.DataFrame({"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]}, index=["a", "b"])
    X = sp.csr_matrix(np.array([[1, 0, 2], [0, 3, 0]]))
    sdata = _build(
        X,
        pd.Index(["G1", "G2", "BLANK_1"]),
        obs,
        unit="um",
        pixel_size=None,
        x="center_x",
        y="center_y",
        split_by=None,
        cell_radius=None,
        n_coordinates_unmatched=0,
    )
    table = sdata.tables["table"]
    assert table.shape == (2, 3)
    assert table.var["feature_types"].tolist().count("Blank Codeword") == 1
    assert sp.issparse(table.X)


GENES = ["GeneA", "GeneB", "Blank-1"]


def _split_files(
    tmp_path: Path,
    n: int = 20,
    extra: int = 0,
    *,
    genes_as_rows: bool = True,
    sep: str = "\t",
    ids: list[str] | None = None,
) -> tuple[Path, Path, np.ndarray]:
    ids = ids or [f"c{i}" for i in range(n)]
    rng = np.random.default_rng(0)
    mat = rng.integers(0, 5, size=(n, len(GENES)))
    df = pd.DataFrame(mat, index=ids, columns=GENES)
    if genes_as_rows:
        df = df.T
    counts = tmp_path / "count.tsv"
    df.to_csv(counts, sep=sep, index_label="gene" if genes_as_rows else "cells")
    coord_ids = ids + [f"extra{i}" for i in range(extra)]
    coords = pd.DataFrame({"cells": coord_ids, "X": np.arange(len(coord_ids), dtype=float), "Y": 2.0, "area": 10.0})
    cpath = tmp_path / "coordinates.tsv"
    coords.sample(frac=1, random_state=1).to_csv(cpath, sep="\t", index=False)
    return counts, cpath, mat


def test_split_genes_by_cells(tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path)
    table = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    assert table.shape == (20, 3)
    assert table.var["feature_types"].tolist().count("Blank Codeword") == 1
    np.testing.assert_array_equal(_dense(table.X), mat)
    assert list(table.obs["X"]) == list(np.arange(20.0))


def test_split_cells_by_genes(tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path, genes_as_rows=False)
    table = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    np.testing.assert_array_equal(_dense(table.X), mat)


def test_explicit_orientation_wins(tmp_path: Path) -> None:
    counts, coords, _ = _split_files(tmp_path)
    with pytest.raises(ValueError, match="have no coordinates"):
        cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells", genes_as_rows=False)


def test_ambiguous_orientation_rejected(tmp_path: Path) -> None:
    counts, coords, _ = _split_files(tmp_path)
    coords.write_text("cells\tX\tY\nzzz\t1\t2\n")
    with pytest.raises(ValueError, match="genes_as_rows"):
        cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")


def test_mtx_triplet(tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path)
    mtx = tmp_path / "exp.mtx.gz"
    with gzip.open(mtx, "wb") as f:
        scipy.io.mmwrite(f, sp.coo_matrix(mat.T))  # type: ignore[arg-type]  # genes x cells
    for name, labels in (("feats.txt.gz", GENES), ("obs.txt.gz", [f"c{i}" for i in range(20)])):
        with gzip.open(tmp_path / name, "wt") as f:
            f.write("\n".join(labels) + "\n")
    table = cell_table(mtx, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    assert sp.issparse(table.X)
    assert table.shape == (20, 3)
    np.testing.assert_array_equal(table.X.toarray(), mat)  # type: ignore[attr-defined]
    assert table.var["feature_types"].tolist().count("Blank Codeword") == 1


def test_mtx_missing_siblings(tmp_path: Path) -> None:
    _, coords, mat = _split_files(tmp_path)
    mtx = tmp_path / "lonely.mtx"
    scipy.io.mmwrite(str(mtx), sp.coo_matrix(mat))
    with pytest.raises(ValueError, match="features"):
        cell_table(mtx, coords, unit="um", x="X", y="Y", cell_id="cells")


def test_gzip_tsv_counts(tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path)
    gz = tmp_path / "count.tsv.gz"
    with gzip.open(gz, "wb") as f:
        f.write(counts.read_bytes())
    table = cell_table(gz, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    np.testing.assert_array_equal(_dense(table.X), mat)


def test_join_numeric_vs_string_ids(tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path, ids=[str(i) for i in range(20)])
    table = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    assert list(table.obs.index) == [str(i) for i in range(20)]
    np.testing.assert_array_equal(_dense(table.X), mat)


def test_unnamed_index_column(tmp_path: Path) -> None:
    counts, _, _ = _split_files(tmp_path)
    cpath = tmp_path / "centroids.csv"
    lines = [",cell,x,y"] + [f"{i},c{i},{i}.5,1.5" for i in range(20)]
    cpath.write_text("\n".join(lines) + "\n")
    table = cell_table(counts, cpath, unit="um", x="x", y="y", cell_id="cell").tables["table"]
    assert table.shape == (20, 3)
    assert not any(c.startswith("Unnamed") for c in table.obs.columns)


def test_counts_cell_without_coords_rejected(tmp_path: Path) -> None:
    counts, coords, _ = _split_files(tmp_path)
    lines = coords.read_text().splitlines()
    coords.write_text("\n".join(lines[:-8]) + "\n")  # drop 8 rows
    with pytest.raises(ValueError, match=r"8 cells.*\['c") as exc:
        cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")
    assert exc.value.args[0].count("'c") <= 5


def test_extra_coord_rows_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logger, "propagate", True)
    counts, coords, _ = _split_files(tmp_path, extra=1)
    with caplog.at_level(logging.WARNING):
        sdata = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")
    assert sdata.tables["table"].uns["spatialdata_io"]["n_coordinates_unmatched"] == 1
    assert sdata.tables["table"].shape[0] == 20
    assert "Dropped" not in caplog.text

    counts, coords, _ = _split_files(tmp_path, extra=5)
    with caplog.at_level(logging.WARNING):
        sdata = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")
    assert sdata.tables["table"].uns["spatialdata_io"]["n_coordinates_unmatched"] == 5
    assert "Dropped 5 of 25" in caplog.text


def test_coord_metadata_into_obs(tmp_path: Path) -> None:
    counts, coords, _ = _split_files(tmp_path)
    sdata = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")
    assert "area" in sdata.tables["table"].obs.columns
    assert sdata.tables["table"].uns["spatialdata_io"]["radius"]["source"] == "derived:area"


def test_leading_zero_ids(tmp_path: Path) -> None:
    ids = ["007", "008", "010"]
    n = len(ids)
    counts = tmp_path / "count.tsv"
    counts.write_text(
        "gene\t" + "\t".join(ids) + "\nGeneA\t" + "\t".join(["1"] * n) + "\nGeneB\t" + "\t".join(["2"] * n) + "\n"
    )
    coords = tmp_path / "coordinates.tsv"
    coords.write_text("cells\tX\tY\n" + "\n".join(f"{i}\t{k}\t1" for k, i in enumerate(ids)) + "\n")
    table = cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells").tables["table"]
    assert list(table.obs.index) == ids
    assert list(table.obs["X"]) == list(range(n))


def test_large_integer_ids(tmp_path: Path) -> None:
    ids = ["123456789012345678", "123456789012345679"]
    counts = tmp_path / "count.csv"
    counts.write_text("," + ",".join(["GeneA", "GeneB"]) + "\n" + "\n".join(f"{i},1,2" for i in ids) + "\n")
    coords = tmp_path / "coordinates.csv"
    coords.write_text("cell,x,y\n" + "\n".join(f"{i},{k},1" for k, i in enumerate(ids)) + "\n,5,5\n")
    table = cell_table(counts, coords, unit="um", x="x", y="y", cell_id="cell").tables["table"]
    assert list(table.obs.index) == ids


def test_unnamed_index_column_default(tmp_path: Path) -> None:
    counts, _, _ = _split_files(tmp_path)
    cpath = tmp_path / "centroids.csv"
    cpath.write_text("\n".join([",cell,x,y"] + [f"{i},c{i},{i}.5,1.5" for i in range(20)]) + "\n")
    table = cell_table(counts, cpath, unit="um", x="x", y="y").tables["table"]
    assert table.shape == (20, 3)
    assert list(table.obs.index)[:2] == ["c0", "c1"]
    assert not any(c.startswith("Unnamed") for c in table.obs.columns)


def test_counts_index_leading_zero(tmp_path: Path) -> None:
    counts = tmp_path / "count.csv"
    counts.write_text(",GeneA,GeneB\n007,1,2\n010,3,4\n")
    coords = tmp_path / "coordinates.csv"
    coords.write_text("cell,x,y\n007,1,1\n010,2,2\n")
    table = cell_table(counts, coords, unit="um", x="x", y="y", cell_id="cell").tables["table"]
    assert list(table.obs.index) == ["007", "010"]


def test_wide_csv_leading_zero_ids(tmp_path: Path) -> None:
    path = _write(tmp_path / "wide.csv", ["007,0,523.6,10.5,20.5,9,1,2,0", "010,0,904.8,30.0,40.0,29,3,0,1"])
    table = cell_table(path, unit="um").tables["table"]
    assert list(table.obs.index) == ["007", "010"]


def test_mtx_barcodes_leading_zero(tmp_path: Path) -> None:
    ids = ["007", "010"]
    mtx = tmp_path / "exp.mtx"
    scipy.io.mmwrite(str(mtx), sp.coo_matrix(np.array([[1, 3], [2, 4]])))  # genes x cells
    (tmp_path / "features.tsv").write_text("GeneA\nNA\n")
    (tmp_path / "barcodes.tsv").write_text("\n".join(ids) + "\n")
    coords = tmp_path / "coordinates.csv"
    coords.write_text("cell,x,y\n007,1,1\n010,2,2\n")
    table = cell_table(mtx, coords, unit="um", x="x", y="y", cell_id="cell").tables["table"]
    assert list(table.obs.index) == ids
    assert list(table.var_names) == ["GeneA", "NA"]


def _h5ad(
    path: Path,
    X: np.ndarray | None = None,
    obs_cols: dict[str, Any] | None = None,
    obsm: dict[str, np.ndarray] | None = None,
    layers: dict[str, np.ndarray] | None = None,
    raw: tuple[np.ndarray, list[str]] | None = None,
) -> Path:
    X = np.array([[1, 2, 0], [3, 0, 4]]) if X is None else X
    obs = pd.DataFrame(obs_cols or {}, index=pd.Index(["c1", "c2"]))
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["g1", "g2", "blank-1"]))
    for k, v in (obsm or {}).items():
        adata.obsm[k] = v
    for k, v in (layers or {}).items():
        adata.layers[k] = v
    if raw is not None:
        adata.raw = ad.AnnData(X=raw[0], var=pd.DataFrame(index=raw[1]), obs=obs)
    adata.write_h5ad(path)
    return path


def test_h5ad_obs_coords(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]})
    sdata = cell_table(f, unit="um")
    table = sdata["table"]
    assert list(table.obs.index) == ["c1", "c2"]
    assert all(isinstance(i, str) for i in table.obs.index)
    assert list(table.var_names) == ["g1", "g2", "blank-1"]
    assert table.var["feature_types"].tolist().count("Blank Codeword") == 1
    assert table.uns["spatialdata_io"]["coordinates"]["x"] == "center_x"
    assert sdata["cells"].shape[0] == 2


def test_h5ad_obsm_spatial(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obsm={"spatial": np.array([[1.0, 3.0], [2.0, 4.0]])})
    sdata = cell_table(f, unit="um")
    uns = sdata["table"].uns["spatialdata_io"]["coordinates"]
    assert uns["x"] == "obsm:spatial[0]"
    assert uns["y"] == "obsm:spatial[1]"
    assert list(sdata["cells"].geometry.x) == [1.0, 2.0]
    assert list(sdata["cells"].geometry.y) == [3.0, 4.0]
    np.testing.assert_array_equal(sdata["table"].obsm["spatial"], [[1.0, 3.0], [2.0, 4.0]])
    sdata.write(tmp_path / "out.zarr")
    back = SpatialData.read(tmp_path / "out.zarr")
    assert back["table"].uns["spatialdata_io"]["coordinates"]["x"] == "obsm:spatial[0]"


def test_h5ad_obsm_columns_named(tmp_path: Path) -> None:
    """GSE251926 Open-ST: obsm["spatial"] holds (row, col); x="obsm_spatial_1", y="obsm_spatial_0" names them."""
    f = _h5ad(tmp_path / "a.h5ad", obsm={"spatial": np.array([[1.0, 3.0], [2.0, 4.0]])})
    sdata = cell_table(f, unit="um", x="obsm_spatial_1", y="obsm_spatial_0")
    assert list(sdata["cells"].geometry.x) == [3.0, 4.0]
    assert list(sdata["cells"].geometry.y) == [1.0, 2.0]
    assert sdata["table"].uns["spatialdata_io"]["coordinates"]["x"] == "obsm:spatial[1]"
    with pytest.raises(ValueError, match="no obsm"):
        cell_table(f, unit="um", x="obsm_nope_1", y="obsm_nope_0")


def test_h5ad_obsm_x_spatial(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obsm={"X_spatial": np.array([[1.0, 3.0], [2.0, 4.0]])})
    sdata = cell_table(f, unit="um")
    assert sdata["table"].uns["spatialdata_io"]["coordinates"]["x"] == "obsm:X_spatial[0]"


def test_h5ad_no_coordinates_rejected(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad")
    with pytest.raises(ValueError, match="center_x"):
        cell_table(f, unit="um")


def test_h5ad_lognorm_rejected(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad",
        X=np.array([[0.5, 1.2, 0.0], [1.1, 0.0, 0.3]]),
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
    )
    with pytest.raises(ValueError, match="non-integer"):
        cell_table(f, unit="um")


def test_h5ad_layer_counts(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad",
        X=np.array([[0.5, 1.2, 0.0], [1.1, 0.0, 0.3]]),
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        layers={"counts": np.array([[1, 2, 0], [3, 0, 4]])},
    )
    table = cell_table(f, unit="um", layer="counts")["table"]
    assert table.X.toarray().tolist() == [[1, 2, 0], [3, 0, 4]]


def test_h5ad_layer_named_raw(tmp_path: Path) -> None:
    """GSE251926: integer counts in layers['raw'] and no .raw; "layers/raw" reads the layer, "raw" still means .raw."""
    f = _h5ad(
        tmp_path / "a.h5ad",
        X=np.array([[0.5, 1.2, 0.0], [1.1, 0.0, 0.3]]),
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        layers={"raw": np.array([[1, 2, 0], [3, 0, 4]])},
    )
    table = cell_table(f, unit="um", layer="layers/raw")["table"]
    assert table.X.toarray().tolist() == [[1, 2, 0], [3, 0, 4]]
    with pytest.raises(ValueError, match="no .raw"):
        cell_table(f, unit="um", layer="raw")


def test_h5ad_raw(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad",
        X=np.array([[0.5, 1.2, 0.0], [1.1, 0.0, 0.3]]),
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        raw=(np.array([[5, 6, 0, 1], [7, 0, 8, 2]]), ["r1", "r2", "r3", "blank-9"]),
    )
    table = cell_table(f, unit="um", layer="raw")["table"]
    assert list(table.var_names) == ["r1", "r2", "r3", "blank-9"]
    assert table.X.toarray().tolist() == [[5, 6, 0, 1], [7, 0, 8, 2]]
    assert table.var.loc["blank-9", "feature_types"] == "Blank Codeword"


def test_h5ad_missing_layer(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad",
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        layers={"counts": np.array([[1, 2, 0], [3, 0, 4]])},
    )
    with pytest.raises(ValueError, match="nope.*counts"):
        cell_table(f, unit="um", layer="nope")
    with pytest.raises(ValueError, match="raw"):
        cell_table(f, unit="um", layer="raw")


def test_h5ad_with_coordinates_file(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad")
    coords = tmp_path / "coords.csv"
    coords.write_text("cell_id,center_x,center_y\nc1,1,2\nc2,3,4\nc3,5,6\n")
    sdata = cell_table(f, coords, unit="um")
    assert sdata["table"].uns["spatialdata_io"]["n_coordinates_unmatched"] == 1
    assert list(sdata["cells"].geometry.x) == [1.0, 3.0]
    other = tmp_path / "other.csv"
    other.write_text("cell_id,center_x,center_y\nc1,1,2\n")
    with pytest.raises(ValueError, match="no coordinates"):
        cell_table(f, other, unit="um")


def _mtx_files(tmp_path: Path, mat: np.ndarray) -> Path:
    mtx = tmp_path / "exp.mtx.gz"
    with gzip.open(mtx, "wb") as f:
        scipy.io.mmwrite(f, sp.coo_matrix(mat.T))  # type: ignore[arg-type]  # genes x cells
    for name, labels in (("features.tsv", GENES), ("barcodes.tsv", [f"c{i}" for i in range(len(mat))])):
        (tmp_path / name).write_text("\n".join(labels) + "\n")
    return mtx


def test_x_is_csr_on_every_path(csv: Path, tmp_path: Path) -> None:
    counts, coords, mat = _split_files(tmp_path)
    mtx = _mtx_files(tmp_path, mat)
    h5 = _h5ad(tmp_path / "a.h5ad", obsm={"spatial": np.array([[1.0, 3.0], [2.0, 4.0]])})
    tables = [
        cell_table(csv, unit="um")["table"],
        cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells")["table"],
        cell_table(mtx, coords, unit="um", x="X", y="Y", cell_id="cells")["table"],
        cell_table(h5, unit="um")["table"],
    ]
    for table in tables:
        assert type(table.X) is sp.csr_matrix
    np.testing.assert_array_equal(tables[0].X.toarray(), [[1, 2, 0], [3, 0, 1], [0, 5, 2]])  # type: ignore[union-attr]


def test_wide_string_column_rejected(tmp_path: Path) -> None:
    rows = [f"{r},T{i}" for i, r in enumerate(ROWS)]
    with pytest.raises(ValueError, match="cell_type.*metadata_columns"):
        cell_table(_write(tmp_path / "s.csv", rows, HEADER + ",cell_type"), unit="um")


def test_wide_trailing_comma(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.csv", [r + "," for r in ROWS], HEADER + ",")
    table = cell_table(f, unit="um")["table"]
    assert list(table.var_names) == ["GeneA", "GeneB", "Blank-1"]
    assert list(table.obs.columns).count("fov") == 1
    assert not any(c.startswith("Unnamed") for c in table.obs.columns)


def test_wide_nan_count_rejected(tmp_path: Path) -> None:
    rows = [ROWS[0].replace(",1,2,0", ",1,,0"), *ROWS[1:]]
    with pytest.raises(ValueError, match="GeneB.*metadata_columns"):
        cell_table(_write(tmp_path / "n.csv", rows), unit="um")


def test_obsm_spatial_holds_raw_coordinates(csv: Path) -> None:
    table = cell_table(csv, unit="mm")["table"]
    np.testing.assert_array_equal(table.obsm["spatial"], [[10.5, 20.5], [30.0, 40.0], [50.25, 60.75]])


def test_h5ad_keeps_cell_id_and_region_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logger, "propagate", True)
    f = _h5ad(
        tmp_path / "a.h5ad",
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0], "cell_id": ["u", "v"], "region": ["r1", "r2"]},
    )
    table = cell_table(f, unit="um")["table"]
    assert list(table.obs["cell_id_original"]) == ["u", "v"]
    assert list(table.obs["region_original"]) == ["r1", "r2"]
    assert list(table.obs["cell_id"]) == [0, 1]
    assert set(table.obs["region"]) == {"cells"}


def test_wide_region_metadata_column_kept(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    f = _write(tmp_path / "r.csv", ["c1,north,1,2,3,4", "c2,south,5,6,7,8"], "id,region,center_x,center_y,GeneA,GeneB")
    with caplog.at_level(logging.WARNING):
        table = cell_table(f, unit="um", metadata_columns=["region"])["table"]
    assert list(table.obs["region_original"]) == ["north", "south"]
    assert set(table.obs["region"]) == {"cells"}
    assert "region_original" in caplog.text


def test_nan_coordinates_rejected(tmp_path: Path) -> None:
    rows = [ROWS[0].replace(",10.5,", ",,"), *ROWS[1:]]
    with pytest.raises(ValueError, match="1 .*NaN"):
        cell_table(_write(tmp_path / "n.csv", rows), unit="um")


@pytest.mark.parametrize("bad", ["", "0", "-5"])
def test_bad_volume_for_radius_rejected(tmp_path: Path, bad: str) -> None:
    rows = [ROWS[0].replace(",523.6,", f",{bad},"), *ROWS[1:]]
    with pytest.raises(ValueError, match=r"volume.*cell_radius"):
        cell_table(_write(tmp_path / "v.csv", rows), unit="um")
    sdata = cell_table(_write(tmp_path / "v.csv", rows), unit="um", cell_radius=5.0)
    assert sdata["table"].n_obs == 3


def test_h5ad_only_one_coordinate_column_rejected(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad", obs_cols={"center_x": [1.0, 2.0]}, obsm={"spatial": np.array([[1.0, 3.0], [2.0, 4.0]])}
    )
    with pytest.raises(ValueError, match="center_y"):
        cell_table(f, unit="um")


def test_h5ad_obs_coordinates_win_over_obsm(tmp_path: Path) -> None:
    f = _h5ad(
        tmp_path / "a.h5ad",
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        obsm={"spatial": np.array([[9.0, 9.0], [9.0, 9.0]])},
    )
    sdata = cell_table(f, unit="um")
    assert list(sdata["cells"].geometry.x) == [1.0, 2.0]
    assert sdata["table"].uns["spatialdata_io"]["coordinates"]["x"] == "center_x"


def test_ignored_kwargs_rejected(csv: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="layer"):
        cell_table(csv, unit="um", layer="counts")
    counts, coords, _ = _split_files(tmp_path)
    with pytest.raises(ValueError, match="metadata_columns"):
        cell_table(counts, coords, unit="um", x="X", y="Y", cell_id="cells", metadata_columns=["area"])


def test_h5ad_keeps_var_columns(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]})
    adata = ad.read_h5ad(f)
    adata.var["symbol"] = ["A", "B", "C"]
    adata.write_h5ad(f)
    table = cell_table(f, unit="um")["table"]
    assert list(table.var["symbol"]) == ["A", "B", "C"]
    f = _h5ad(
        tmp_path / "b.h5ad",
        obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]},
        raw=(np.array([[5, 6, 0], [7, 0, 8]]), ["r1", "r2", "r3"]),
    )
    adata = ad.read_h5ad(f)
    assert adata.raw is not None
    raw = ad.AnnData(
        X=adata.raw.X, var=adata.raw.var.assign(symbol=["a", "b", "c"]), obs=pd.DataFrame(index=adata.obs_names)
    )
    adata.raw = raw
    adata.write_h5ad(f)
    assert list(cell_table(f, unit="um", layer="raw")["table"].var["symbol"]) == ["a", "b", "c"]


def test_split_sanitized_prefix(tmp_path: Path) -> None:
    sdata = cell_table(_split_csv(tmp_path, ["s 1", "s2"], ids=["c1", "c1"]), unit="um", split_by="sample")
    assert set(sdata["table"].obs.index) == {"s_1_c1", "s2_c1"}


def test_mtx_geo_prefixed_names(tmp_path: Path) -> None:
    _, coords, mat = _split_files(tmp_path)
    mtx = tmp_path / "GSM123_sample_matrix.mtx.gz"
    with gzip.open(mtx, "wb") as f:
        scipy.io.mmwrite(f, sp.coo_matrix(mat.T))  # type: ignore[arg-type]  # genes x cells
    for name, labels in (
        ("GSM123_sample_features.tsv.gz", GENES),
        ("GSM123_sample_barcodes.tsv.gz", [f"c{i}" for i in range(20)]),
    ):
        with gzip.open(tmp_path / name, "wt") as f:
            f.write("\n".join(labels) + "\n")
    table = cell_table(mtx, coords, unit="um", x="X", y="Y", cell_id="cells")["table"]
    np.testing.assert_array_equal(_dense(table.X), mat)


def test_mtx_does_not_take_coordinates_as_barcodes(tmp_path: Path) -> None:
    _, _, mat = _split_files(tmp_path)
    mtx = tmp_path / "matrix.mtx"
    scipy.io.mmwrite(str(mtx), sp.coo_matrix(mat.T))
    (tmp_path / "features.tsv").write_text("\n".join(GENES) + "\n")
    cells = tmp_path / "cells.csv"
    cells.write_text("cell,x,y\n" + "\n".join(f"c{i},{i},1" for i in range(20)) + "\n")
    with pytest.raises(ValueError, match="barcodes"):
        cell_table(mtx, cells, unit="um", x="x", y="y", cell_id="cell")


def test_coordinates_id_column_named_cell_id_writes(tmp_path: Path) -> None:
    # Zenodo MERFISH (zenodo:10420367): the id column of both files is literally "cell_id", the instance key's name
    (tmp_path / "counts.csv").write_text("cell_id,G1,G2\n3,1,0\n5,0,2\n")
    (tmp_path / "meta.csv").write_text('cell_id,fov,global_x,global_y\n3,"[0, 115]",-191.6,24.0\n5,[0],-190.8,60.9\n')
    sdata = cell_table(
        tmp_path / "counts.csv", tmp_path / "meta.csv", unit="um", x="global_x", y="global_y", cell_id="cell_id"
    )
    obs = sdata["table"].obs
    assert obs.index.name is None and list(obs.index) == ["3", "5"] and list(obs["cell_id"]) == [0, 1]
    sdata.write(tmp_path / "x.zarr")


def test_cosmx_flat_files_composite_id(tmp_path: Path) -> None:
    # CosMx exprMat and metadata are keyed by (fov, cell_ID); cell_ID restarts in each fov
    (tmp_path / "exprMat_file.csv").write_text("fov,cell_ID,GENE_A,GENE_B\n1,1,3,0\n1,2,0,1\n2,1,5,2\n")
    (tmp_path / "metadata_file.csv").write_text(
        "fov,cell_ID,CenterX_global_px,CenterY_global_px,cell_id\n2,1,900,40,c_1_2_1\n1,1,100,20,c_1_1_1\n1,2,110,25,c_1_1_2\n"
    )
    sdata = cell_table(
        tmp_path / "exprMat_file.csv",
        tmp_path / "metadata_file.csv",
        unit="px",
        pixel_size=0.12028,
        x="CenterX_global_px",
        y="CenterY_global_px",
        cell_id=["fov", "cell_ID"],
    )
    t = sdata.tables["table"]
    assert list(t.var_names) == ["GENE_A", "GENE_B"]
    assert t.obs.index.tolist() == ["1_1", "1_2", "2_1"]  # counts order, joined on (fov, cell_ID)
    assert t.obs["cell_id_original"].tolist() == ["c_1_1_1", "c_1_1_2", "c_1_2_1"]
    np.testing.assert_array_equal(
        np.asarray(t.X.todense() if hasattr(t.X, "todense") else t.X), [[3, 0], [0, 1], [5, 2]]
    )
    with pytest.raises(ValueError, match="separate coordinates file"):
        cell_table(tmp_path / "exprMat_file.csv", unit="px", pixel_size=0.12, cell_id=["fov", "cell_ID"])


def test_drop_controls(csv: Path) -> None:
    table = cell_table(csv, unit="um", controls="drop")["table"]
    assert list(table.var_names) == ["GeneA", "GeneB"]
    assert table.X.toarray().tolist() == [[1, 2], [3, 0], [0, 5]]


def test_h5ad_feature_types_are_kept(tmp_path: Path) -> None:
    f = _h5ad(tmp_path / "a.h5ad", obs_cols={"center_x": [1.0, 2.0], "center_y": [3.0, 4.0]})
    adata = ad.read_h5ad(f)
    adata.var["feature_types"] = ["Gene Expression", "Antibody Capture", "Gene Expression"]
    adata.write_h5ad(f)
    sdata = cell_table(f, unit="um")
    assert set(sdata.tables) == {"table", "table_protein"}
    assert list(sdata["table"].var_names) == ["g1", "blank-1"]
    assert list(sdata["table_protein"].var_names) == ["g2"]
    assert sdata["table_protein"].obs.equals(sdata["table"].obs)


def test_blanks_round_trip(csv: Path, tmp_path: Path) -> None:
    sdata = cell_table(csv, unit="um")
    sdata.write(tmp_path / "x.zarr")
    back = SpatialData.read(tmp_path / "x.zarr")["table"]
    pd.testing.assert_frame_equal(back.var, sdata["table"].var)
    assert back.X.toarray().tolist() == sdata["table"].X.toarray().tolist()


def test_h5ad_obs_names_with_spaces_are_renamed_and_recorded(tmp_path: Path) -> None:
    # GSE280895_uninfected.h5ad: obs columns "Topic 1" to "Topic 6"
    obs = {"center_x": [1.0, 2.0], "center_y": [3.0, 4.0], "Topic 1": [0.1, 0.9], "Topic 2": [0.2, 0.8]}
    sdata = cell_table(_h5ad(tmp_path / "a.h5ad", obs_cols=obs), unit="um")
    from spatialdata import read_zarr

    sdata.write(tmp_path / "s.zarr")
    table = read_zarr(tmp_path / "s.zarr")["table"]
    np.testing.assert_array_equal(table.obs[["Topic_1", "Topic_2"]].to_numpy(), [[0.1, 0.2], [0.9, 0.8]])
    pairs = np.asarray(table.uns["spatialdata_io"]["renamed_columns"]).tolist()
    assert pairs == [["Topic 1", "Topic_1"], ["Topic 2", "Topic_2"]]


@pytest.mark.parametrize("other", ["Topic_1", "topic_1", "Topic#1"])
def test_h5ad_obs_names_that_become_equal_are_refused(tmp_path: Path, other: str) -> None:
    obs = {"center_x": [1.0, 2.0], "center_y": [3.0, 4.0], "Topic 1": [0.1, 0.9], other: [0.2, 0.8]}
    with pytest.raises(ValueError, match="map to the same name"):
        cell_table(_h5ad(tmp_path / "a.h5ad", obs_cols=obs), unit="um")


def test_valid_obs_names_record_no_renames(csv: Path) -> None:
    assert "renamed_columns" not in cell_table(csv, unit="um")["table"].uns["spatialdata_io"]


def _dropseq(tmp_path: Path, comments: int) -> tuple[Path, Path]:
    """DropSeq digital_expression (genes x beads, comment lines first) and a bead file without a header row."""
    dge = tmp_path / "puck.digital_expression.txt.gz"
    lines = [f"#DGE\tVERSION:1.1 line {i}" for i in range(comments)] + [
        "GENE\tAAAC\tCCCG\tGGGT",
        "Actb\t1\t0\t4",
        "Gapdh\t0\t2\t3",
    ]
    with gzip.open(dge, "wt") as fh:
        fh.write("\n".join(lines) + "\n")
    beads = tmp_path / "puck_barcode_xy.txt.gz"
    with gzip.open(beads, "wt") as fh:  # first row is a bead, not a header; one bead has no counts
        fh.write("AAAC\t10.0\t20.0\nCCCG\t30.0\t40.0\nGGGT\t50.0\t60.0\nTTTT\t70.0\t80.0\n")
    return dge, beads


@pytest.mark.parametrize("comments", [0, 3])
def test_coordinates_without_header_row(tmp_path: Path, comments: int) -> None:
    dge, beads = _dropseq(tmp_path, comments)
    sdata = cell_table(
        dge,
        beads,
        unit="um",
        genes_as_rows=True,
        skiprows=comments,
        coordinates_columns=["barcode", "x", "y"],
        x="x",
        y="y",
    )
    t = sdata.tables["table"]
    assert t.obs_names.tolist() == ["AAAC", "CCCG", "GGGT"]  # the first bead row is data, not a header
    assert t.var_names.tolist() == ["Actb", "Gapdh"]
    np.testing.assert_array_equal(_dense(t.X), [[1, 0], [0, 2], [4, 3]])
    np.testing.assert_array_equal(t.obsm["spatial"], [[10, 20], [30, 40], [50, 60]])


def test_coordinates_columns_needs_a_coordinates_file(csv: Path) -> None:
    with pytest.raises(ValueError, match="coordinates_columns"):
        cell_table(csv, unit="um", coordinates_columns=["id", "x", "y"])


def _hdst(tmp_path: Path, rows: list[str] | None = None) -> tuple[Path, Path]:
    """HDST-like long counts (one row per spot and gene) and its annotation (array x/y, pixels, region)."""
    ut = tmp_path / "CN13_filtered_red_ut.tsv"
    ut.write_text(
        "bc\tspot_px_x\tspot_px_y\tgene\tcount\n"
        + "\n".join(
            rows
            or [
                "472x292\t4857.79274047\t3088.45586\tActb\t1",
                "472x292\t4857.79274047\t3088.45586\tGapdh\t3",
                "473x292\t4866.35668088\t3088.45195\tActb\t2",
            ]
        )
        + "\n"
    )
    annot = tmp_path / "CN13_barcodes_under_tissue_annot.tsv"
    annot.write_text(
        "spot_x\tspot_y\tspot_px_x\tspot_px_y\tpoly.ID\n"
        "472\t292\t4857.792740470029\t3088.455860995\tGL\n"
        "473\t292\t4866.356680880\t3088.451954\tONL\n"
        "474\t292\t4874.920621\t3088.448048\tONL\n"  # under tissue, no counts
    )
    return ut, annot


def test_long_counts_with_positions_in_the_same_file(tmp_path: Path) -> None:
    ut, _ = _hdst(tmp_path)
    t = cell_table(ut, unit="px", pixel_size=1.0, long_format=("bc", "gene", "count"), x="spot_px_x", y="spot_px_y")[
        "table"
    ]
    assert t.obs_names.tolist() == ["472x292", "473x292"]
    assert t.var_names.tolist() == ["Actb", "Gapdh"]
    np.testing.assert_array_equal(_dense(t.X), [[1, 3], [2, 0]])
    np.testing.assert_allclose(t.obsm["spatial"][:, 0], [4857.79274047, 4866.35668088])


def test_long_counts_joined_to_an_annotation_by_array_position(tmp_path: Path) -> None:
    ut, annot = _hdst(tmp_path)
    t = cell_table(
        ut,
        annot,
        unit="px",
        pixel_size=1.0,
        long_format=("bc", "gene", "count"),
        cell_id=["spot_x", "spot_y"],
        id_separator="x",
        x="spot_px_x",
        y="spot_px_y",
    )["table"]
    assert t.obs_names.tolist() == ["472x292", "473x292"]
    assert t.obs["poly.ID"].tolist() == ["GL", "ONL"]
    assert t.uns["spatialdata_io"]["n_coordinates_unmatched"] == 1  # the spot without counts
    np.testing.assert_array_equal(_dense(t.X), [[1, 3], [2, 0]])


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (["1x1\t1\t1\tActb\t1", "1x1\t1\t1\tActb\t2"], "twice"),
        (["1x1\t1\t1\tActb\t1", "1x1\t9\t1\tGapdh\t2"], "more than one position"),
    ],
    ids=["duplicate cell and gene", "two positions for one cell"],
)
def test_long_counts_refuse_ambiguous_rows(tmp_path: Path, rows: list[str], match: str) -> None:
    ut, _ = _hdst(tmp_path, rows)
    with pytest.raises(ValueError, match=match):
        cell_table(ut, unit="px", pixel_size=1.0, long_format=("bc", "gene", "count"), x="spot_px_x", y="spot_px_y")


def test_long_counts_refuse_positions_that_disagree_with_the_coordinates_file(tmp_path: Path) -> None:
    ut, annot = _hdst(tmp_path, ["472x292\t1.0\t3088.45586\tActb\t1"])
    with pytest.raises(ValueError, match="disagree"):
        cell_table(
            ut,
            annot,
            unit="px",
            pixel_size=1.0,
            long_format=("bc", "gene", "count"),
            cell_id=["spot_x", "spot_y"],
            id_separator="x",
            x="spot_px_x",
            y="spot_px_y",
        )


def test_long_counts_keep_na_as_a_name_and_refuse_an_empty_one(tmp_path: Path) -> None:
    ut, _ = _hdst(tmp_path, ["1x1\t1\t1\tNA\t2", "1x1\t1\t1\tActb\t1"])
    kw: dict[str, Any] = {
        "unit": "px",
        "pixel_size": 1.0,
        "long_format": ("bc", "gene", "count"),
        "x": "spot_px_x",
        "y": "spot_px_y",
    }
    assert sorted(cell_table(ut, **kw)["table"].var_names) == ["Actb", "NA"]
    ut, _ = _hdst(tmp_path, ["1x1\t1\t1\t\t2", "1x1\t1\t1\tActb\t1"])
    with pytest.raises(ValueError, match="empty 'gene'"):
        cell_table(ut, **kw)


def test_long_counts_keep_empty_genes_under_a_stated_name(tmp_path: Path) -> None:
    ut, _ = _hdst(tmp_path, ["1x1\t1\t1\t\t2", "1x1\t1\t1\tActb\t1", "2x1\t2\t1\t\t3"])
    kw: dict[str, Any] = {
        "unit": "px",
        "pixel_size": 1.0,
        "long_format": ("bc", "gene", "count"),
        "x": "spot_px_x",
        "y": "spot_px_y",
    }
    t = cell_table(ut, empty_gene_name="unassigned_gene", **kw)["table"]
    assert t.var_names.tolist() == ["Actb", "unassigned_gene"]
    np.testing.assert_array_equal(_dense(t.X), [[1, 2], [0, 3]])  # nothing dropped
    assert t.uns["spatialdata_io"]["empty_gene"] == {"name": "unassigned_gene", "rows": 2, "counts": 5.0}
    with pytest.raises(ValueError, match="already a gene"):
        cell_table(ut, empty_gene_name="Actb", **kw)


def test_long_counts_sum_repeated_rows_only_when_asked_and_keep_the_total(tmp_path: Path) -> None:
    rows = ["1x1\t1\t1\t\t2", "1x1\t1\t1\t\t1", "1x1\t1\t1\tRpl10\t1", "1x1\t1\t1\tRpl10\t4", "2x1\t2\t1\tActb\t3"]
    ut, _ = _hdst(tmp_path, rows)
    kw: dict[str, Any] = {
        "unit": "px",
        "pixel_size": 1.0,
        "long_format": ("bc", "gene", "count"),
        "x": "spot_px_x",
        "y": "spot_px_y",
        "empty_gene_name": "unassigned_gene",
    }
    with pytest.raises(ValueError, match="twice"):
        cell_table(ut, **kw)
    t = cell_table(ut, duplicates="sum", **kw)["table"]
    assert t.X.sum() == 11  # the file's count sum: nothing lost
    assert t.var_names.tolist() == ["Actb", "Rpl10", "unassigned_gene"]
    np.testing.assert_array_equal(_dense(t.X), [[0, 5, 3], [3, 0, 0]])
    assert t.uns["spatialdata_io"]["duplicates_summed"] == {"rows": 4, "pairs": 2, "counts": 8.0}


def test_long_counts_keep_cells_the_annotation_does_not_list(tmp_path: Path) -> None:
    """HDST GSM4067524: 241 spots with counts have no annotation row; their own positions place them."""
    rows = ["472x292\t4857.79274047\t3088.45586\tActb\t1", "999x999\t10.0\t20.0\tActb\t4"]
    ut, annot = _hdst(tmp_path, rows)
    t = cell_table(
        ut,
        annot,
        unit="px",
        pixel_size=1.0,
        long_format=("bc", "gene", "count"),
        cell_id=["spot_x", "spot_y"],
        id_separator="x",
        x="spot_px_x",
        y="spot_px_y",
    )["table"]
    assert t.obs_names.tolist() == ["472x292", "999x999"]
    assert t.X.sum() == 5
    np.testing.assert_allclose(t.obsm["spatial"][1], [10.0, 20.0])
    assert t.obs["poly.ID"].tolist()[0] == "GL" and pd.isna(t.obs["poly.ID"].tolist()[1])
    assert t.uns["spatialdata_io"]["cells_without_coordinates_row"] == 1


def test_long_counts_record_a_position_offset_only_when_asked(tmp_path: Path) -> None:
    """HDST CN24: the counts px and the annotation px differ by 9 to 15 px on every spot."""
    rows = ["472x292\t4867.79274047\t3088.45586\tActb\t1", "473x292\t4866.35668088\t3091.45195\tActb\t2"]
    ut, annot = _hdst(tmp_path, rows)
    kw: dict[str, Any] = {
        "unit": "px",
        "pixel_size": 1.0,
        "long_format": ("bc", "gene", "count"),
        "cell_id": ["spot_x", "spot_y"],
        "id_separator": "x",
        "x": "spot_px_x",
        "y": "spot_px_y",
    }
    with pytest.raises(ValueError, match="disagree"):
        cell_table(ut, annot, **kw)
    t = cell_table(ut, annot, position_mismatch="record", **kw)["table"]
    np.testing.assert_allclose(t.obsm["spatial"][:, 0], [4867.79274047, 4866.35668088])  # the counts' own px
    assert t.obs["poly.ID"].tolist() == ["GL", "ONL"]
    off = t.uns["spatialdata_io"]["position_offset_px"]
    assert (
        off["spots"] == 2 and off["max"] == pytest.approx(10.0, abs=1e-3) and off["p50"] == pytest.approx(6.5, abs=1e-3)
    )


def _merfish_triplets(tmp_path: Path) -> tuple[Path, Path, Path]:
    """zenodo:6819663 layout: matrix.csv (row=gene index, col=cell index, val; 1-based), genes.csv, features.csv."""
    m = tmp_path / "S.matrix.csv"
    m.write_text("row,col,val\n1,1,2\n2,1,1\n2,3,4\n")
    g = tmp_path / "S.genes.csv"
    g.write_text("name\nSORBS2\nNTNG1\n")
    f = tmp_path / "S.features.csv"
    f.write_text(
        "name,global.x,global.y,adjusted.x,adjusted.y\nc1,-10,-20,-5,-10\nc2,-12,-22,-6,-11\nc3,-14,-24,-7,-12\n"
    )
    return m, g, f


def test_long_counts_by_index_into_label_files_keep_every_listed_cell(tmp_path: Path) -> None:
    m, g, f = _merfish_triplets(tmp_path)
    t = cell_table(
        m,
        f,
        unit="um",
        long_format=("col", "row", "val"),
        long_index_labels=(f, g),
        cell_id="name",
        x="adjusted.x",
        y="adjusted.y",
    )["table"]
    assert t.obs_names.tolist() == ["c1", "c2", "c3"]  # c2 has no counts and is kept
    assert t.var_names.tolist() == ["SORBS2", "NTNG1"]
    np.testing.assert_array_equal(_dense(t.X), [[2, 1], [0, 0], [0, 4]])
    np.testing.assert_allclose(t.obsm["spatial"], [[-5, -10], [-6, -11], [-7, -12]])
    assert t.obs["global.x"].tolist() == [-10, -12, -14]  # the other frame stays in obs


def test_long_counts_by_index_refuse_indices_outside_the_labels(tmp_path: Path) -> None:
    m, g, f = _merfish_triplets(tmp_path)
    kw: dict[str, Any] = {
        "unit": "um",
        "long_format": ("col", "row", "val"),
        "cell_id": "name",
        "x": "adjusted.x",
        "y": "adjusted.y",
    }
    with pytest.raises(ValueError, match="index"):  # read as 0-based, cell 3 points past the 3 cells
        cell_table(m, f, long_index_labels=(f, g), index_base=0, **kw)


def test_long_index_labels_given_by_name_resolve_next_to_the_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub passes kwargs as written; a bare file name must not resolve against the working directory."""
    m, g, f = _merfish_triplets(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    t = cell_table(
        m,
        f,
        unit="um",
        long_format=("col", "row", "val"),
        long_index_labels=(f.name, g.name),
        cell_id="name",
        x="adjusted.x",
        y="adjusted.y",
    )["table"]
    assert t.var_names.tolist() == ["SORBS2", "NTNG1"]


def test_barcode_rule_maps_suffixed_counts_barcodes_to_the_coordinates(tmp_path: Path) -> None:
    """GSE183279: mtx barcodes end in "-1", BeadLocationsForR.csv has none."""
    mat = np.array([[1, 0, 2], [0, 3, 1]])
    mtx = _mtx_files(tmp_path, mat)
    (tmp_path / "barcodes.tsv").write_text("AAAC-1\nTTTG-1\n")
    coords = tmp_path / "beads.csv"
    coords.write_text("barcodes,xcoord,ycoord\nTTTG,5,6\nAAAC,1,2\n")
    kw = {"unit": "um", "x": "xcoord", "y": "ycoord", "cell_id": "barcodes"}
    with pytest.raises(ValueError, match="no coordinates"):
        cell_table(mtx, coords, **kw)
    t = cell_table(mtx, coords, barcode_rule={"suffix_from": "-1", "suffix_to": ""}, **kw)["table"]
    assert t.obs_names.tolist() == ["AAAC", "TTTG"]
    assert t.obs["barcode_deposited"].tolist() == ["AAAC-1", "TTTG-1"]
    np.testing.assert_array_equal(t.obsm["spatial"], [[1, 2], [5, 6]])
    assert t.uns["spatialdata_io"]["barcode_rule"] == {"suffix_from": "-1", "suffix_to": ""}
    with pytest.raises(ValueError, match="changes no barcode"):
        cell_table(mtx, coords, barcode_rule={"suffix_from": "-2", "suffix_to": ""}, **kw)


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_a_stated_orientation_reads_the_counts_in_row_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, genes_as_rows: bool
) -> None:
    """GSE283159: a 200,000-bead DGE is ~40 GB dense, so a stated orientation reads it in row chunks into sparse."""
    from spatialdata_io.readers import cell_table as mod

    monkeypatch.setattr(mod, "_COUNT_CHUNK_ROWS", 1)  # every row its own chunk
    calls = []
    chunked = mod._read_counts_chunked
    monkeypatch.setattr(mod, "_read_counts_chunked", lambda *a: calls.append(a) or chunked(*a))
    dge, beads = _dropseq(tmp_path, 0)
    if not genes_as_rows:
        df = pd.read_csv(dge, sep="\t", index_col=0).T
        df.index.name = "GENE"
        dge = tmp_path / "cells_x_genes.txt"
        df.to_csv(dge, sep="\t")
    kw = {"unit": "um", "coordinates_columns": ["barcode", "x", "y"], "x": "x", "y": "y"}
    t = cell_table(dge, beads, genes_as_rows=genes_as_rows, **kw).tables["table"]
    assert len(calls) == 1
    assert t.obs_names.tolist() == ["AAAC", "CCCG", "GGGT"] and t.var_names.tolist() == ["Actb", "Gapdh"]
    np.testing.assert_array_equal(_dense(t.X), [[1, 0], [0, 2], [4, 3]])


def test_a_row_cut_short_in_a_chunked_read_raises(tmp_path: Path) -> None:
    """GSE190094: a counts file whose last row stops mid-row (missing values) is refused, never padded."""
    dge = tmp_path / "dge.csv"
    dge.write_text("GENE,AAAC,CCCG,GGGT\nActb,1,0,4\nGapdh,0,2\n")
    beads = tmp_path / "beads.csv"
    beads.write_text("barcode,x,y\nAAAC,1,1\nCCCG,2,2\nGGGT,3,3\n")
    with pytest.raises(ValueError, match="missing"):
        cell_table(dge, beads, unit="um", genes_as_rows=True, cell_id="barcode", x="x", y="y")


def _order_files(tmp_path: Path, n_rows: int) -> tuple[Path, Path]:
    dge = tmp_path / "puck.digital_expression.txt"
    dge.write_text("GENE\tAAAC\tCCCG\tGGGT\nActb\t1\t0\t4\nGapdh\t0\t2\t3\n")
    loc = tmp_path / "puck_matched_bead_locations.txt"
    loc.write_text("".join(f"{i % 2}\t{10.0 * i}\t{20.0 * i}\n" for i in range(n_rows)))
    return dge, loc


def test_coordinates_joined_by_row_order_as_the_depositor_states(tmp_path: Path) -> None:
    """GSE197353: bead locations carry no barcode; GEO: 'rows are in the order as XXX.digital_expression.txt.gz'."""
    dge, loc = _order_files(tmp_path, 3)
    kw = {"unit": "um", "genes_as_rows": True, "coordinates_columns": ["flag", "x", "y"], "x": "x", "y": "y"}
    t = cell_table(dge, loc, coordinates_order="counts", **kw).tables["table"]
    assert t.obs_names.tolist() == ["AAAC", "CCCG", "GGGT"]
    np.testing.assert_array_equal(t.obsm["spatial"], [[0, 0], [10, 20], [20, 40]])
    assert t.obs["flag"].tolist() == [0, 1, 0]
    assert t.uns["spatialdata_io"]["coordinates_order"] == "counts"
    with pytest.raises(ValueError, match="row order"):
        cell_table(*_order_files(tmp_path, 4), coordinates_order="counts", **kw)


def test_positions_from_a_series_h5ad_and_beads_without_one_kept_apart(tmp_path: Path) -> None:
    """GSE329112: GSM h5ad counts; positions only in the series h5ad (obsm X_spatial, QC-passed beads of all pucks)."""
    gsm = ad.AnnData(sp.csr_matrix(np.array([[1, 0], [0, 2], [3, 3]])), obs=pd.DataFrame(index=["A-1", "B-1", "C-1"]))
    gsm.var_names = ["Actb", "Gapdh"]
    gsm.write_h5ad(tmp_path / "GSM1_Puck_1.h5ad")
    ser = ad.AnnData(
        sp.csr_matrix((3, 2)),
        obs=pd.DataFrame({"puck": pd.Categorical(["Puck_1", "Puck_1", "Puck_2"])}, index=["A-1-0", "C-1-0", "A-1-1"]),
    )
    ser.obsm["X_spatial"] = np.array([[1.0, 2.0], [5.0, 6.0], [9.0, 9.0]])
    ser.write_h5ad(tmp_path / "series.h5ad")
    sdata = cell_table(
        tmp_path / "GSM1_Puck_1.h5ad",
        tmp_path / "series.h5ad",
        unit="um",
        x="obsm_X_spatial_0",
        y="obsm_X_spatial_1",
        coordinates_query={"puck": "Puck_1"},
        barcode_rule={"suffix_from": "-1", "suffix_to": "-1-0"},
        unpositioned="table",
    )
    t, held = sdata.tables["table"], sdata.tables["table_without_position"]
    assert t.obs["barcode_deposited"].tolist() == ["A-1", "C-1"]
    np.testing.assert_array_equal(t.obsm["spatial"], [[1, 2], [5, 6]])
    assert held.obs["barcode_deposited"].tolist() == ["B-1"] and _dense(held.X).tolist() == [[0, 2]]
    assert _dense(t.X).sum() + _dense(held.X).sum() == 9  # every count kept
    assert t.uns["spatialdata_io"]["without_position"] == {"table": "table_without_position", "n_cells": 1}


def test_headerless_columns(tmp_path: Path) -> None:
    """Audit item 9: a leading to_csv row index is dropped, a header-less data column raises."""
    p = tmp_path / "t.csv"
    p.write_text(",cell,center_x,center_y,G1,G2\n0,a,1,2,3,4\n1,b,5,6,7,8\n")
    sdata = cell_table(p, unit="um", cell_id="cell")
    assert list(sdata.tables["table"].var_names) == ["G1", "G2"]
    p.write_text("cell,center_x,center_y,G1,,G2\na,1,2,3,9,4\nb,5,6,7,9,8\n")
    with pytest.raises(ValueError, match="has no header but holds data"):
        cell_table(p, unit="um", cell_id="cell")
    p.write_text("cell,center_x,center_y,G1,G2,\na,1,2,3,4,\nb,5,6,7,8,\n")  # trailing delimiter: an empty column
    assert list(cell_table(p, unit="um", cell_id="cell").tables["table"].var_names) == ["G1", "G2"]
