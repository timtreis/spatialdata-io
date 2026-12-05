"""Tests for stereoseq_h5ad: stereopy's AnnData export (stereo_to_anndata) of square bins and cell bins."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from spatialdata.transformations import get_transformation

from spatialdata_io import stereoseq_h5ad

X = np.array([[1, 0, 2], [0, 3, 0], [4, 0, 0]])


def _bins(tmp_path: Path, xy: list[tuple[float, float]], *, uns: dict | None = None, X=X) -> Path:
    """A stereopy bin export: obs x/y and obsm['spatial'] in DNB, bin_type/bin_size/resolution/sn in uns."""
    a = ad.AnnData(
        sp.csr_matrix(X), obs=pd.DataFrame({"x": [p[0] for p in xy], "y": [p[1] for p in xy]}, index=["b0", "b1", "b2"])
    )
    a.var_names = ["Actb", "Gapdh", "Mbp"]
    a.obs["leiden"] = pd.Categorical(["1", "2", "1"])
    a.obsm["spatial"] = np.array(xy, dtype=float)
    a.uns.update(
        uns
        if uns is not None
        else {
            "bin_type": "bins",
            "bin_size": 50,
            "resolution": 500,
            "sn": pd.DataFrame({"batch": ["0"], "sn": ["CHIP1"]}),
        }
    )
    path = tmp_path / "CHIP1.bin50.h5ad"
    a.write_h5ad(path)
    return path


CORNERS = [(1000.0, 2000.0), (1050.0, 2000.0), (1000.0, 2050.0)]


def test_bins_are_squares_from_their_corners_scaled_by_the_stated_resolution(tmp_path: Path) -> None:
    sdata = stereoseq_h5ad(_bins(tmp_path, CORNERS))
    t = sdata["table"]
    np.testing.assert_array_equal(t.X.toarray(), X)
    assert t.obs["leiden"].tolist() == ["1", "2", "1"]  # every obs column kept
    np.testing.assert_allclose(t.obsm["spatial"], [[1025, 2025], [1075, 2025], [1025, 2075]])  # bin centres, DNB
    region = t.uns["spatialdata_attrs"]["region"]
    assert region == "CHIP1_square_025um"
    sq = sdata.shapes[region]
    assert sq.geometry.iloc[0].bounds == (1000.0, 2000.0, 1050.0, 2050.0)
    assert get_transformation(sq, "global").scale.tolist() == [0.5, 0.5]
    u = t.uns["spatialdata_io"]
    assert (u["reader"], u["bin_type"], u["bin_size_dnb"], u["resolution_nm"]) == ("stereoseq_h5ad", "bins", 50, 500)
    assert u["resolution_source"] == "h5ad uns['resolution']" and u["positions"] == "corner"


def test_positions_that_are_not_bin_corners_need_a_stated_reading(tmp_path: Path) -> None:
    path = _bins(tmp_path, [(1025.0, 2025.0), (1075.0, 2025.0), (1025.0, 2075.0)])
    with pytest.raises(ValueError, match="corner"):
        stereoseq_h5ad(path)
    sq = stereoseq_h5ad(path, positions="center").shapes["CHIP1_square_025um"]
    assert sq.geometry.iloc[0].bounds == (1000.0, 2000.0, 1050.0, 2050.0)


def test_non_integer_counts_need_the_raw_layer(tmp_path: Path) -> None:
    path = _bins(tmp_path, CORNERS, X=X / 3)
    with pytest.raises(ValueError, match="layer"):
        stereoseq_h5ad(path)


def test_a_missing_resolution_needs_a_stated_one(tmp_path: Path) -> None:
    path = _bins(tmp_path, CORNERS, uns={"bin_type": "bins", "bin_size": 50})
    with pytest.raises(ValueError, match="resolution"):
        stereoseq_h5ad(path)
    u = stereoseq_h5ad(path, resolution_nm=500, resolution_source="paper")["table"].uns["spatialdata_io"]
    assert (u["resolution_nm"], u["resolution_source"]) == (500, "paper")


def _cells(tmp_path: Path) -> Path:
    """GSE293043 layout (Seurat flavour): uns has only sn = "cells"; centroids in obs x/y and obsm['spatial']."""
    xy = [(16583.0, 2811.0), (16625.0, 2813.0), (16885.0, 2801.0)]
    a = ad.AnnData(
        sp.csr_matrix(X.astype(float)),
        obs=pd.DataFrame(
            {"nCount_Spatial": [3, 3, 4], "x": [p[0] for p in xy], "y": [p[1] for p in xy]}, index=["c0", "c1", "c2"]
        ),
    )
    a.var_names = ["Actb", "Gapdh", "Mbp"]
    a.obsm["spatial"] = np.array(xy)
    a.uns["sn"] = pd.DataFrame({"batch": ["-1"], "sn": ["cells"]})
    path = tmp_path / "GSM1_sample.cellbin.h5ad"
    a.write_h5ad(path)
    return path


def test_cells_without_borders_are_centroid_points_with_no_size(tmp_path: Path) -> None:
    path = _cells(tmp_path)
    with pytest.raises(ValueError, match="resolution"):
        stereoseq_h5ad(path)
    sdata = stereoseq_h5ad(path, dataset_id="GSM1", resolution_nm=500, resolution_source="platform: 500 nm DNB")
    t = sdata["table"]
    np.testing.assert_array_equal(t.X.toarray(), X)
    assert "spatialdata_attrs" not in t.uns  # points cannot be annotated by a table region
    pts = sdata.points["GSM1_cell_centroids"].compute()
    np.testing.assert_allclose(pts[["x", "y"]].to_numpy(), [[16583.0, 2811.0], [16625.0, 2813.0], [16885.0, 2801.0]])
    assert pts["cell_id"].tolist() == ["c0", "c1", "c2"]
    assert get_transformation(sdata.points["GSM1_cell_centroids"], "global").scale.tolist() == [0.5, 0.5]
    u = t.uns["spatialdata_io"]
    assert (u["bin_type"], u["cell_shape"], u["resolution_nm"]) == ("cell_bins", "points: no size stated", 500)


def test_a_raw_matrix_is_kept_when_it_differs_from_x_and_noted_when_equal(tmp_path: Path) -> None:
    path = _bins(tmp_path, CORNERS)
    a = ad.read_h5ad(path)
    a.raw = a.copy()
    a.write_h5ad(path)
    u = stereoseq_h5ad(path)["table"].uns["spatialdata_io"]
    assert u["raw"] == "equal to X"
    a = ad.read_h5ad(path)
    r = a.copy()
    r.X = sp.csr_matrix(X * 2)
    a.raw = r
    a.write_h5ad(path)
    t = stereoseq_h5ad(path)["table"]
    np.testing.assert_array_equal(t.layers["raw"].toarray(), X * 2)
    assert t.uns["spatialdata_io"]["raw"] == "kept as layer 'raw'"
