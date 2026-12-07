"""GSE290907-like CytAssist protein counts above 2**24: float32 (scanpy's read_10x_h5) rounds them; io keeps them."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from spatialdata_io.readers._utils._utils import _read_counts

BIG = 78_472_222  # GSM9226203 P17_AIS: an Antibody Capture count; float32 makes it 78_472_224


def _h5(path: Path, data: list[int], dtype: str) -> None:
    # 2 features x 2 barcodes, CSC as Cell Ranger writes it; feature 1 is an antibody
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g["barcodes"] = np.array([b"AAAC-1", b"CCCG-1"])
        g["data"] = np.array(data, dtype=dtype)
        g["indices"] = np.array([0, 1, 1], dtype="int64")
        g["indptr"] = np.array([0, 2, 3], dtype="int64")
        g["shape"] = np.array([2, 2], dtype="int32")
        ft = g.create_group("features")
        ft["id"] = np.array([b"ENSG1", b"AB1"])
        ft["name"] = np.array([b"g1", b"CD3"])
        ft["feature_type"] = np.array([b"Gene Expression", b"Antibody Capture"])
        ft["genome"] = np.array([b"GRCh38", b""])
        ft["_all_tag_keys"] = np.array([b"genome"])
        f.attrs["library_ids"] = np.array([b"L1"])


@pytest.mark.parametrize("dtype", ["int64", "int32"])
def test_counts_above_float32_precision_are_exact(tmp_path: Path, dtype: str) -> None:
    _h5(tmp_path / "filtered_feature_bc_matrix.h5", [3, BIG, 5], dtype)
    adata, _ = _read_counts(tmp_path, "filtered_feature_bc_matrix.h5", gex_only=False)
    x = adata.X.toarray()
    assert x[0].tolist() == [3, BIG] and x[1].tolist() == [0, 5]
    assert int(x.sum(dtype=np.float64)) == 3 + BIG + 5
