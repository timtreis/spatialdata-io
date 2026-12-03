"""visium(array_col_mirrored=True): a deposit whose array_col runs the other way (zenodo:10404412)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spatialdata_io import visium

PX_PER_COL = 20.0  # 0.4 px per µm: one array column is 50 µm


def _lattice() -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.meshgrid(np.arange(6), np.arange(10, 22, 2), indexing="ij")
    return (cols + rows % 2).ravel(), rows.ravel()  # 10x: a column has its row's parity


def _deposit(root: Path, *, mirrored: bool, jitter: float = 0.0) -> tuple[Path, np.ndarray]:
    (root / "spatial").mkdir(parents=True)
    col, row = _lattice()
    x, y = 1000 + col * PX_PER_COL, 500 + row * 1.74 * PX_PER_COL
    x = x + jitter * np.random.default_rng(0).standard_normal(len(x))
    dep = 127 - col if mirrored else col
    bc = [f"S{i:03d}-1" for i in range(len(col))]
    (root / "counts.csv").write_text(",G1\n" + "".join(f"{b},{i}\n" for i, b in enumerate(bc)))
    rows = [f"{b},1,{r},{c},{yy},{xx}" for b, r, c, xx, yy in zip(bc, row, dep, x, y, strict=True)]
    (root / "spatial" / "tissue_positions_list.csv").write_text("\n".join(rows) + "\n")
    (root / "spatial" / "scalefactors_json.json").write_text(json.dumps({"spot_diameter_fullres": 25.0}))
    return root, col


def _read(root: Path, **kwargs):
    return visium(root, dataset_id="S1", counts_file="counts.csv", delimiter=",", first_column_names=True, **kwargs)


def test_a_mirrored_deposit_is_refused_as_it_is(tmp_path: Path) -> None:
    root, _ = _deposit(tmp_path, mirrored=True)
    with pytest.raises(ValueError, match="not on a Visium v1/v2 array"):
        _read(root)


def test_the_mirror_restores_the_array_and_keeps_the_deposited_column(tmp_path: Path) -> None:
    root, col = _deposit(tmp_path, mirrored=True)
    sdata = _read(root, array_col_mirrored=True)
    t = sdata["table"]
    assert t.obs["array_col"].tolist() == col.tolist()
    assert t.obs["array_col_deposited"].tolist() == (127 - col).tolist()
    assert t.uns["spatialdata_io"]["array_col_mirrored"] == {"rule": "array_col = 127 - array_col_deposited"}
    # the spots are 55 µm wide at 0.4 px per µm, from the corrected array
    assert sdata.shapes["S1"]["radius"].iloc[0] == pytest.approx(55 / 2 * PX_PER_COL / 50)
    sdata.write(tmp_path / "s.zarr")


def test_the_mirror_on_a_deposit_that_isnt_mirrored_is_refused(tmp_path: Path) -> None:
    root, _ = _deposit(tmp_path, mirrored=False)
    with pytest.raises(ValueError, match="not on a Visium v1/v2 array"):
        _read(root, array_col_mirrored=True)


def test_a_corrected_lattice_that_doesnt_fit_the_pixels_is_refused(tmp_path: Path) -> None:
    root, _ = _deposit(tmp_path, mirrored=True, jitter=0.4 * PX_PER_COL)  # spots off the lattice by ~0.4 columns
    with pytest.raises(ValueError, match="don't fit the corrected array"):
        _read(root, array_col_mirrored=True)


def test_a_column_outside_the_array_is_refused(tmp_path: Path) -> None:
    root, _ = _deposit(tmp_path, mirrored=True)
    f = root / "spatial" / "tissue_positions_list.csv"
    lines = f.read_text().splitlines()
    parts = lines[0].split(",")
    parts[3] = "130"
    f.write_text("\n".join([",".join(parts), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="0 to 127"):
        _read(root, array_col_mirrored=True)
