"""visium(array_reference=...): array positions from the barcode, for deposits that number them mirrored."""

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


def _deposit(
    root: Path, *, flip_col: bool = False, flip_row: bool = False, jitter: float = 0.0
) -> tuple[Path, np.ndarray, np.ndarray]:
    (root / "spatial").mkdir(parents=True)
    col, row = _lattice()
    x, y = 1000 + col * PX_PER_COL, 500 + row * 1.74 * PX_PER_COL
    x = x + jitter * np.random.default_rng(0).standard_normal(len(x))
    dep_col, dep_row = (127 - col if flip_col else col), (77 - row if flip_row else row)
    bc = [f"S{i:03d}" for i in range(len(col))]
    (root / "counts.csv").write_text(",G1\n" + "".join(f"{b}-1,{i}\n" for i, b in enumerate(bc)))
    pos = [f"{b}-1,1,{r},{c},{yy},{xx}" for b, r, c, xx, yy in zip(bc, dep_row, dep_col, x, y, strict=True)]
    (root / "spatial" / "tissue_positions_list.csv").write_text("\n".join(pos) + "\n")
    (root / "spatial" / "scalefactors_json.json").write_text(json.dumps({"spot_diameter_fullres": 25.0}))
    ref = ["barcode,array_row,array_col"] + [f"{b},{r},{c}" for b, r, c in zip(bc, row, col, strict=True)]
    (root / "ref.csv").write_text("\n".join(ref) + "\n")
    return root, col, row


def _read(root: Path, **kwargs):
    return visium(root, dataset_id="S1", counts_file="counts.csv", delimiter=",", first_column_names=True, **kwargs)


def test_a_mirrored_deposit_is_refused_as_it_is(tmp_path: Path) -> None:
    root, *_ = _deposit(tmp_path, flip_col=True)
    with pytest.raises(ValueError, match="not on a Visium v1/v2 array"):
        _read(root)


@pytest.mark.parametrize(
    ("flip_col", "flip_row"), [(True, False), (False, True), (True, True)], ids=["col", "row", "both"]
)
def test_the_reference_restores_the_array_and_keeps_the_deposited_values(
    tmp_path: Path, flip_col: bool, flip_row: bool
) -> None:
    root, col, row = _deposit(tmp_path, flip_col=flip_col, flip_row=flip_row)
    sdata = _read(root, array_reference="ref.csv")
    t = sdata["table"]
    assert t.obs["array_col"].tolist() == col.tolist() and t.obs["array_row"].tolist() == row.tolist()
    assert t.obs["array_col_deposited"].tolist() == (127 - col if flip_col else col).tolist()
    assert t.obs["array_row_deposited"].tolist() == (77 - row if flip_row else row).tolist()
    assert t.uns["spatialdata_io"]["array_reference"] == {"file": "ref.csv", "n_spots_differing": len(col)}
    assert sdata.shapes["S1"]["radius"].iloc[0] == pytest.approx(55 / 2 * PX_PER_COL / 50)
    sdata.write(tmp_path / "s.zarr")


def test_a_normal_deposit_differs_nowhere(tmp_path: Path) -> None:
    root, *_ = _deposit(tmp_path)
    assert (
        _read(root, array_reference="ref.csv")["table"].uns["spatialdata_io"]["array_reference"]["n_spots_differing"]
        == 0
    )


def test_a_barcode_missing_from_the_reference_is_refused(tmp_path: Path) -> None:
    root, *_ = _deposit(tmp_path, flip_col=True)
    f = root / "ref.csv"
    f.write_text("\n".join(f.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="1 barcodes are not in ref.csv"):
        _read(root, array_reference="ref.csv")


def _shift_one(root: Path, cols: float) -> None:
    """Move the first spot ``cols`` column steps along x in the deposited positions."""
    f = root / "spatial" / "tissue_positions_list.csv"
    lines = f.read_text().splitlines()
    *head, y, x = lines[0].split(",")
    lines[0] = ",".join([*head, y, str(float(x) + cols * PX_PER_COL)])
    f.write_text("\n".join(lines) + "\n")


def test_positions_that_dont_fit_the_reference_are_refused(tmp_path: Path) -> None:
    root, *_ = _deposit(tmp_path, flip_col=True)
    _shift_one(root, 0.95)  # nearer the midpoint (1.0) to the next array position than to its own
    with pytest.raises(ValueError, match="don't fit the reference array"):
        _read(root, array_reference="ref.csv")


def test_space_ranger_distortion_up_to_its_measured_range_fits(tmp_path: Path) -> None:
    # 9 Space Ranger deposits (GSE310073, GSE325755, GSE271077): max 0.38 to 0.63 column steps off an affine fit
    root, *_ = _deposit(tmp_path, flip_col=True)
    _shift_one(root, 0.6)
    assert _read(root, array_reference="ref.csv")["table"].n_obs == 36
