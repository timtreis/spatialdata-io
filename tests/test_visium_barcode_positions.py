"""visium(barcode_coordinates=...) places the spots of a counts-only deposit from Space Ranger's slide barcode lists."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from spatialdata_io import visium
from tests.test_visium_barcodes import _respell
from tests.test_visium_protein import _space_ranger

# barcode -> (col, row), 1-based, as in spaceranger's lib/python/cellranger/barcodes/visium-v<N>_coordinates.txt
_V12 = {"AAAC": (1, 1), "AAAG": (3, 1), "AAAT": (2, 2), "AACA": (5, 3)}
_V34 = {"CCCA": (1, 1), "CCCG": (3, 1), "CCCT": (2, 2)}


def _whitelists(root: Path) -> Path:
    root.mkdir()
    for name, coords in (("visium-v1", _V12), ("visium-v2", _V12), ("visium-v3", _V34), ("visium-v4", _V34)):
        rows = [f"{b}\t{c}\t{r}" for b, (c, r) in coords.items()]
        (root / f"{name}_coordinates.txt").write_text("\n".join(rows) + "\n")
    return root


def _counts_only(tmp_path: Path, barcodes: list[str] | None = None) -> Path:
    root = _space_ranger(tmp_path / "S1")
    shutil.rmtree(root / "spatial")  # GEO: the matrix only
    return _respell(root, barcodes) if barcodes else root


def test_spots_are_placed_from_the_slide_barcode_list(tmp_path: Path) -> None:
    sdata = visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"))
    table = sdata["table"]
    assert list(table.obs["array_col"]) == [0, 2, 1] and list(table.obs["array_row"]) == [0, 0, 1]
    circles = sdata.shapes["S1"]
    xy = np.column_stack([circles.geometry.x, circles.geometry.y])
    np.testing.assert_allclose(xy, [[0, 0], [100, 0], [50, 50 * np.sqrt(3)]])  # µm, 100 µm between neighbours
    np.testing.assert_allclose(circles["radius"], 27.5)
    assert not sdata.images
    rec = table.uns["spatialdata_io"]["positions_from_barcodes"]
    assert rec["whitelists"] == ["visium-v1", "visium-v2"]
    assert rec["frame"] == "array, orientation vs tissue unknown"
    assert rec["in_tissue"] == "filtered matrix (assumed spaceranger call)"


def test_the_positions_equal_tissue_positions(tmp_path: Path) -> None:
    deposit = _space_ranger(tmp_path / "S1")
    ref = visium(deposit)["table"].obs[["array_row", "array_col"]]
    shutil.rmtree(deposit / "spatial")
    got = visium(deposit, barcode_coordinates=_whitelists(tmp_path / "bc"))["table"].obs[["array_row", "array_col"]]
    assert (got.to_numpy() == [[0, 0], [0, 2], [1, 1]]).all() and ref.index.equals(got.index)


def test_barcodes_of_two_slide_families_are_refused(tmp_path: Path) -> None:
    root = _counts_only(tmp_path, ["AAAC-1", "AAAG-1", "CCCT-1"])
    with pytest.raises(ValueError, match="no single slide family holds all 3 barcodes"):
        visium(root, barcode_coordinates=_whitelists(tmp_path / "bc"))


def test_an_unlisted_barcode_is_refused(tmp_path: Path) -> None:
    root = _counts_only(tmp_path, ["AAAC-1", "AAAG-1", "GGGG-1"])
    with pytest.raises(ValueError, match="no single slide family holds all 3 barcodes"):
        visium(root, barcode_coordinates=_whitelists(tmp_path / "bc"))


def test_a_matrix_of_every_slide_spot_is_refused(tmp_path: Path) -> None:
    root = _counts_only(tmp_path, ["CCCA-1", "CCCG-1", "CCCT-1"])  # the whole v3/v4 list: a raw matrix
    with pytest.raises(ValueError, match="hold all 3 spots of the slide: a raw matrix"):
        visium(root, barcode_coordinates=_whitelists(tmp_path / "bc"))


def test_a_declared_rename_is_undone_first(tmp_path: Path) -> None:
    root = _counts_only(tmp_path, ["Sample1_AAAC-1", "Sample1_AAAG-1", "Sample1_AAAT-1"])
    table = visium(root, barcode_coordinates=_whitelists(tmp_path / "bc"), barcode_rule={"strip_prefix": "Sample1_"})[
        "table"
    ]
    assert list(table.obs_names) == ["AAAC-1", "AAAG-1", "AAAT-1"]
    assert list(table.obs["barcode_deposited"]) == ["Sample1_AAAC-1", "Sample1_AAAG-1", "Sample1_AAAT-1"]


def test_a_deposit_with_tissue_positions_keeps_them(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has tissue_positions"):
        visium(_space_ranger(tmp_path / "S1"), barcode_coordinates=_whitelists(tmp_path / "bc"))


def test_an_image_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no image is registered"):
        visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"), fullres_image_file="x.tif")


def test_no_scale_factor_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spatialdata._logging import logger

    monkeypatch.setattr(logger, "propagate", True)  # spatialdata's logger does not reach caplog otherwise
    visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"))
    assert "scale factors" not in caplog.text
