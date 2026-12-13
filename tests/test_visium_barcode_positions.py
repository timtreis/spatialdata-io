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


def test_whole_slide_keeps_every_spot_without_in_tissue(tmp_path: Path) -> None:
    root = _counts_only(tmp_path, ["CCCA-1", "CCCG-1", "CCCT-1"])  # GSE205354: all 4992 spots, no tissue call
    table = visium(root, barcode_coordinates=_whitelists(tmp_path / "bc"), whole_slide=True)["table"]
    assert table.n_obs == 3 and "in_tissue" not in table.obs
    assert table.uns["spatialdata_io"]["positions_from_barcodes"]["in_tissue"].startswith("not deposited (whole slide)")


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


def test_an_image_without_a_loupe_alignment_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="an image needs `loupe_alignment`"):
        visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"), fullres_image_file="x.tif")


def test_no_scale_factor_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spatialdata._logging import logger

    monkeypatch.setattr(logger, "propagate", True)  # spatialdata's logger does not reach caplog otherwise
    visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"))
    assert "scale factors" not in caplog.text


def _loupe(root: Path, dots: bool = True, ome_um_per_px: float | None = None) -> None:
    """A Loupe alignment json and its H&E tif: 60 px between neighbouring spots (0.6 px/µm), fiducials as dark dots."""
    import json

    import tifffile

    img = np.full((400, 400, 3), 220, np.uint8)
    fiducials = [(x, y) for x in (40, 360) for y in (40, 200, 360)]
    yy, xx = np.mgrid[:400, :400]
    if dots:
        for x, y in fiducials:
            img[np.hypot(xx - x, yy - y) <= 10] = 60
    oligo = [
        {"row": r - 1, "col": c - 1, "imageX": 100 + (c - 1) * 30.0, "imageY": 100 + (r - 1) * 52.0}
        | ({"tissue": True} if b != "AACA" else {})
        for b, (c, r) in _V12.items()
    ]
    fid = [{"imageX": float(x), "imageY": float(y), "dia": 20.0} for x, y in fiducials]
    (root / "align.json").write_text(json.dumps({"oligo": oligo, "fiducial": fid}))
    meta = {"PhysicalSizeX": ome_um_per_px, "PhysicalSizeY": ome_um_per_px} if ome_um_per_px else None
    tifffile.imwrite(root / "he.tif", img, ome=bool(meta), metadata=meta, photometric="rgb")


def test_a_loupe_alignment_places_the_spots_in_the_image(tmp_path: Path) -> None:
    root = _counts_only(tmp_path)
    _loupe(root, ome_um_per_px=1 / 0.6)
    sdata = visium(
        root,
        fullres_image_file="he.tif",
        barcode_coordinates=_whitelists(tmp_path / "bc"),
        loupe_alignment="align.json",
    )
    circles = sdata.shapes["S1"]
    np.testing.assert_allclose(
        np.column_stack([circles.geometry.x, circles.geometry.y]), [[100, 100], [160, 100], [130, 152]]
    )
    np.testing.assert_allclose(circles["radius"], 27.5 * 0.6)  # 55 µm from the 60 px spot spacing
    assert list(sdata.images) == ["S1_full_image"]
    rec = sdata["table"].uns["spatialdata_io"]["positions_from_barcodes"]
    assert rec["frame"] == "he.tif pixels (Loupe alignment)"
    loupe = rec["loupe_alignment"]
    assert loupe["reason"] is None and loupe["n_tissue_differing"] == 0 and loupe["fiducial_contrast"] > 0.5
    assert loupe["pixel_size"].startswith("image 1.66")


@pytest.mark.parametrize(
    ("dots", "ome", "reason"),
    [(False, None, "fiducials don't land on the image's dots"), (True, 2.0, "image pixel size 2.0 µm")],
)
def test_a_loupe_alignment_that_fails_a_check_leaves_the_spots_in_the_array_frame(
    tmp_path: Path, dots: bool, ome: float | None, reason: str
) -> None:
    root = _counts_only(tmp_path)
    _loupe(root, dots=dots, ome_um_per_px=ome)
    sdata = visium(
        root,
        fullres_image_file="he.tif",
        barcode_coordinates=_whitelists(tmp_path / "bc"),
        loupe_alignment="align.json",
    )
    assert not sdata.images
    rec = sdata["table"].uns["spatialdata_io"]["positions_from_barcodes"]
    assert rec["frame"] == "array, orientation vs tissue unknown" and rec["loupe_alignment"]["reason"].startswith(
        reason
    )


def test_without_an_ome_pixel_size_the_spot_spacing_gives_it(tmp_path: Path) -> None:
    root = _counts_only(tmp_path)
    _loupe(root)
    sdata = visium(
        root,
        fullres_image_file="he.tif",
        barcode_coordinates=_whitelists(tmp_path / "bc"),
        loupe_alignment="align.json",
    )
    assert sdata["table"].uns["spatialdata_io"]["positions_from_barcodes"]["loupe_alignment"]["pixel_size"] == (
        "pixel size from array pitch"
    )


def test_a_loupe_alignment_needs_the_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="`loupe_alignment` needs"):
        visium(_counts_only(tmp_path), barcode_coordinates=_whitelists(tmp_path / "bc"), loupe_alignment="align.json")
