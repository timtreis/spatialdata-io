"""Tests for the Stereo-seq GEM reader: same bins as stereoseq_gef on the same rows, cells as DNB-square unions."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from spatialdata import read_zarr

from spatialdata_io import stereoseq_gef, stereoseq_gem
from tests.test_stereoseq_gef import BIN1_ROWS, GENES, write_tissue_gef

_HEADER = "#FileFormat=GEMv0.1\n#SortedBy=None\n#BinSize=1\n#STOmicsChip=CHIP\n#OffsetX=3\n#OffsetY=4\n"


def _write_gem(path: Path, rows: list[tuple], cells: bool = False) -> Path:
    cols = "geneID\tx\ty\tMIDCount\tExonCount" + ("\tCellID" if cells else "")
    lines = [_HEADER + cols] + ["\t".join(map(str, r)) for r in rows]
    text = "\n".join(lines) + "\n"
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)
    return path


@pytest.mark.parametrize("name", ["GSM1_CHIP.tissue.gem", "GSM1_CHIP.tissue.gem.gz"])
def test_bins_match_the_gef_reader_on_the_same_rows(tmp_path: Path, name: str) -> None:
    gef = write_tissue_gef(tmp_path / "GSM1_CHIP.tissue.gef", BIN1_ROWS, GENES, attrs={"resolution": [500]})
    # ExonCount: the count minus 1, so a bin can have MIDCount but no exon count
    gem = _write_gem(tmp_path / name, [(g, x, y, c, c - 1) for g, x, y, c in BIN1_ROWS])
    a, b = stereoseq_gef(gef, bin_size=2)["table"], stereoseq_gem(gem, bin_size=2)["table"]
    b = b[:, list(a.var_names)]
    np.testing.assert_array_equal(b.X.toarray(), a.X.toarray())
    np.testing.assert_array_equal(b.obsm["spatial"], a.obsm["spatial"])
    assert (b.obs[["array_row", "array_col"]].to_numpy() == a.obs[["array_row", "array_col"]].to_numpy()).all()
    assert b.X.sum() == sum(c for *_, c in BIN1_ROWS)  # every MIDCount kept
    assert b.layers["exon"].sum() == sum(c - 1 for *_, c in BIN1_ROWS)  # and every ExonCount
    uns = b.uns["spatialdata_io"]
    assert (uns["reader"], uns["resolution_nm"], uns["resolution_source"]) == ("stereoseq_gem", 500, "platform_default")
    assert uns["gem_header"]["OffsetX"] == "3" and uns["gem_header"]["STOmicsChip"] == "CHIP"


def test_cells_are_the_convex_hull_of_their_dnb_squares(tmp_path: Path) -> None:
    rows = [  # cell 7: an L of 3 DNBs (gene A twice on one DNB); cell 9: one DNB
        ("A", 10, 10, 2, 1, 7),
        ("B", 10, 10, 1, 1, 7),
        ("A", 11, 10, 3, 3, 7),
        ("A", 10, 11, 1, 0, 7),
        ("B", 20, 20, 5, 5, 9),
    ]
    sdata = stereoseq_gem(cellbin_gem=_write_gem(tmp_path / "GSM1_CHIP.cellbin.gem", rows, cells=True))
    table, cells = sdata["table"], sdata["CHIP_cell_boundaries"]
    assert list(table.obs["cell_id"]) == [7, 9] and list(table.obs["dnbCount"]) == [3, 1]
    np.testing.assert_array_equal(table[:, ["A", "B"]].X.toarray(), [[6, 1], [0, 5]])
    np.testing.assert_array_equal(table[:, ["A", "B"]].layers["exon"].toarray(), [[4, 1], [0, 5]])
    # the L's convex hull: its 2 x 2 bounding square minus the half square at the free corner
    assert [g.area for g in cells.geometry] == [3.5, 1.0] and set(cells.geom_type) == {"Polygon"}
    assert table.uns["spatialdata_io"]["cell_geometry"] == "convex hull of DNB squares"
    np.testing.assert_allclose(table.obsm["spatial"][0], [10 + 1 / 3 + 0.5, 10 + 1 / 3 + 0.5])
    sdata.write(tmp_path / "c.zarr")
    assert read_zarr(tmp_path / "c.zarr")["table"].n_obs == 2


def test_rejections(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        stereoseq_gem()
    gem = _write_gem(tmp_path / "GSM1_CHIP.tissue.gem", [("A", 1, 1, 1, 1)])
    with pytest.raises(ValueError, match="no CellID"):
        stereoseq_gem(cellbin_gem=gem)


def test_gem_with_gene_name_column_and_no_header(tmp_path: Path) -> None:
    # sddb_5bfeslslkv: "geneName x y MIDCount", no #header lines and no ExonCount
    rows = [("Gnai3", 170, 8242, 1), ("Gnai3", 171, 8242, 3), ("Cd8a", 170, 8243, 2)]
    path = tmp_path / "S.TissueCut.gem"
    path.write_text("geneName\tx\ty\tMIDCount\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    table = stereoseq_gem(path, bin_size=2)["table"]
    assert sorted(table.var_names) == ["Cd8a", "Gnai3"] and table.X.sum() == 6


def test_gem_with_the_older_midcounts_column(tmp_path: Path) -> None:
    # GSE264321: an older SAW GEM, "geneID x y MIDCounts", no #header lines
    rows = [("Gnai3", 170, 8242, 1), ("Gnai3", 171, 8242, 3), ("Cd8a", 170, 8243, 2)]
    path = tmp_path / "control_3.txt.gz"
    path.write_bytes(
        gzip.compress(("geneID\tx\ty\tMIDCounts\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows)).encode())
    )
    table = stereoseq_gem(path, bin_size=2)["table"]
    assert sorted(table.var_names) == ["Cd8a", "Gnai3"] and table.X.sum() == 6


def test_a_stated_resolution_scales_the_bins_and_is_recorded(tmp_path: Path) -> None:
    from spatialdata.transformations import get_transformation

    gem = _write_gem(tmp_path / "GSM1_CHIP.gem", [(g, x, y, c, c) for g, x, y, c in BIN1_ROWS])
    sdata = stereoseq_gem(gem, bin_size=2, resolution_nm=700, resolution_source="paper: 0.7 um pitch")
    uns = sdata["table"].uns["spatialdata_io"]
    assert (uns["resolution_nm"], uns["resolution_source"], uns["bin_size_um"]) == (700, "paper: 0.7 um pitch", 1.4)
    region = sdata["table"].uns["spatialdata_attrs"]["region"]
    assert region == "CHIP_square_001p4um"
    assert get_transformation(sdata.shapes[region], "global").scale.tolist() == [0.7, 0.7]


@pytest.mark.parametrize(
    "kwargs", [{"resolution_nm": 700}, {"resolution_source": "paper"}, {"resolution_nm": 0, "resolution_source": "x"}]
)
def test_a_resolution_needs_its_source_and_must_be_positive(tmp_path: Path, kwargs: dict) -> None:
    gem = _write_gem(tmp_path / "GSM1_CHIP.gem", [(g, x, y, c, c) for g, x, y, c in BIN1_ROWS])
    with pytest.raises(ValueError, match="resolution"):
        stereoseq_gem(gem, bin_size=2, **kwargs)


def test_a_fractional_resolution_keeps_its_scale(tmp_path: Path) -> None:
    """Nova-ST: 728 GEM units = 25 µm, so one unit is 25000 / 728 nm (34.34 nm, not 34)."""
    from spatialdata.transformations import get_transformation

    gem = _write_gem(tmp_path / "GSM1_CHIP.gem", [(g, x, y, c, c) for g, x, y, c in BIN1_ROWS])
    sdata = stereoseq_gem(gem, bin_size=728, resolution_nm=25000 / 728, resolution_source="728 units = 25 um")
    region = sdata["table"].uns["spatialdata_attrs"]["region"]
    assert region == "CHIP_square_025um"
    assert get_transformation(sdata.shapes[region], "global").scale[0] == pytest.approx(25 / 728)
    assert sdata["table"].uns["spatialdata_io"]["bin_size_um"] == pytest.approx(25.0)
