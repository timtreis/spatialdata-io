"""cell_table(spacing_um=...): a derived pixel size is checked against the measured centroid spacing (Slide-seq)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spatialdata_io import cell_table

SOURCE = "derived: bead spacing measured, Stickels 2021 camera/objective"


def _beads(tmp_path: Path, step_px: float) -> Path:
    # a square bead grid: every bead's nearest neighbour is one step away
    i, j = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    xy = np.c_[i.ravel(), j.ravel()] * step_px + 100
    rows = [f"b{k},{x:.2f},{y:.2f},{k % 3},1" for k, (x, y) in enumerate(xy)]
    p = tmp_path / "beads.csv"
    p.write_text("barcode,xcoord,ycoord,G1,G2\n" + "\n".join(rows) + "\n")
    return p


def _read(p: Path, **kw):
    return cell_table(p, unit="px", pixel_size=0.65, x="xcoord", y="ycoord", **kw)


def test_spacing_inside_the_window_is_kept_and_recorded(tmp_path: Path) -> None:
    t = _read(_beads(tmp_path, 15.4), spacing_um=(8, 13), pixel_size_source=SOURCE)["table"]
    meta = t.uns["spatialdata_io"]["coordinates"]
    assert meta["pixel_size_source"] == SOURCE
    (check,) = meta["spacing_check"].values()
    assert check["median_nn_um"] == pytest.approx(15.4 * 0.65, abs=0.01)
    assert check["window_um"] == [8, 13]


@pytest.mark.parametrize("step_px", [10.0, 25.0])
def test_spacing_outside_the_window_is_refused_with_the_measured_value(tmp_path: Path, step_px: float) -> None:
    with pytest.raises(ValueError, match=rf"median nearest-neighbour distance {step_px * 0.65:.2f} µm"):
        _read(_beads(tmp_path, step_px), spacing_um=(8, 13))


def test_no_window_no_check(tmp_path: Path) -> None:
    meta = _read(_beads(tmp_path, 25.0))["table"].uns["spatialdata_io"]["coordinates"]
    assert "spacing_check" not in meta and "pixel_size_source" not in meta
