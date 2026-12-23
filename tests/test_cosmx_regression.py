"""CosmX reader regression tests with synthetic fixtures.

Fixture matrix (derived from real data):

  Fixture A — "new-style" (lymph/tonsil-like)
    px+mm FOV positions, flip_y=False, .csv.gz files, uppercase FOV column,
    Morphology2D images, single modality, TWO ADJACENT FOVs

  Fixture B — "old-style px-only" (hippocampus-like)
    px-only FOV positions, flip_y=True, .csv (uncompressed), lowercase fov
    column, Morphology2D images, single modality, TWO NON-ADJACENT FOVs

  Fixture C — "old-style mm-only" (pancreas-like)
    mm-only positions, flip_y=True, extra columns (Slide, ROI, Order),
    CellLabels TIFFs instead of Morphology2D, single modality, SINGLE FOV

After standardization, ALL fixtures should produce the same normalized
SpatialData structure.

Run:  pixi run -e dev-py313 python -m pytest tests/test_cosmx_regression.py -v
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
COSMX_PIXEL_SIZE = 0.120280945
MM_TO_PX = 1000.0 / COSMX_PIXEL_SIZE
# The reader places FOVs with the run's own FOV size (the first FOV image header, else the largest local px), so a
# fixture's TIFFs, FOV positions and local px share one FOV size. Real current-camera FOVs are 4256 x 4256 px; the
# fixtures use 256 px for fast TIFFs. TestFovSize reads 4256 x 4256 and 5472 x 3648 px runs.
TIFF_FOV_SIZE = 256
FOV_SIZE = TIFF_FOV_SIZE
N_CHANNELS = 3
N_CELLS_PER_FOV = 5
N_GENES = 10


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _tiff_description() -> str:
    """JSON that _get_cosmx_morphology_coords can parse via regex."""
    return json.dumps(
        {
            "ChannelOrder": "BGU",
            "MorphologyKit": {
                "MorphologyReagents": [
                    {"BiologicalTarget": "Histone", "Fluorophore": {"ChannelId": "B"}},
                    {"BiologicalTarget": "DNA", "Fluorophore": {"ChannelId": "G"}},
                    {"BiologicalTarget": "rRNA", "Fluorophore": {"ChannelId": "U"}},
                ]
            },
        }
    )


def _write_morphology_tiff(path: Path, n_channels: int = N_CHANNELS, fov_size: int = FOV_SIZE):
    """Write a multi-page TIFF that dask_image.imread reads as (C, Y, X)."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    desc = _tiff_description()
    data = np.random.default_rng(0).integers(0, 65535, (n_channels, fov_size, fov_size), dtype=np.uint16)
    tifffile.imwrite(str(path), data, description=desc, photometric="minisblack")


def _write_asymmetric_morphology_tiff(path: Path, n_channels: int = N_CHANNELS, fov_size: int = TIFF_FOV_SIZE):
    """Morphology TIFF whose top half (100) differs from its bottom half (200),
    so a vertical flip is detectable by comparing top- vs bottom-row means.
    """
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((n_channels, fov_size, fov_size), dtype=np.uint16)
    data[:, : fov_size // 2, :] = 100
    data[:, fov_size // 2 :, :] = 200
    tifffile.imwrite(str(path), data, description=_tiff_description(), photometric="minisblack")


def _write_cell_label_tiff(path: Path, n_cells: int = N_CELLS_PER_FOV, fov_size: int = TIFF_FOV_SIZE):
    """Write a CellLabels TIFF with small blocks of unique cell IDs."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((fov_size, fov_size), dtype=np.uint16)
    block = fov_size // (n_cells + 2)
    for cid in range(1, n_cells + 1):
        y0, y1 = cid * block, cid * block + block
        x0, x1 = cid * block, cid * block + block
        data[y0:y1, x0:x1] = cid
    tifffile.imwrite(str(path), data)


def _write_csv(path: Path, df: pd.DataFrame, compress: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip" if compress else None)


def _make_polygon_rows(fov: int, cell_id: int, cx: float, cy: float, r: float = FOV_SIZE / 85, n_pts: int = 6):
    """Hexagon vertices for one cell in LOCAL coordinates."""
    rows = []
    for i in range(n_pts):
        angle = 2 * math.pi * i / n_pts
        rows.append(
            {
                "fov": fov,
                "cellID": cell_id,
                "x_local_px": cx + r * math.cos(angle),
                "y_local_px": cy + r * math.sin(angle),
            }
        )
    return rows


def _make_polygon_df(fov_positions: dict[int, tuple[float, float]], n_cells: int = N_CELLS_PER_FOV):
    """Build polygon CSV with both local and global coords.

    fov_positions: {fov_id: (x_global_px, y_global_px)}
    """
    rows = []
    spacing = FOV_SIZE / (n_cells + 1)
    for fov, (x_off, y_off) in fov_positions.items():
        for cid in range(1, n_cells + 1):
            cx_local = spacing * cid
            cy_local = spacing * cid
            for pt in _make_polygon_rows(fov, cid, cx_local, cy_local):
                pt["x_global_px"] = pt["x_local_px"] + x_off
                pt["y_global_px"] = pt["y_local_px"] + y_off
                rows.append(pt)
    return pd.DataFrame(rows)


def _make_expr_mat(fovs: list[int], n_cells: int = N_CELLS_PER_FOV, n_genes: int = N_GENES):
    rows = []
    rng = np.random.default_rng(42)
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    for fov in fovs:
        for cid in range(1, n_cells + 1):
            row = {"fov": fov, "cell_ID": cid}
            for g in gene_names:
                row[g] = int(rng.integers(0, 100))
            rows.append(row)
    return pd.DataFrame(rows)


def _make_metadata(fovs: list[int], n_cells: int = N_CELLS_PER_FOV):
    rows = []
    rng = np.random.default_rng(42)
    for fov in fovs:
        for cid in range(1, n_cells + 1):
            rows.append(
                {
                    "fov": fov,
                    "cell_ID": cid,
                    "Area": float(rng.uniform(50, 500)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fixture A: new-style, TWO ADJACENT FOVs
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def fixture_a(tmp_path_factory) -> Path:
    """px+mm, Morphology2D, .csv.gz. FOVs 1 & 2 are side-by-side."""
    root = tmp_path_factory.mktemp("fixture_a")
    prefix = "S0"
    fovs = [1, 2]

    # Adjacent: FOV 2 is directly right of FOV 1
    fov_pos = {1: (0.0, 0.0), 2: (float(FOV_SIZE), 0.0)}
    x_mm = {f: x / MM_TO_PX for f, (x, _) in fov_pos.items()}
    y_mm = {f: y / MM_TO_PX for f, (_, y) in fov_pos.items()}

    fov_df = pd.DataFrame(
        {
            "FOV": fovs,
            "x_global_px": [fov_pos[f][0] for f in fovs],
            "y_global_px": [fov_pos[f][1] for f in fovs],
            "x_global_mm": [x_mm[f] for f in fovs],
            "y_global_mm": [y_mm[f] for f in fovs],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv.gz", fov_df, compress=True)
    _write_csv(root / f"{prefix}_exprMat_file.csv.gz", _make_expr_mat(fovs), compress=True)
    _write_csv(root / f"{prefix}_metadata_file.csv.gz", _make_metadata(fovs), compress=True)
    _write_csv(root / f"{prefix}-polygons.csv.gz", _make_polygon_df(fov_pos), compress=True)

    morph = root / "Morphology2D"
    for fov in fovs:
        _write_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF", fov_size=TIFF_FOV_SIZE)

    return root


# ---------------------------------------------------------------------------
# Fixture B: old-style px-only, TWO NON-ADJACENT FOVs
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def fixture_b(tmp_path_factory) -> Path:
    """px-only → flip_y=True, .csv, lowercase fov. FOVs 1 & 5 are spaced apart."""
    root = tmp_path_factory.mktemp("fixture_b")
    prefix = "Run5642_S3_Quarter"
    fovs = [1, 5]

    # Non-adjacent: FOV 5 is 3 FOV-widths away
    fov_pos = {1: (0.0, 0.0), 5: (3.0 * FOV_SIZE, 2.0 * FOV_SIZE)}

    fov_df = pd.DataFrame(
        {
            "fov": fovs,
            "x_global_px": [fov_pos[f][0] for f in fovs],
            "y_global_px": [fov_pos[f][1] for f in fovs],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv", fov_df)
    _write_csv(root / f"{prefix}_exprMat_file.csv", _make_expr_mat(fovs))
    _write_csv(root / f"{prefix}_metadata_file.csv", _make_metadata(fovs))
    _write_csv(root / f"{prefix}-polygons.csv", _make_polygon_df(fov_pos))

    morph = root / "Morphology2D"
    for fov in fovs:
        _write_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF", fov_size=TIFF_FOV_SIZE)

    return root


# ---------------------------------------------------------------------------
# Fixture C: mm-only, SINGLE FOV, CellLabels instead of Morphology2D
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def fixture_c(tmp_path_factory) -> Path:
    """mm-only → flip_y=True, extra columns, CellLabels dir, single FOV."""
    root = tmp_path_factory.mktemp("fixture_c")
    prefix = "Pancreas"
    fovs = [1]

    x_mm_val = 1.0
    y_mm_val = 2.0
    fov_pos = {1: (x_mm_val * MM_TO_PX, y_mm_val * MM_TO_PX)}

    fov_df = pd.DataFrame(
        {
            "Slide": ["S1"],
            "X_mm": [x_mm_val],
            "Y_mm": [y_mm_val],
            "Z_mm": [0.0],
            "ZOffset_mm": [0.0],
            "ROI": [1],
            "FOV": fovs,
            "Order": fovs,
            "Run_Tissue_name": ["tissue"],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv", fov_df)
    _write_csv(root / f"{prefix}_exprMat_file.csv", _make_expr_mat(fovs))
    _write_csv(root / f"{prefix}_metadata_file.csv", _make_metadata(fovs))
    _write_csv(root / f"{prefix}-polygons.csv", _make_polygon_df(fov_pos))

    labels_dir = root / "CellLabels"
    for fov in fovs:
        _write_cell_label_tiff(labels_dir / f"CellLabels_F{fov:03d}.tif")

    return root


# ---------------------------------------------------------------------------
# Fixture MM: multimodal (RNA + Protein), prefix-based (V2-style), SINGLE FOV
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def fixture_multimodal(tmp_path_factory) -> Path:
    """Two modality prefixes (``S0RNA`` / ``S0Protein``) → base id ``S0`` →
    triggers the multimodal (``_cosmx_multi``) dispatch. px-only (flip_y=True),
    single FOV. Morphology is asymmetric (top 100 / bottom 200) so the image
    flip is detectable. The RNA modality carries the shared spatial files
    (it's chosen as the label modality because it has polygons).
    """
    root = tmp_path_factory.mktemp("fixture_mm")
    fovs = [1]
    fov_pos = {1: (0.0, 0.0)}

    for prefix in ("S0RNA", "S0Protein"):
        _write_csv(root / f"{prefix}_exprMat_file.csv", _make_expr_mat(fovs))
        _write_csv(root / f"{prefix}_metadata_file.csv", _make_metadata(fovs))

    # Shared spatial files live with the RNA (label) modality.
    fov_df = pd.DataFrame(
        {
            "fov": fovs,
            "x_global_px": [fov_pos[f][0] for f in fovs],  # px-only → flip_y=True
            "y_global_px": [fov_pos[f][1] for f in fovs],
        }
    )
    _write_csv(root / "S0RNA_fov_positions_file.csv", fov_df)
    _write_csv(root / "S0RNA-polygons.csv", _make_polygon_df(fov_pos))

    morph = root / "Morphology2D"
    for fov in fovs:
        _write_asymmetric_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF")

    return root


# ---------------------------------------------------------------------------
# shared sdio fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def sdio():
    import spatialdata_io as _sdio

    return _sdio


def _read(sdio, path: Path, **kw):
    """Read a fixture with sensible defaults for fast testing."""
    # synthetic fixtures have no CellLabels + centroids to decide the raster orientation from: state it
    defaults = {"n_workers": 1, "read_transcripts": False, "flip_image": True}
    defaults.update(kw)
    return sdio.cosmx(path, **defaults)


# ═══════════════════════════════════════════════════════════════════════════
# 1. DISCOVERY
# ═══════════════════════════════════════════════════════════════════════════


class TestDatasetDiscovery:
    def test_fixture_a(self, fixture_a):
        from spatialdata_io.readers.cosmx._discovery import _set_up_cosmx_dataset_for_conversion

        ds = _set_up_cosmx_dataset_for_conversion(fixture_a)
        assert ds.dataset_id == "S0"
        assert ds.fov_positions_file is not None
        assert ds.polygons_file is not None
        assert ds.exprMat_file is not None
        assert ds.metadata_file is not None
        assert ds.morphology_2d_dir is not None
        assert ds.modalities is None


# ═══════════════════════════════════════════════════════════════════════════
# 2. FOV POSITIONS
# ═══════════════════════════════════════════════════════════════════════════


class TestFovPositions:
    def test_mm_only_flip_and_conversion(self, fixture_c):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs

        fl = _read_fov_locs(fixture_c / "Pancreas_fov_positions_file.csv")
        assert fl["flip_y"].all()
        assert fl["xmin"].iloc[0] > 1000  # mm→px conversion

    def test_all_produce_standard_columns(self, fixture_a, fixture_b, fixture_c):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs

        paths = [
            fixture_a / "S0_fov_positions_file.csv.gz",
            fixture_b / "Run5642_S3_Quarter_fov_positions_file.csv",
            fixture_c / "Pancreas_fov_positions_file.csv",
        ]
        for p in paths:
            assert _read_fov_locs(p)[["xmax", "ymax"]].isna().all().all()  # no FOV size given
            fl = _read_fov_locs(p, fov_size=(FOV_SIZE, FOV_SIZE))
            for col in ("xmin", "ymin", "xmax", "ymax", "flip_y"):
                assert col in fl.columns, f"{p.name} missing {col}"
            assert (fl["xmax"] > fl["xmin"]).all()
            assert (fl["ymax"] > fl["ymin"]).all()

    def test_missing_fov_raises(self, fixture_a):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs

        with pytest.raises(KeyError):
            _read_fov_locs(fixture_a / "S0_fov_positions_file.csv.gz", fovs=[99])


class TestMicrons:
    """``_pixel_size_um`` order: argument > fov_positions > tiff > spec (current-camera geometry only) > unknown."""

    @staticmethod
    def _dataset(root: Path, *, mm: bool = False, morph=None, raw=None, labels=None):
        """A px-only (or px+mm) positions file plus optional FOV TIFFs given as ``(shape, ImPixelSize_nm)``."""
        import tifffile

        from spatialdata_io.readers.cosmx._discovery import _set_up_cosmx_dataset_for_conversion

        root.mkdir(parents=True, exist_ok=True)
        fov_df = pd.DataFrame({"fov": [1, 2], "x_global_px": [0.0, 4256.0], "y_global_px": [0.0, 0.0]})
        if mm:
            fov_df["x_global_mm"] = fov_df["x_global_px"] / MM_TO_PX
            fov_df["y_global_mm"] = fov_df["y_global_px"] / MM_TO_PX
        _write_csv(root / "S0_fov_positions_file.csv", fov_df)
        for sub, spec in (("Morphology2D", morph), ("RawMorphologyImages", raw), ("CellLabels", labels)):
            if spec is None:
                continue
            shape, nm = spec
            (root / sub).mkdir()
            desc = None if nm is None else json.dumps({"ChannelOrder": "B", "ImPixelSize_nm": nm})
            name = "CellLabels_F001.tif" if sub == "CellLabels" else "20240101_S0_F00001.TIF"
            tifffile.imwrite(root / sub / name, shape=shape, dtype="uint8", description=desc)
        return _set_up_cosmx_dataset_for_conversion(root)

    @staticmethod
    def _tables(x_max: float, y_max: float) -> dict:
        import anndata as ad

        obs = pd.DataFrame({"CenterX_local_px": [10.0, x_max], "CenterY_local_px": [y_max, 20.0]})
        return {"cell_data": ad.AnnData(obs=obs)}

    def test_pixel_size_from_px_and_mm_columns(self, fixture_a, sdio):
        from spatialdata.transformations import get_transformation

        from spatialdata_io.readers.cosmx._io import COSMX_PIXEL_SIZE

        sdata = _read(sdio, fixture_a)
        assert sdata.attrs["cosmx"]["pixel_size_source"] == "fov_positions"
        assert sdata.attrs["cosmx"]["pixel_size_um"] == pytest.approx(COSMX_PIXEL_SIZE, rel=1e-6)
        for _, name, element in sdata.gen_spatial_elements():
            to_px = get_transformation(element, "global").to_affine_matrix(("x", "y"), ("x", "y"))
            to_um = get_transformation(element, "microns").to_affine_matrix(("x", "y"), ("x", "y"))
            np.testing.assert_allclose(to_um[:2], to_px[:2] * COSMX_PIXEL_SIZE, err_msg=name)

    def test_off_spec_fov_positions_warns(self, tmp_path, caplog):
        from spatialdata_io.readers.cosmx._discovery import _set_up_cosmx_dataset_for_conversion
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        pd.DataFrame({"fov": [1, 2], "x_global_px": [100, 4356], "x_global_mm": [0.1, 0.1 + 4256 * 0.18e-3]}).to_csv(
            tmp_path / "S0_fov_positions_file.csv", index=False
        )
        with caplog.at_level("WARNING"):
            px = _pixel_size_um(_set_up_cosmx_dataset_for_conversion(tmp_path), {})
        assert px == {"pixel_size_um": pytest.approx(0.18), "pixel_size_source": "fov_positions"}
        assert "off the CosMx spec" in caplog.text

    def test_argument_overrides_every_source(self, tmp_path):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        ds = self._dataset(tmp_path, mm=True, morph=((4256, 4256), 120.280945))
        assert _pixel_size_um(ds, self._tables(4249, 4248), 0.18) == {
            "pixel_size_um": 0.18,
            "pixel_size_source": "argument",
        }

    def test_fov_positions_before_tiff(self, tmp_path):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        ds = self._dataset(tmp_path, mm=True, morph=((8, 8), 180.0))
        assert _pixel_size_um(ds, {}) == {
            "pixel_size_um": pytest.approx(COSMX_PIXEL_SIZE),
            "pixel_size_source": "fov_positions",
        }

    @pytest.mark.parametrize("sub", ["morph", "raw"])
    def test_tiff_im_pixel_size(self, tmp_path, sub):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        ds = self._dataset(tmp_path, **{sub: ((8, 8), 120.280945)})
        assert _pixel_size_um(ds, {}) == {"pixel_size_um": pytest.approx(0.120280945), "pixel_size_source": "tiff"}

    def test_tiff_zero_on_current_camera_falls_through_to_spec(self, tmp_path):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        ds = self._dataset(tmp_path, raw=((4256, 4256), 0))
        assert _pixel_size_um(ds, {}) == {"pixel_size_um": COSMX_PIXEL_SIZE, "pixel_size_source": "spec"}

    def test_tiff_zero_on_old_camera_is_unknown(self, tmp_path, caplog):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        # the zenodo 11108209 Run5469 geometry: 5472 x 3648 px FOVs, ImPixelSize_nm = 0, px-only positions
        ds = self._dataset(tmp_path, raw=((3648, 5472), 0), labels=((3648, 5472), None))
        with caplog.at_level("WARNING"):
            assert _pixel_size_um(ds, self._tables(4249, 4248)) == {
                "pixel_size_um": None,
                "pixel_size_source": "unknown",
            }
        assert "FOV image 5472 x 3648 px (20240101_S0_F00001.TIF)" in caplog.text

    def test_cell_labels_shape_gives_spec(self, tmp_path):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        ds = self._dataset(tmp_path, labels=((4256, 4256), None))
        assert _pixel_size_um(ds, self._tables(5464, 3644))["pixel_size_source"] == "spec"

    @pytest.mark.parametrize(
        ("x_max", "y_max", "source"),
        [
            (4249, 4248, "spec"),
            (4000, 4256, "spec"),
            (5464, 3644, "unknown"),
            (3999, 4248, "unknown"),
            (4257, 4100, "unknown"),
        ],
    )
    def test_local_px_extent_without_images(self, tmp_path, x_max, y_max, source):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        assert _pixel_size_um(self._dataset(tmp_path), self._tables(x_max, y_max))["pixel_size_source"] == source

    def test_no_geometry_is_unknown(self, tmp_path, caplog):
        from spatialdata_io.readers.cosmx._reader import _pixel_size_um

        with caplog.at_level("WARNING"):
            assert _pixel_size_um(self._dataset(tmp_path), {})["pixel_size_source"] == "unknown"
        assert "no FOV image and no CenterX/Y_local_px columns" in caplog.text

    def test_unknown_read_has_no_microns_and_argument_restores_it(self, fixture_b, sdio, caplog):
        from spatialdata.transformations import get_transformation

        # fixture_b: px-only positions and 256 x 256 px morphology TIFFs without ImPixelSize_nm
        with caplog.at_level("WARNING"):
            sdata = _read(sdio, fixture_b)
        assert sdata.attrs["cosmx"] == {
            "pixel_size_um": None,
            "pixel_size_source": "unknown",
            "fov_size_px": [256, 256],
            "fov_size_source": "fov_image",
            "orientation": "fov_positions_px",
            "orientation_reason": "Run5642_S3_Quarter_fov_positions_file.csv gives px only; FOVs placed at its px, "
            "local px unflipped",
        }
        assert "microns" not in sdata.coordinate_systems
        assert "FOV image 256 x 256 px" in caplog.text

        sdata = _read(sdio, fixture_b, pixel_size_um=0.18)
        assert sdata.attrs["cosmx"] == {
            "pixel_size_um": 0.18,
            "pixel_size_source": "argument",
            "fov_size_px": [256, 256],
            "fov_size_source": "fov_image",
            "orientation": "fov_positions_px",
            "orientation_reason": "Run5642_S3_Quarter_fov_positions_file.csv gives px only; FOVs placed at its px, "
            "local px unflipped",
        }
        for _, name, element in sdata.gen_spatial_elements():
            to_px = get_transformation(element, "global").to_affine_matrix(("x", "y"), ("x", "y"))
            to_um = get_transformation(element, "microns").to_affine_matrix(("x", "y"), ("x", "y"))
            np.testing.assert_allclose(to_um[:2], to_px[:2] * 0.18, err_msg=name)

    def test_multimodal_argument(self, fixture_multimodal, sdio):
        sdata = _read(sdio, fixture_multimodal, pixel_size_um=0.18)
        assert sdata.attrs["cosmx"] == {
            "pixel_size_um": 0.18,
            "pixel_size_source": "argument",
            "fov_size_px": [TIFF_FOV_SIZE, TIFF_FOV_SIZE],
            "fov_size_source": "fov_image",
            "orientation": "fov_positions_px",
            "orientation_reason": "S0RNA_fov_positions_file.csv gives px only; FOVs placed at its px, local px unflipped",
        }
        assert "microns" in sdata.coordinate_systems


# ═══════════════════════════════════════════════════════════════════════════
# 3. HEADER MATCHING (no I/O)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 4. GLOBAL CELL ID (no I/O)
# ═══════════════════════════════════════════════════════════════════════════


class TestGlobalCellId:
    def test_formula(self):
        base = 6
        df = pd.DataFrame({"fov": [1, 1, 2, 2], "cell_ID": [0, 5, 0, 3]})
        gids = df["fov"] * base * (df["cell_ID"] > 0).astype(int) + df["cell_ID"]
        assert gids.tolist() == [0, 11, 0, 15]

    def test_prescan_prevents_crash(self, tmp_path):
        """max_cell_id pre-scan should prevent ValueError when elements
        have different max cell_IDs.
        """
        from spatialdata_io.readers.cosmx._reader import CosMxDatasetReader, _prescan_max_cell_id

        # Create two CSVs: polygons with max cell_ID=10, expr with max=20
        poly_csv = tmp_path / "poly.csv"
        expr_csv = tmp_path / "expr.csv"
        poly_csv.write_text("fov,cell_ID,x,y\n1,10,0,0\n")
        expr_csv.write_text("fov,cell_ID,Gene_0\n1,20,5\n")

        class FakeDataset:
            polygons_file = poly_csv
            exprMat_file = expr_csv
            metadata_file = None

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        _prescan_max_cell_id(reader, FakeDataset(), fov_set=None)
        assert reader.max_cell_id == 20, "Should lock to the global max across all files"

        # Now calling global_cell_id with cell_ID=20 should NOT crash
        real_reader = CosMxDatasetReader.__new__(CosMxDatasetReader)
        real_reader.max_cell_id = reader.max_cell_id
        gid = real_reader.global_cell_id(pd.DataFrame({"fov": [1], "cell_ID": [20]}))
        assert gid.iloc[0] == 1 * 21 + 20

    def test_prescan_prefers_integer_cell_ID_over_string_cell_id(self, tmp_path):
        """AtoMx metadata files carry both ``cell_id`` (string ``c_1_51_1``, earlier in the header) and
        ``cell_ID`` (the integer per-FOV id); the pre-scan must read ``cell_ID``, not crash on ``cell_id``.
        """
        from spatialdata_io.readers.cosmx._reader import _prescan_max_cell_id

        meta_csv = tmp_path / "meta.csv"
        meta_csv.write_text("fov,Area,cell_id,cell_ID\n51,10,c_1_51_7,7\n51,12,c_1_51_9,9\n")

        class FakeDataset:
            polygons_file = None
            exprMat_file = None
            metadata_file = meta_csv

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        _prescan_max_cell_id(reader, FakeDataset(), fov_set=None)
        assert reader.max_cell_id == 9

    def test_prescan_reads_atomx_only_cell_id(self, tmp_path):
        """A metadata file with only the AtoMx string ``cell_id`` (GSM9170946) counts by its numeric cell part."""
        from spatialdata_io.readers.cosmx._reader import _prescan_max_cell_id

        meta_csv = tmp_path / "meta.csv"
        meta_csv.write_text("fov,Area,cell_id\n9,10,c_1_9_99\n9,12,c_1_9_120\n")

        class FakeDataset:
            polygons_file = None
            exprMat_file = None
            metadata_file = meta_csv

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        _prescan_max_cell_id(reader, FakeDataset(), fov_set=None)
        assert reader.max_cell_id == 120  # numeric, not the string max 'c_1_9_99'

    def test_prescan_matches_aliased_id_and_fov_columns(self, tmp_path):
        """The pre-scan must honour the same column aliases as the header
        canonicaliser. A polygon CSV using ``object_id``/``roi`` (instead of
        ``cell_ID``/``fov``) must still contribute its max — otherwise an
        orphan (segmented-only) cell with the highest per-FOV id is missed and
        max_cell_id is mis-locked. The old hardcoded ("cell_ID", "cellID")
        match would skip this file entirely.
        """
        from spatialdata_io.readers.cosmx._reader import _prescan_max_cell_id

        poly_csv = tmp_path / "poly.csv"
        expr_csv = tmp_path / "expr.csv"
        # Orphan id 30 lives only in the polygons, under aliased headers. The
        # fov-2 id=99 row must be excluded once we restrict to FOV 1 — which
        # only works if the aliased ``roi`` column is resolved too.
        poly_csv.write_text("roi,object_id,x,y\n1,30,0,0\n2,99,0,0\n")
        expr_csv.write_text("fov,cell_ID,Gene_0\n1,20,5\n")

        class FakeDataset:
            polygons_file = poly_csv
            exprMat_file = expr_csv
            metadata_file = None

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        _prescan_max_cell_id(reader, FakeDataset(), fov_set={1})
        assert reader.max_cell_id == 30

    def test_prescan_warns_instead_of_silently_dropping_a_file(self, tmp_path, caplog):
        """A file that exists but has no recognizable cell-ID column must be
        surfaced (warning), not silently swallowed — a silent drop in a pre-scan
        that establishes the max_cell_id invariant hides the exact schema
        mismatch that mis-locks the max.
        """
        import logging

        from spatialdata._logging import logger as sd_logger

        from spatialdata_io.readers.cosmx._reader import _prescan_max_cell_id

        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("fov,mystery,x,y\n1,7,0,0\n")

        class FakeDataset:
            polygons_file = bad_csv
            exprMat_file = None
            metadata_file = None

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        # spatialdata's logger does not propagate to the root logger caplog
        # attaches to, so enable it for the duration of this assertion.
        prev_propagate = sd_logger.propagate
        sd_logger.propagate = True
        try:
            with caplog.at_level(logging.WARNING):
                _prescan_max_cell_id(reader, FakeDataset(), fov_set=None)
        finally:
            sd_logger.propagate = prev_propagate

        assert reader.max_cell_id is None
        assert any("cell_ID" in rec.getMessage() for rec in caplog.records)


# ═══════════════════════════════════════════════════════════════════════════
# 4b. TILE CLIPPING HELPER
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# 4c. TRANSCRIPT PLACEMENT (local-coord; replaces the old fov_shift / +4256)
# ═══════════════════════════════════════════════════════════════════════════


class TestTranscriptPlacement:
    """Transcripts must be placed with the SAME per-FOV local->grid mapping as
    polygons, so they co-register by construction (issue #39 / #18).
    """

    _fov_locs = pd.DataFrame(
        {
            "xmin": [0.0, 4256.0],
            "ymin": [0.0, 0.0],
            "xmax": [4256.0, 8512.0],
            "ymax": [4256.0, 4256.0],
            "flip_y": [False, False],
        },
        index=pd.Index([1, 2], name="fov"),
    )

    def _df(self):
        return pd.DataFrame(
            {
                "fov": [1, 2],
                "x_local_px": [10.0, 20.0],
                "y_local_px": [100.0, 200.0],
                # raw global deliberately bogus to prove it is NOT used
                "x_global_px": [-9e9, -9e9],
                "y_global_px": [-9e9, -9e9],
            }
        )

    def test_flip_matches_polygon_formula(self):
        from spatialdata_io.readers.cosmx._io import place_local_in_fov_grid

        fov_locs = self._fov_locs.copy()
        fov_locs["flip_y"] = [True, True]
        out = place_local_in_fov_grid(self._df(), fov_locs)
        # flip: y = y0 + y_local
        assert out["x_global_px"].tolist() == [10.0, 4256.0 + 20.0]
        assert out["y_global_px"].tolist() == [100.0, 200.0]

    @pytest.mark.parametrize("flip", [True, False])
    def test_dask_path_matches_pandas(self, flip):
        """Regression: the real transcript path runs on a Dask DataFrame (CSV is
        converted to Parquet, then read lazily). A prior rewrite expressed the
        flip as ``y_local.where(fov.map(flip_dict), ...)`` — on Dask,
        ``Series.map(dict)`` is object dtype and ``where`` rejects a non-bool
        condition, crashing every ``read_labels=True`` read. The synthetic tests
        only covered the pandas path, so it slipped through. Assert the Dask path
        runs AND yields the same numbers as pandas.
        """
        import dask.dataframe as dd

        from spatialdata_io.readers.cosmx._io import place_local_in_fov_grid

        fov_locs = self._fov_locs.copy()
        fov_locs["flip_y"] = [flip, flip]

        pdf = self._df()
        expect = place_local_in_fov_grid(pdf, fov_locs)

        ddf = dd.from_pandas(pdf, npartitions=2)
        out = place_local_in_fov_grid(ddf, fov_locs)
        # must be lazy (not eagerly computed to pandas) and must not have raised
        assert hasattr(out, "compute"), "expected a Dask DataFrame back"
        got = out.compute()
        assert got["x_global_px"].tolist() == expect["x_global_px"].tolist()
        assert got["y_global_px"].tolist() == expect["y_global_px"].tolist()


def _lookup_centres(raster, fov_locs, fov, n_cells, ox, oy):
    """Place one transcript at each cell's local block-centre via
    ``place_local_in_fov_grid`` and read the label *raster* there; the returned
    list holds the raster value under each cell's centre (``-1`` if off-canvas).
    """
    from spatialdata_io.readers.cosmx._io import place_local_in_fov_grid

    block = FOV_SIZE // (n_cells + 2)
    centres = [c * block + block // 2 for c in range(1, n_cells + 1)]
    placed = place_local_in_fov_grid(
        pd.DataFrame({"fov": [fov] * n_cells, "x_local_px": centres, "y_local_px": centres}),
        fov_locs,
    )
    col = np.round(placed["x_global_px"].to_numpy() - ox).astype(int)
    row = np.round(placed["y_global_px"].to_numpy() - oy).astype(int)
    H, W = raster.shape[-2:]
    ib = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    # int64: label rasters are unsigned (uint16/uint32) and NumPy 2 refuses the -1 sentinel there.
    hit = raster[np.clip(row, 0, H - 1), np.clip(col, 0, W - 1)].astype(np.int64)
    return np.where(ib, hit, -1).tolist()


class TestLabelTranscriptCoRegistration:
    """CellLabels-TIFF rasters must co-register with transcripts placed via
    ``place_local_in_fov_grid``.

    Regression for the stitcher tile-flip bug (#39): the CellLabels stitcher
    flipped each tile by ``flip_y`` (``do_flip = flip_image or flip_y``), but
    transcripts with ``flip_y=True`` are placed DIRECT (``y = y0 + y_local``) —
    so the raster ended up vertically mirrored relative to the points. Confirmed
    on pancreas (mm-only, the only real dataset with CellLabels TIFFs): the
    stitched-label lookup ``label[row, col] == global_cell_id`` was 0.8% direct /
    100% within-FOV-mirrored, and 100% / 0.8% after the fix.

    Earlier regression tests only exercised the pandas transcript path and the
    polygon-rasterized label path, so neither this flip nor the Dask ``.where``
    crash was covered. This test drives the CellLabels-TIFF stitcher and the
    transcript placement together and asserts they index the same cell.
    """

    @staticmethod
    def _stitch_and_lookup(tmp_path: Path, flip_y: bool):

        from spatialdata_io.readers.cosmx._stitching import _read_stitched_cell_labels_from_dir

        # The label tile height and the fov_locs ymax that placement flips about are the same FOV size.
        fov_size = FOV_SIZE
        n_cells = 5
        labels_dir = tmp_path / "CellLabels"
        _write_cell_label_tiff(labels_dir / "CellLabels_F001.tif", n_cells=n_cells, fov_size=fov_size)

        xmin, ymin = 1000.0, 2000.0  # non-zero origin to catch frame mistakes
        fov_locs = pd.DataFrame(
            {
                "xmin": [xmin],
                "ymin": [ymin],
                "xmax": [xmin + fov_size],
                "ymax": [ymin + fov_size],
                "flip_y": [flip_y],
            },
            index=pd.Index([1], name="fov"),
        )

        stitched, _, used = _read_stitched_cell_labels_from_dir(
            labels_dir,
            fov_locs.copy(),
            fovs={1},
            native_flipped=False,  # the synthetic tile stores local y top-down (as the pancreas export)
            n_workers=1,
            fov_local_to_global=None,
        )
        assert stitched is not None
        arr = np.asarray(stitched.compute() if hasattr(stitched, "compute") else stitched)
        ox, oy = float(used["xmin"].min()), float(used["ymin"].min())
        looked_up = _lookup_centres(arr, fov_locs, 1, n_cells, ox, oy)
        return looked_up, list(range(1, n_cells + 1))

    @pytest.mark.parametrize("flip_y", [True, False])
    def test_transcripts_hit_their_cell(self, tmp_path, flip_y):
        looked_up, expected = self._stitch_and_lookup(tmp_path, flip_y)
        assert looked_up == expected, (
            f"flip_y={flip_y}: each transcript placed from local coords must "
            f"index its own cell in the stitched CellLabels raster. Got "
            f"{looked_up}, expected {expected}. A mismatch means the label tile "
            f"flip and the transcript placement disagree (the #39 mirror bug)."
        )


class TestLabelTileFlip:
    """The legacy CellStatsDir stitcher places its tiles by the same rule as the others (``_tile_flip``)."""

    def test_cellstats_stitcher_coregisters_px_only(self, tmp_path):
        """End-to-end #41: the legacy CellStatsDir stitcher must co-register
        labels with transcripts on a px-only (flip_y=True) dataset.

        The synthetic tile stores local y top-down (``native_flipped=False``), so a
        flip_y=True FOV is placed unflipped.
        """
        from spatialdata_io.readers.cosmx._io import _read_fov_locs
        from spatialdata_io.readers.cosmx._stitching import stitch_segmentation_label_image

        prefix = "S0"
        fov = 1
        n_cells = N_CELLS_PER_FOV

        # px-only positions -> flip_y=True (the convention the bug affects)
        pos_file = tmp_path / f"{prefix}_fov_positions_file.csv"
        _write_csv(
            pos_file,
            pd.DataFrame(
                {
                    "fov": [fov],
                    "x_global_px": [1000.0],
                    "y_global_px": [2000.0],
                }
            ),
        )
        cs = tmp_path / "CellStatsDir"
        ci_file = cs / f"{prefix}_cell_info.csv"
        _write_csv(
            ci_file,
            pd.DataFrame(
                {
                    "fov": [fov] * n_cells,
                    "cellID": list(range(1, n_cells + 1)),
                }
            ),
        )
        _write_cell_label_tiff(cs / f"FOV{fov:03d}" / f"CellLabels_F{fov:03d}.tif", n_cells=n_cells, fov_size=FOV_SIZE)

        stitched, df = stitch_segmentation_label_image(
            path=tmp_path,
            fov_position_file=str(pos_file),
            cell_info_file=str(ci_file),
            dataset_id=prefix,
            native_flipped=False,
            n_workers=1,
            fovs={fov},
        )
        lab = np.asarray(stitched.compute() if hasattr(stitched, "compute") else stitched)

        # The stitcher returns only (labels, cell_info); re-read positions for the
        # global origin (xmin/ymin) — _snap_fov_grid zeroes only the raster origin.
        fov_locs = _read_fov_locs(pos_file)
        ox, oy = float(fov_locs.loc[fov, "xmin"]), float(fov_locs.loc[fov, "ymin"])
        gid = {int(r.cellID): int(r.global_cell_id) for r in df.itertuples()}
        hit = _lookup_centres(lab, fov_locs, fov, n_cells, ox, oy)
        expected = [gid[c] for c in range(1, n_cells + 1)]
        assert hit == expected, (
            f"cell_stats labels not co-registered with transcripts (#41): got {hit}, expected {expected}"
        )


class TestTranscriptAlignmentE2E:
    """End-to-end: transcript points must land on their cells' polygons in the
    output 'global' coordinate system, regardless of the global-frame offset
    (the scenario that used to trigger fov_shift).
    """

    @staticmethod
    def _build(root: Path, prefix: str, poly_y_offset: float) -> Path:
        """Dataset where polygon GLOBAL y sits *poly_y_offset* from the FOV
        position (e.g. -FOV_SIZE reproduces the old fov_shift trigger).
        Transcripts are written at each cell's local centroid.
        """
        fovs = [1, 2]
        fov_pos = {1: (0.0, 0.0), 2: (float(FOV_SIZE), 0.0)}
        x_mm = {f: x / MM_TO_PX for f, (x, _) in fov_pos.items()}
        y_mm = {f: y / MM_TO_PX for f, (_, y) in fov_pos.items()}
        fov_df = pd.DataFrame(
            {
                "FOV": fovs,
                "x_global_px": [fov_pos[f][0] for f in fovs],
                "y_global_px": [fov_pos[f][1] for f in fovs],
                "x_global_mm": [x_mm[f] for f in fovs],
                "y_global_mm": [y_mm[f] for f in fovs],
            }
        )
        _write_csv(root / f"{prefix}_fov_positions_file.csv.gz", fov_df, compress=True)
        _write_csv(root / f"{prefix}_exprMat_file.csv.gz", _make_expr_mat(fovs), compress=True)
        _write_csv(root / f"{prefix}_metadata_file.csv.gz", _make_metadata(fovs), compress=True)

        # polygons globalised with an arbitrary y offset
        poly_off = {f: (x, y + poly_y_offset) for f, (x, y) in fov_pos.items()}
        _write_csv(root / f"{prefix}-polygons.csv.gz", _make_polygon_df(poly_off), compress=True)

        # transcripts: one per cell at the cell's LOCAL centroid
        spacing = FOV_SIZE / (N_CELLS_PER_FOV + 1)
        rows = []
        for fov in fovs:
            ox, oy = poly_off[fov]
            for cid in range(1, N_CELLS_PER_FOV + 1):
                cl = spacing * cid
                rows.append(
                    {
                        "fov": fov,
                        "cell_ID": cid,
                        "x_local_px": cl,
                        "y_local_px": cl,
                        "x_global_px": cl + ox,
                        "y_global_px": cl + oy,
                        "target": f"Gene_{cid % 3}",
                    }
                )
        _write_csv(root / f"{prefix}_tx_file.csv.gz", pd.DataFrame(rows), compress=True)

        morph = root / "Morphology2D"
        for fov in fovs:
            _write_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF", fov_size=TIFF_FOV_SIZE)
        return root

    @staticmethod
    def _gy_extent(elem):
        import numpy as np
        from spatialdata.transformations import get_transformation

        t = get_transformation(elem, "global")
        m = t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        a, b = float(m[1, 1]), float(m[1, 2])
        try:  # points
            d = elem.compute()
            ys = np.asarray(d["y"], float)
            return a * ys.min() + b, a * ys.max() + b
        except AttributeError:  # shapes
            lo = float(elem.geometry.bounds["miny"].min())
            hi = float(elem.geometry.bounds["maxy"].max())
            return a * lo + b, a * hi + b

    @pytest.mark.parametrize("offset", [0.0, -FOV_SIZE, 3.0 * FOV_SIZE])
    def test_transcripts_overlap_polygons(self, sdio, tmp_path, offset):
        root = self._build(tmp_path, "TxAlign", offset)
        # keep cell polygons as shapes (don't rasterise) so we can compare
        sdata = sdio.cosmx(
            root, n_workers=1, read_transcripts=True, read_proteins=False, polygons_as_labels=False, flip_image=True
        )
        pts = next(iter(sdata.points.values()))
        shp = next(v for k, v in sdata.shapes.items() if "box" not in k.lower())
        p_lo, p_hi = self._gy_extent(pts)
        s_lo, s_hi = self._gy_extent(shp)
        # transcript y-extent must sit within the polygon y-extent (+margin),
        # i.e. no one-FOV-height drift regardless of the global offset
        margin = FOV_SIZE * 0.25
        assert p_lo >= s_lo - margin and p_hi <= s_hi + margin, (
            f"offset={offset}: points y[{p_lo:.0f},{p_hi:.0f}] not within polygons y[{s_lo:.0f},{s_hi:.0f}]"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5. POLYGON READING
# ═══════════════════════════════════════════════════════════════════════════


class TestPolygonReading:
    def test_valid_geometries(self, fixture_a):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs, _read_polygons_csv

        fl = _read_fov_locs(fixture_a / "S0_fov_positions_file.csv.gz", fov_size=(FOV_SIZE, FOV_SIZE))
        pdf = _read_polygons_csv(fixture_a / "S0-polygons.csv.gz", fov_locs=fl, fov_set={1}, use_polars=True)
        assert len(pdf) > 0
        assert pdf["geometry"].apply(lambda g: g.is_valid).all()

    def test_polygon_rows_follow_file_order(self, fixture_a):
        """Audit item 4: the polygon rows come out in the file's order, the same on every read."""
        import polars as pl

        from spatialdata_io.readers.cosmx._io import _read_fov_locs, _read_polygons_csv

        csv = fixture_a / "S0-polygons.csv.gz"
        fl = _read_fov_locs(fixture_a / "S0_fov_positions_file.csv.gz", fov_size=(FOV_SIZE, FOV_SIZE))
        reads = [_read_polygons_csv(csv, fov_locs=fl, use_polars=True)[["fov", "cell_ID"]] for _ in range(3)]
        cols = {c.lower(): c for c in pl.read_csv(csv, n_rows=0).columns}
        first = (
            pl.read_csv(csv).select(cols["fov"], cols.get("cell_id", cols.get("cellid"))).unique(maintain_order=True)
        )
        assert all(r.equals(reads[0]) for r in reads)
        assert reads[0].drop_duplicates().to_numpy().tolist() == first.to_numpy().tolist()

    def test_flip_y_still_valid(self, fixture_b):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs, _read_polygons_csv

        fl = _read_fov_locs(fixture_b / "Run5642_S3_Quarter_fov_positions_file.csv", fov_size=(FOV_SIZE, FOV_SIZE))
        pdf = _read_polygons_csv(
            fixture_b / "Run5642_S3_Quarter-polygons.csv", fov_locs=fl, fov_set={1}, use_polars=True
        )
        assert len(pdf) > 0
        assert pdf["geometry"].apply(lambda g: g.is_valid).all()

    def test_coords_finite(self, fixture_a):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs, _read_polygons_csv

        fl = _read_fov_locs(fixture_a / "S0_fov_positions_file.csv.gz", fov_size=(FOV_SIZE, FOV_SIZE))
        pdf = _read_polygons_csv(fixture_a / "S0-polygons.csv.gz", fov_locs=fl, fov_set={1, 2}, use_polars=True)
        for g in pdf["geometry"]:
            assert all(math.isfinite(v) for v in g.bounds)

    def test_cell_count_per_fov(self, fixture_a):
        from spatialdata_io.readers.cosmx._io import _read_fov_locs, _read_polygons_csv

        fl = _read_fov_locs(fixture_a / "S0_fov_positions_file.csv.gz", fov_size=(FOV_SIZE, FOV_SIZE))
        pdf = _read_polygons_csv(fixture_a / "S0-polygons.csv.gz", fov_locs=fl, fov_set={1}, use_polars=True)
        assert pdf["cell_ID"].nunique() == N_CELLS_PER_FOV

    def test_multi_polygon_cells_merged(self, tmp_path):
        """Cells with multiple polygon_index values are merged into MultiPolygon."""
        import shapely.geometry as sgeom

        from spatialdata_io.readers.cosmx._io import _read_polygons_csv

        # Build a polygon CSV where cell_ID=1 has TWO polygon parts
        spacing = FOV_SIZE / (N_CELLS_PER_FOV + 1)
        rows = []
        # Part 1 of cell 1
        for pt in _make_polygon_rows(1, 1, spacing, spacing, r=50.0):
            pt["polygon_index"] = 0
            rows.append(pt)
        # Part 2 of cell 1 (offset)
        for pt in _make_polygon_rows(1, 1, spacing + 200, spacing + 200, r=50.0):
            pt["polygon_index"] = 1
            rows.append(pt)
        # Cell 2 — single polygon
        for pt in _make_polygon_rows(1, 2, spacing * 2, spacing * 2, r=50.0):
            pt["polygon_index"] = 0
            rows.append(pt)

        poly_csv = tmp_path / "multi_poly.csv"
        _write_csv(poly_csv, pd.DataFrame(rows))

        fl = pd.DataFrame(
            {
                "xmin": [0.0],
                "ymin": [0.0],
                "xmax": [float(FOV_SIZE)],
                "ymax": [float(FOV_SIZE)],
            },
            index=[1],
        )
        fl.index.name = "fov"

        pdf = _read_polygons_csv(poly_csv, fov_locs=fl, fov_set={1}, use_polars=True)

        # Should have exactly 2 rows: one per cell
        assert len(pdf) == 2, f"Expected 2 rows (one per cell), got {len(pdf)}"
        assert set(pdf["cell_ID"]) == {1, 2}

        # Cell 1 should be a MultiPolygon, cell 2 a Polygon
        cell1 = pdf[pdf["cell_ID"] == 1].iloc[0]["geometry"]
        cell2 = pdf[pdf["cell_ID"] == 2].iloc[0]["geometry"]
        assert isinstance(cell1, sgeom.MultiPolygon), f"Expected MultiPolygon, got {type(cell1)}"
        assert len(cell1.geoms) == 2
        assert isinstance(cell2, sgeom.Polygon)


# ═══════════════════════════════════════════════════════════════════════════
# 6. END-TO-END NORMALIZED OUTPUT
# ═══════════════════════════════════════════════════════════════════════════


def _assert_normalized(sdata):
    """Invariants that must hold for ALL fixture outputs."""
    from spatialdata import SpatialData

    assert isinstance(sdata, SpatialData)

    # tables
    assert len(sdata.tables) > 0
    for _name, tbl in sdata.tables.items():
        assert tbl.n_obs > 0
        assert tbl.n_vars > 0
        assert "global_cell_id" in tbl.obs.columns
        assert (tbl.obs["global_cell_id"] != 0).all(), "background rows should be filtered"
        assert "region_key" in tbl.obs.columns
        # region_key is allowed to be categorical (spatialdata enforces it)
        for col in tbl.obs.columns:
            if col == "region_key":
                continue
            assert not isinstance(tbl.obs[col].dtype, pd.CategoricalDtype), f"categorical {col} will break zarr"

    # shapes
    assert len(sdata.shapes) > 0
    fov_box_keys = [k for k in sdata.shapes if "fov_box" in k]
    assert len(fov_box_keys) > 0


class TestNormalizedOutput:
    """All fixtures produce a standardized SpatialData after cosmx()."""

    def test_fixture_a_adjacent(self, sdio, fixture_a):
        """Two adjacent FOVs: images should stitch, labels/tables should align."""
        sdata = _read(sdio, fixture_a, fovs=[1, 2])
        _assert_normalized(sdata)
        assert len(sdata.images) > 0
        assert len(sdata.labels) > 0

    def test_fixture_b_non_adjacent(self, sdio, fixture_b):
        """Two non-adjacent FOVs: gap between FOVs should be handled."""
        sdata = _read(sdio, fixture_b, fovs=[1, 5])
        _assert_normalized(sdata)
        assert len(sdata.images) > 0
        assert len(sdata.labels) > 0

    def test_fixture_c_single_fov(self, sdio, fixture_c):
        """Single FOV with CellLabels (no Morphology2D)."""
        sdata = _read(sdio, fixture_c, fovs=[1], read_images=False)
        _assert_normalized(sdata)
        assert len(sdata.labels) > 0

    def test_single_fov_from_multi(self, sdio, fixture_a):
        """Selecting 1 FOV from a multi-FOV dataset should use F00001_ prefix."""
        sdata = _read(sdio, fixture_a, fovs=[1])
        _assert_normalized(sdata)
        all_names = list(sdata.images.keys()) + list(sdata.labels.keys()) + list(sdata.shapes.keys())
        assert any("F00001" in n for n in all_names), f"Expected F00001 prefix, got {all_names}"

    def test_polygons_as_shapes(self, sdio, fixture_a):
        """polygons_as_labels=False → shape elements contain cell polygons."""
        sdata = _read(sdio, fixture_a, fovs=[1, 2], polygons_as_labels=False)
        poly_keys = [k for k in sdata.shapes if "cells_polygons" in k]
        assert len(poly_keys) > 0
        gdf = sdata.shapes[poly_keys[0]]
        assert len(gdf) > 0
        assert gdf.geometry.is_valid.all()


# ═══════════════════════════════════════════════════════════════════════════
# 7. FOV PLACEMENT GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════


def _img_shape(sdata):
    """Get (C, Y, X) shape from the first image (may be DataTree or DataArray)."""
    img = next(iter(sdata.images.values()))
    # Image2DModel with scale_factors produces a DataTree
    if hasattr(img, "ds"):
        # xarray DataTree: base level is scale0
        arr = img["scale0"].ds["image"]
    elif hasattr(img, "shape"):
        arr = img
    else:
        # try to get the base resolution from the tree
        arr = img[list(img.keys())[0]].ds[list(img[list(img.keys())[0]].ds.keys())[0]]
    return tuple(arr.shape)


class TestLabelAnchoring:
    """Co-registration is label-anchored: the segmentation is the ground truth."""

    def test_segmented_but_unquantified_cell_kept(self, sdio, tmp_path):
        # A polygon with no expression row (cell 6, the highest cell_ID) is an
        # orphan. It must be KEPT in the labels (segmentation = ground truth) while
        # the table holds only the 5 quantified cells. Its high cell_ID also guards
        # the max_cell_id prescan, which must read the polygon 'cellID' column.
        import dask.array as da

        root = tmp_path / "orphan"
        root.mkdir()
        fov_pos = {1: (0.0, 0.0)}
        fov_df = pd.DataFrame(
            {"FOV": [1], "x_global_px": [0.0], "y_global_px": [0.0], "x_global_mm": [0.0], "y_global_mm": [0.0]}
        )
        _write_csv(root / "S0_fov_positions_file.csv.gz", fov_df, compress=True)
        _write_csv(root / "S0-polygons.csv.gz", _make_polygon_df(fov_pos, n_cells=6), compress=True)
        _write_csv(root / "S0_exprMat_file.csv.gz", _make_expr_mat([1], n_cells=5), compress=True)
        _write_csv(root / "S0_metadata_file.csv.gz", _make_metadata([1], n_cells=5), compress=True)

        # no FOV image and local px outside the current-camera range: the polygon label canvas needs a stated size
        sd = sdio.cosmx(
            root,
            fovs=[1],
            read_images=False,
            read_transcripts=False,
            read_proteins=False,
            n_workers=1,
            fov_size_px=(FOV_SIZE, FOV_SIZE),
        )
        lab = next(iter(sd.labels.values()))
        arr = lab.data if hasattr(lab, "data") else lab["scale0"]["image"].data
        n_label = int((np.asarray(da.unique(arr).compute()) != 0).sum())
        n_table = next(iter(sd.tables.values())).n_obs
        assert n_label == 6, f"labels must keep all 6 segmented cells (incl. the orphan), got {n_label}"
        assert n_table == 5, f"table must hold only the 5 quantified cells, got {n_table}"


def _camera_run(
    root: Path, w: int, h: int, cells: list[tuple[int, int]], *, labels: bool = True, pxmm: bool = False
) -> Path:
    """A px-only run (like zenodo 11108209 Run5469_S2) of two side-by-side ``w x h`` px FOVs.

    Each FOV has a cell at every local ``(x, y)`` in *cells*: a hexagon in the polygons file and, with *labels*, a
    60 px square in a ``CellLabels_F*.tif`` of shape ``(h, w)``. With *pxmm* the positions also list mm, so the FOVs
    are not flipped: local y is mirrored about the FOV height (``flip_y`` False).
    """
    import tifffile

    root.mkdir(parents=True, exist_ok=True)
    fovs, n = [1, 2], len(cells)
    pos = pd.DataFrame({"fov": fovs, "x_global_px": [0.0, float(w)], "y_global_px": [0.0, 0.0]})
    if pxmm:
        pos = pos.assign(x_global_mm=pos["x_global_px"] / MM_TO_PX, y_global_mm=pos["y_global_px"] / MM_TO_PX)
    _write_csv(root / "R_fov_positions_file.csv", pos)
    rows = [
        pt for f in fovs for cid, (cx, cy) in enumerate(cells, 1) for pt in _make_polygon_rows(f, cid, cx, cy, r=25.0)
    ]
    _write_csv(root / "R-polygons.csv", pd.DataFrame(rows))
    _write_csv(root / "R_exprMat_file.csv", _make_expr_mat(fovs, n_cells=n))
    centres = {"CenterX_local_px": [c[0] for c in cells] * 2, "CenterY_local_px": [c[1] for c in cells] * 2}
    _write_csv(root / "R_metadata_file.csv", _make_metadata(fovs, n_cells=n).assign(**centres))
    if labels:
        for f in fovs:
            arr = np.zeros((h, w), dtype=np.uint16)
            for cid, (cx, cy) in enumerate(cells, 1):
                arr[cy - 30 : cy + 30, cx - 30 : cx + 30] = cid
            (root / "CellLabels").mkdir(exist_ok=True)
            tifffile.imwrite(root / "CellLabels" / f"CellLabels_F{f:03d}.tif", arr)
    return root


# local (x, y) cell centres; the old-camera ones lie beyond x = 4256, where the fixed 4256 px tile cut them off
_OLD_CAMERA_CELLS = [(200, 200), (2000, 1800), (4500, 1000), (5300, 3500), (3000, 3400)]
_CURRENT_CAMERA_CELLS = [(200, 200), (2000, 1800), (4100, 1000), (4150, 4100), (3000, 3400)]


class TestFovSize:
    """The run's FOV size: the first FOV image header, else the largest local px; never the 4256 px spec size."""

    _KW = {"n_workers": 1, "read_images": False, "read_transcripts": False}

    @staticmethod
    def _boxes(sdata):
        boxes = next(v for k, v in sdata.shapes.items() if "fov_box" in k)
        return [tuple(round(b) for b in (g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])) for g in boxes.geometry]

    @staticmethod
    def _label_ids(sdata):
        import dask.array as da

        lab = next(iter(sdata.labels.values()))
        arr = lab.data if hasattr(lab, "data") else lab["scale0"]["image"].data
        return arr.shape, {int(i) for i in np.asarray(da.unique(arr).compute()) if i != 0}

    @pytest.mark.parametrize("polygons_as_labels", [True, False])
    def test_old_camera_run_keeps_every_cell(self, sdio, tmp_path, polygons_as_labels, caplog):
        root = _camera_run(tmp_path / "old", 5472, 3648, _OLD_CAMERA_CELLS)
        with caplog.at_level("WARNING"):
            sdata = sdio.cosmx(root, polygons_as_labels=polygons_as_labels, **self._KW, flip_image=True)
        assert sdata.attrs["cosmx"]["fov_size_px"] == [5472, 3648]
        assert sdata.attrs["cosmx"]["fov_size_source"] == "fov_image"
        table = sdata["cell_data"]
        assert table.n_obs == 2 * len(_OLD_CAMERA_CELLS)
        shape, ids = self._label_ids(sdata)
        assert set(table.obs["global_cell_id"].astype(int)) <= ids  # every cell, also those beyond x = 4256
        assert shape == (3648, 2 * 5472)
        assert self._boxes(sdata) == [(5472, 3648)] * 2
        assert "Forcing spec size" not in caplog.text and "not in the rasterised labels" not in caplog.text

    def test_old_camera_without_images_is_a_lower_bound(self, sdio, tmp_path):
        root = _camera_run(tmp_path / "old", 5472, 3648, _OLD_CAMERA_CELLS, labels=False)
        # the polygon label canvas needs an exact FOV size, which the local px maxima are not
        with pytest.raises(
            ValueError, match=r"only a lower bound.*polygon label canvas.*fov_size_px=\(width, height\)"
        ):
            sdio.cosmx(root, **self._KW, flip_image=True)
        # FOV boxes alone may use the lower bound: polygon vertices reach 5300 + 25 and 3500 + 25 * sin(60°) local px
        sdata = sdio.cosmx(root, polygons_as_labels=False, **self._KW, flip_image=True)
        assert sdata.attrs["cosmx"]["fov_size_source"] == "local_px_lower_bound"
        assert sdata.attrs["cosmx"]["fov_size_px"] == [5325, 3522]
        assert self._boxes(sdata) == [(5325, 3522)] * 2
        assert sdata["cell_data"].n_obs == 2 * len(_OLD_CAMERA_CELLS)
        # a stated size overrides everything
        sdata = sdio.cosmx(root, fov_size_px=(5472, 3648), **self._KW, flip_image=True)
        assert sdata.attrs["cosmx"]["fov_size_px"] == [5472, 3648]
        assert sdata.attrs["cosmx"]["fov_size_source"] == "argument"
        assert self._label_ids(sdata)[1] == set(sdata["cell_data"].obs["global_cell_id"].astype(int))

    def test_lower_bound_px_mm_polygons_raise(self, sdio, tmp_path):
        root = _camera_run(tmp_path / "old", 5472, 3648, _OLD_CAMERA_CELLS, labels=False, pxmm=True)
        with pytest.raises(ValueError, match="polygon y flip of px\\+mm FOVs"):
            sdio.cosmx(root, polygons_as_labels=False, **self._KW, flip_image=True)

    @staticmethod
    def _gid(sdata, fov: int, cell: int) -> int:
        obs = sdata["cell_data"].obs
        sel = (obs["fov"].astype(int) == fov) & (obs["cell_ID"].astype(int) == cell)
        return int(obs.loc[sel, "global_cell_id"].iloc[0])

    @staticmethod
    def _label_centre(sdata, gid: int) -> tuple[float, float]:
        """Global (x, y) of a cell's label pixels."""
        from spatialdata.transformations import get_transformation

        lab = next(iter(sdata.labels.values()))
        arr = np.asarray((lab.data if hasattr(lab, "data") else lab["scale0"]["image"].data).compute())
        rows, cols = np.nonzero(arr == gid)
        m = get_transformation(lab, "global").to_affine_matrix(("x", "y"), ("x", "y"))
        x, y, _ = m @ [cols.mean() + 0.5, rows.mean() + 0.5, 1.0]
        return float(x), float(y)

    @staticmethod
    def _polygon_centre(sdata, gid: int) -> tuple[float, float]:
        """Global (x, y) of a cell polygon's centroid."""
        from spatialdata.transformations import get_transformation

        shp = next(v for k, v in sdata.shapes.items() if "fov_box" not in k)
        g = shp.loc[gid].geometry.centroid
        m = get_transformation(shp, "global").to_affine_matrix(("x", "y"), ("x", "y"))
        x, y, _ = m @ [g.x, g.y, 1.0]
        return float(x), float(y)

    @pytest.mark.parametrize("pxmm", [True, False])
    def test_old_camera_cell_lands_at_its_local_px(self, sdio, tmp_path, pxmm):
        # cell 3 sits at local (4500, 1000) of FOV 2 (x0 = 5472): a px+mm FOV's y is Y_px - y_local (Y_px = 0 here, the
        # far y edge; GSM9170946), so a width / height swap would put it elsewhere. Polygons and CellLabels must both
        # land there. Old-camera px+mm deposits are unverified: the 27 measured were all 4256 px FOVs.
        root = _camera_run(tmp_path / "old", 5472, 3648, _OLD_CAMERA_CELLS, pxmm=pxmm)
        sdata = sdio.cosmx(root, polygons_as_labels=False, **self._KW)  # orientation decided from the CellLabels
        assert sdata.attrs["cosmx"]["fov_size_px"] == [5472, 3648]
        gid = self._gid(sdata, 2, 3)
        want = (5472 + 4500, -1000 if pxmm else 1000)
        for x, y in (self._label_centre(sdata, gid), self._polygon_centre(sdata, gid)):
            assert abs(x - want[0]) <= 1.5 and abs(y - want[1]) <= 1.5, (x, y, want)
        assert sdata["cell_data"].n_obs == 2 * len(_OLD_CAMERA_CELLS)

    @pytest.mark.parametrize("pxmm", [True, False])
    def test_current_camera_without_images_uses_4256(self, sdio, tmp_path, pxmm):
        # no FOV image, local px maxima in the T141 current-camera range 4000-4256: 4256 x 4256 px, as 7ea45a5 placed it
        cells = [(200, 200), (2000, 1800), (4100, 1000), (3000, 4050)]
        root = _camera_run(tmp_path / "cur", 4256, 4256, cells, labels=False, pxmm=pxmm)
        sdata = sdio.cosmx(root, polygons_as_labels=False, **self._KW, flip_image=True)
        assert sdata.attrs["cosmx"]["fov_size_px"] == [4256, 4256]
        assert sdata.attrs["cosmx"]["fov_size_source"] == "spec_current_camera_extent"
        assert self._boxes(sdata) == [(4256, 4256)] * 2
        x, y = self._polygon_centre(sdata, self._gid(sdata, 1, 3))
        assert abs(x - 4100) <= 1.5
        assert abs(y - (-1000 if pxmm else 1000)) <= 1.5, y  # px+mm: Y_px - y_local

    @pytest.mark.parametrize("pxmm", [True, False])
    def test_polygon_labels_land_on_their_polygons(self, sdio, tmp_path, pxmm):
        # the first polygon starts at local (175, 175), not at the FOV origin: the label canvas starts at the FOV
        # origin, so its translation must carry that offset as well as the polygon origin
        root = _camera_run(tmp_path / "cur", 4256, 4256, _CURRENT_CAMERA_CELLS, labels=False, pxmm=pxmm)
        sdata = sdio.cosmx(
            root, polygons_as_labels=True, keep_polygons_after_rasterize=True, **self._KW, flip_image=True
        )
        assert sdata.attrs["cosmx"]["fov_size_px"] == [4256, 4256]
        for gid in sdata["cell_data"].obs["global_cell_id"].astype(int):
            (lx, ly), (px, py) = self._label_centre(sdata, gid), self._polygon_centre(sdata, gid)
            assert abs(lx - px) <= 1 and abs(ly - py) <= 1, (gid, (lx, ly), (px, py))

    def test_fov_images_of_different_shapes_raise(self, sdio, tmp_path):
        import tifffile

        root = _camera_run(tmp_path / "mixed", 5472, 3648, _OLD_CAMERA_CELLS)
        tifffile.imwrite(root / "CellLabels" / "CellLabels_F002.tif", np.zeros((3000, 5000), dtype=np.uint16))
        with pytest.raises(ValueError, match=r"CellLabels differ in shape: 5000 x 3000 px .*; 5472 x 3648 px"):
            sdio.cosmx(root, **self._KW, flip_image=True)

    def test_tile_larger_than_the_stated_size_raises(self, sdio, tmp_path):
        root = _camera_run(tmp_path / "old", 5472, 3648, _OLD_CAMERA_CELLS)
        with pytest.raises(ValueError, match="larger than the run's FOV 4256x4256; placing it would crop the tile"):
            sdio.cosmx(root, fov_size_px=(4256, 4256), polygons_as_labels=False, **self._KW, flip_image=True)

    def test_planar_tiff_header_gives_height_and_width(self, tmp_path):
        import tifffile

        from spatialdata_io.readers.cosmx._reader import _header_hw

        p = tmp_path / "planar.tif"
        tifffile.imwrite(p, np.zeros((3, 40, 70), dtype=np.uint8), planarconfig="separate", photometric="rgb")
        assert _header_hw(p) == (40, 70)

    @pytest.mark.parametrize("polygons_as_labels", [True, False])
    def test_current_camera_run_unchanged(self, sdio, tmp_path, polygons_as_labels):
        # the same n_obs, label shape and FOV boxes as the fixed 4256 px reader (7ea45a5) gave on this run
        root = _camera_run(tmp_path / "cur", 4256, 4256, _CURRENT_CAMERA_CELLS)
        sdata = sdio.cosmx(root, polygons_as_labels=polygons_as_labels, **self._KW, flip_image=True)
        assert sdata.attrs["cosmx"]["fov_size_px"] == [4256, 4256]
        assert sdata["cell_data"].n_obs == 2 * len(_CURRENT_CAMERA_CELLS)
        shape, ids = self._label_ids(sdata)
        assert shape == (4256, 2 * 4256)
        assert ids == set(sdata["cell_data"].obs["global_cell_id"].astype(int))
        assert self._boxes(sdata) == [(4256, 4256)] * 2

    def test_no_geometry_raises(self, sdio, tmp_path):
        root = tmp_path / "bare"
        root.mkdir()
        _write_csv(
            root / "R_fov_positions_file.csv", pd.DataFrame({"fov": [1], "x_global_px": [0.0], "y_global_px": [0.0]})
        )
        _write_csv(root / "R_exprMat_file.csv", _make_expr_mat([1]))
        _write_csv(root / "R_metadata_file.csv", _make_metadata([1]))
        with pytest.raises(ValueError, match=r"CosMx FOV size unknown: no FOV image.*fov_size_px=\(width, height\)"):
            sdio.cosmx(root, n_workers=1, flip_image=True)
        # the tables alone need no FOV size
        kw = dict.fromkeys(
            ("read_images", "read_labels", "read_polygons", "read_transcripts", "add_fovs_as_shapes"), False
        )
        sdata = sdio.cosmx(root, n_workers=1, **kw, flip_image=True)
        assert sdata["cell_data"].n_obs == N_CELLS_PER_FOV
        assert sdata.attrs["cosmx"]["fov_size_px"] is None

    def test_cell_outside_labels_is_kept(self, sdio, tmp_path, caplog):
        # cell 6 is in the expression matrix but has no polygon: kept in the table, and logged
        root = tmp_path / "unseg"
        root.mkdir()
        fov_df = pd.DataFrame({"fov": [1], "x_global_px": [0.0], "y_global_px": [0.0]})
        _write_csv(root / "S0_fov_positions_file.csv", fov_df)
        _write_csv(root / "S0-polygons.csv", _make_polygon_df({1: (0.0, 0.0)}, n_cells=5))
        _write_csv(root / "S0_exprMat_file.csv", _make_expr_mat([1], n_cells=6))
        _write_csv(root / "S0_metadata_file.csv", _make_metadata([1], n_cells=6))
        with caplog.at_level("WARNING"):
            sdata = sdio.cosmx(root, fov_size_px=(FOV_SIZE, FOV_SIZE), **self._KW, flip_image=True)
        assert sdata["cell_data"].n_obs == 6
        assert "1 of 6 cell(s) are not in the rasterised labels; they are kept" in caplog.text

    def test_cell_without_metadata_is_kept(self, sdio, tmp_path, caplog):
        root = tmp_path / "nometa"
        root.mkdir()
        _write_csv(
            root / "S0_fov_positions_file.csv", pd.DataFrame({"fov": [1], "x_global_px": [0.0], "y_global_px": [0.0]})
        )
        _write_csv(root / "S0-polygons.csv", _make_polygon_df({1: (0.0, 0.0)}, n_cells=5))
        _write_csv(root / "S0_exprMat_file.csv", _make_expr_mat([1], n_cells=5))
        _write_csv(root / "S0_metadata_file.csv", _make_metadata([1], n_cells=4))
        with caplog.at_level("WARNING"):
            sdata = sdio.cosmx(root, fov_size_px=(FOV_SIZE, FOV_SIZE), **self._KW, flip_image=True)
        obs = sdata["cell_data"].obs
        assert len(obs) == 5
        assert obs["cell_ID"].astype(int).tolist() == [1, 2, 3, 4, 5]
        assert obs["Area"].isna().sum() == 1
        assert "1 of 5 exprMat cell(s) have no row in S0_metadata_file.csv" in caplog.text


class TestFovPlacement:
    """Verify stitching geometry for adjacent, non-adjacent, and single FOV."""

    def test_adjacent_stitched_width(self, sdio, fixture_a):
        """Two side-by-side FOVs → stitched canvas ≈ 2 * FOV_SIZE wide."""
        import dask.array as da

        sdata = _read(sdio, fixture_a, fovs=[1, 2])
        if not sdata.images:
            pytest.skip("No images")
        c, h, w = _img_shape(sdata)
        # _snap_fov_grid places each FOV at the run's FOV size, so canvas = 2 * FOV_SIZE
        assert w > FOV_SIZE, f"Expected width > {FOV_SIZE}, got {w}"
        assert w <= 2 * FOV_SIZE + 10

        # Verify the image has actual data, not all zeros
        img = next(iter(sdata.images.values()))
        if hasattr(img, "ds"):
            arr = img["scale0"].ds["image"]
        else:
            arr = img
        data = arr.data if isinstance(arr.data, da.Array) else arr
        # Check a region that should have FOV data
        sample = data[0, :TIFF_FOV_SIZE, :TIFF_FOV_SIZE].compute()
        assert sample.max() > 0, "Stitched image is all zeros in FOV 1 region"

    def test_non_adjacent_has_gap(self, sdio, fixture_b):
        """Non-adjacent FOVs → canvas larger than 2 * FOV_SIZE."""
        sdata = _read(sdio, fixture_b, fovs=[1, 5])
        if not sdata.images:
            pytest.skip("No images")
        c, h, w = _img_shape(sdata)
        assert w > 2 * FOV_SIZE, f"Non-adjacent gap not reflected: w={w}"

    def test_single_fov_size(self, sdio, fixture_a):
        """Single FOV → image matches the actual TIFF size (no snapping)."""
        sdata = _read(sdio, fixture_a, fovs=[1])
        if not sdata.images:
            pytest.skip("No images")
        c, h, w = _img_shape(sdata)
        assert h == TIFF_FOV_SIZE
        assert w == TIFF_FOV_SIZE

    def test_fov_boxes_geometry(self, sdio, fixture_a):
        """FOV boxes should be FOV_SIZE x FOV_SIZE squares."""
        sdata = _read(sdio, fixture_a, fovs=[1, 2])
        fov_keys = [k for k in sdata.shapes if "fov_box" in k]
        assert len(fov_keys) == 1
        gdf = sdata.shapes[fov_keys[0]]
        assert len(gdf) == 2
        for geom in gdf.geometry:
            minx, miny, maxx, maxy = geom.bounds
            w = maxx - minx
            h = maxy - miny
            assert abs(w - FOV_SIZE) < 1
            assert abs(h - FOV_SIZE) < 1

    def test_non_adjacent_fov_boxes_separated(self, sdio, fixture_b):
        """Non-adjacent FOV boxes should not overlap."""
        sdata = _read(sdio, fixture_b, fovs=[1, 5])
        fov_keys = [k for k in sdata.shapes if "fov_box" in k]
        assert len(fov_keys) == 1
        gdf = sdata.shapes[fov_keys[0]]
        assert len(gdf) == 2
        box1, box2 = gdf.geometry.iloc[0], gdf.geometry.iloc[1]
        assert not box1.intersects(box2), "Non-adjacent FOV boxes should not overlap"


def _img_array(sdata):
    """Materialize the first image element as a numpy array (C, Y, X)."""
    img = next(iter(sdata.images.values()))
    if hasattr(img, "ds"):
        arr = img["scale0"].ds["image"]
    elif hasattr(img, "shape"):
        arr = img
    else:
        arr = img[list(img.keys())[0]].ds[list(img[list(img.keys())[0]].ds.keys())[0]]
    data = arr.data
    return np.asarray(data.compute() if hasattr(data, "compute") else data)


class TestImageFlipOrientation:
    """Morphology image orientation must not depend on whether polygons are read.

    Regression for #42: the morphology vertical flip was gated on
    ``align_rasters_to_polygons`` (which is True only when polygons/labels are
    read), so px-only (``flip_y=True``) images were flipped when polygons were
    read but left mirrored otherwise. The flip is now applied consistently
    (``flip_image`` defaults to True), independent of polygon reading.

    fixture_b is px-only (``flip_y=True``) with random-valued Morphology2D TIFFs,
    so a vertical flip is detectable. Pre-fix: read_polygons=True flips the image
    while read_polygons=False does not, so the two arrays differ. Post-fix: both
    are flipped, so the arrays are identical.
    """

    def test_orientation_independent_of_polygons(self, sdio, fixture_b):
        common = {
            "n_workers": 1,
            "read_transcripts": False,
            "read_proteins": False,
            "read_gexp": False,
            "read_labels": False,
        }
        sd_with = sdio.cosmx(fixture_b, read_polygons=True, **common, flip_image=True)
        sd_without = sdio.cosmx(fixture_b, read_polygons=False, **common, flip_image=True)
        if not sd_with.images or not sd_without.images:
            pytest.skip("No images")
        a_with = _img_array(sd_with)
        a_without = _img_array(sd_without)
        assert a_with.shape == a_without.shape, (
            f"image shape changed with read_polygons: {a_with.shape} vs {a_without.shape}"
        )
        assert np.array_equal(a_with, a_without), (
            "morphology image orientation changed depending on read_polygons (#42)"
        )

    def test_explicit_flip_image_false_respected(self, sdio, fixture_b):
        """An explicit flip_image=False must override the default flip.

        Single FOV so a per-tile flip equals a whole-canvas flip (the reader
        flips each FOV tile, not the stitched canvas).
        """
        common = {
            "n_workers": 1,
            "fovs": [1],
            "read_transcripts": False,
            "read_proteins": False,
            "read_gexp": False,
            "read_labels": False,
            "read_polygons": False,
        }
        a_default = _img_array(sdio.cosmx(fixture_b, **common, flip_image=True))  # flip_image=None -> True
        a_noflip = _img_array(sdio.cosmx(fixture_b, flip_image=False, **common))
        assert np.array_equal(a_default, a_noflip[:, ::-1, :]), (
            "flip_image=False should yield the un-flipped image (vertical mirror of the default flipped one)"
        )


class TestMultimodalImageFlip:
    """The morphology flip must also be applied on the multimodal (RNA+Protein)
    read path.

    Regression guard for #42: the `flip_image` default (True) is resolved at the
    top of `cosmx()`, BEFORE the multimodal dispatch — resolving it afterwards
    left multimodal `flip_image=None -> False`, so multimodal morphology images
    came out un-flipped (mirrored). The single-modality flip tests above do NOT
    exercise `_cosmx_multi`, so this dedicated multimodal fixture is needed.

    fixture_multimodal's morphology is asymmetric (top 100 / bottom 200); a
    correct vertical flip makes the stored top half hold the larger (bottom)
    value, which we detect via top- vs bottom-region means (robust to the
    reader's float intensity normalization).
    """

    def test_dispatches_to_multimodal(self, fixture_multimodal):
        from spatialdata_io.readers.cosmx._discovery import (
            _set_up_cosmx_dataset_for_conversion,
        )

        ds = _set_up_cosmx_dataset_for_conversion(fixture_multimodal)
        assert ds.modalities is not None, "fixture did not register as multimodal"
        assert set(ds.modalities) == {"RNA", "Protein"}

    def test_multimodal_morphology_is_flipped(self, sdio, fixture_multimodal):
        sdata = sdio.cosmx(
            fixture_multimodal,
            fovs=[1],
            n_workers=1,
            read_transcripts=False,
            read_proteins=False,
            read_gexp=False,
            read_labels=False,
            read_polygons=True,
            flip_image=True,
        )
        if not sdata.images:
            pytest.skip("No images")
        arr = _img_array(sdata)  # (C, Y, X), float-normalized
        h = arr.shape[1]
        top = float(arr[0, : h // 2, :].mean())
        bottom = float(arr[0, h // 2 :, :].mean())
        # raw top=100, bottom=200; after the vertical flip top must hold the
        # larger (originally-bottom) value.
        assert top > bottom, (
            "multimodal morphology image was not vertically flipped (#42): the "
            f"flip default did not reach the multimodal path (top={top:.5f} "
            f"!> bottom={bottom:.5f})"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 8. PREVIEW
# ═══════════════════════════════════════════════════════════════════════════


class TestPreview:
    def test_returns_none(self, sdio, fixture_a):
        import matplotlib

        matplotlib.use("Agg")
        assert sdio.cosmx(fixture_a, preview_fovs=True, flip_image=True) is None

    def test_with_subset(self, sdio, fixture_a):
        import matplotlib

        matplotlib.use("Agg")
        assert sdio.cosmx(fixture_a, fovs=[1], preview_fovs=True, flip_image=True) is None


# ═══════════════════════════════════════════════════════════════════════════
# 9. ZARR ROUND-TRIP
# ═══════════════════════════════════════════════════════════════════════════


class TestZarrRoundTrip:
    def test_write_read(self, sdio, fixture_a, tmp_path):
        import dask.array as da
        import spatialdata as sd

        sdata = _read(sdio, fixture_a, fovs=[1], read_images=False)

        # Verify labels have non-zero values BEFORE writing
        if sdata.labels:
            lbl = next(iter(sdata.labels.values()))
            lbl_np = lbl.data.compute() if isinstance(lbl.data, da.Array) else np.asarray(lbl)
            assert lbl_np.max() > 0, "Labels are all zeros before writing"

        zarr_path = tmp_path / "test.zarr"
        sdata.write(zarr_path)
        sdata2 = sd.read_zarr(zarr_path)
        assert set(sdata.labels.keys()) == set(sdata2.labels.keys())
        assert set(sdata.shapes.keys()) == set(sdata2.shapes.keys())
        assert set(sdata.tables.keys()) == set(sdata2.tables.keys())
        for name in sdata.tables:
            assert sdata.tables[name].n_obs == sdata2.tables[name].n_obs

        # Verify labels survived round-trip with non-zero values
        if sdata2.labels:
            lbl2 = next(iter(sdata2.labels.values()))
            lbl2_np = lbl2.data.compute() if isinstance(lbl2.data, da.Array) else np.asarray(lbl2)
            assert lbl2_np.max() > 0, "Labels are all zeros after round-trip"
            assert set(np.unique(lbl2_np)) == set(np.unique(lbl_np)), "Label IDs changed after round-trip"


# ═══════════════════════════════════════════════════════════════════════════
# 10. SNAPSHOT VALUES
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# skip_empty_fovs / phantom FOVs (issue #37)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="session")
def fixture_phantom(tmp_path_factory) -> Path:
    """Positions list FOV 1 (phantom: no data files) + FOV 2 (real). px-only.

    Only FOV 2 ships a Morphology2D TIFF and a CellLabels TIFF, so a correct
    reader should size both rasters to one FOV. Phantom FOV 1 sits at the origin
    (smaller coords) so leaving it in inflates the image canvas (#37).
    """
    root = tmp_path_factory.mktemp("fixture_phantom")
    prefix = "Run_Ph"
    pos_fovs = [1, 2]
    real = [2]
    fov_pos = {1: (0.0, 0.0), 2: (float(FOV_SIZE), 0.0)}

    fov_df = pd.DataFrame(
        {
            "fov": pos_fovs,
            "x_global_px": [fov_pos[f][0] for f in pos_fovs],
            "y_global_px": [fov_pos[f][1] for f in pos_fovs],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv", fov_df)
    _write_csv(root / f"{prefix}_exprMat_file.csv", _make_expr_mat(real))
    _write_csv(root / f"{prefix}_metadata_file.csv", _make_metadata(real))

    morph = root / "Morphology2D"
    labels = root / "CellLabels"
    for fov in real:
        _write_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF", fov_size=TIFF_FOV_SIZE)
        _write_cell_label_tiff(labels / f"CellLabels_F{fov:03d}.tif")
    return root


@pytest.fixture(scope="session")
def fixture_no_perfov(tmp_path_factory) -> Path:
    """Positions for 2 FOVs but NO per-FOV image/label files (transcript/gexp
    style). ``detect_fovs_with_data`` returns empty → ``skip_empty_fovs`` must
    keep all FOVs rather than dropping the whole dataset (#37 safe rule).
    """
    root = tmp_path_factory.mktemp("fixture_noperfov")
    prefix = "Run_NP"
    fovs = [1, 2]
    fov_pos = {1: (0.0, 0.0), 2: (float(FOV_SIZE), 0.0)}
    fov_df = pd.DataFrame(
        {
            "fov": fovs,
            "x_global_px": [fov_pos[f][0] for f in fovs],
            "y_global_px": [fov_pos[f][1] for f in fovs],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv", fov_df)
    _write_csv(root / f"{prefix}_exprMat_file.csv", _make_expr_mat(fovs))
    # cell centres give the FOV size (no FOV image to take it from)
    meta = _make_metadata(fovs).assign(CenterX_local_px=FOV_SIZE - 1.5, CenterY_local_px=FOV_SIZE - 1.5)
    _write_csv(root / f"{prefix}_metadata_file.csv", meta)
    return root


def _label_shape(sdata):
    """(Y, X) shape of the first label element."""
    lbl = next(iter(sdata.labels.values()))
    if hasattr(lbl, "ds"):
        arr = lbl["scale0"].ds["image"]
    elif hasattr(lbl, "shape"):
        arr = lbl
    else:
        arr = lbl[list(lbl.keys())[0]].ds[list(lbl[list(lbl.keys())[0]].ds.keys())[0]]
    return tuple(arr.shape)


def _global_x(elem):
    """Global-transform x translation of a raster element."""
    from spatialdata.transformations import get_transformation

    t = get_transformation(elem, "global")
    return float(t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))[0, 2])


class TestSkipEmptyFovs:
    """Regression for #37: phantom FOVs (positions but no data files) must not
    inflate the image canvas, desync the image/label canvases, or add empty
    FOV boxes.
    """

    _COMMON = {
        "n_workers": 1,
        "read_transcripts": False,
        "read_proteins": False,
        "read_gexp": False,
        "read_polygons": False,
        "polygons_as_labels": False,
        "read_images": True,
        "read_labels": True,
    }

    def test_prune_tightens_and_matches_labels(self, sdio, fixture_phantom):
        sd = sdio.cosmx(fixture_phantom, skip_empty_fovs=True, **self._COMMON, flip_image=True)
        _, ih, iw = _img_shape(sd)
        lh, lw = _label_shape(sd)
        assert iw <= FOV_SIZE + 10, f"image canvas not tightened: {iw}"
        assert (ih, iw) == (lh, lw), f"image {ih}x{iw} != label {lh}x{lw}"
        # both rasters land on the real FOV 2 (global x = FOV_SIZE)
        assert abs(_global_x(next(iter(sd.images.values()))) - FOV_SIZE) <= 1
        assert abs(_global_x(next(iter(sd.labels.values()))) - FOV_SIZE) <= 1

    def test_prune_drops_phantom_fov_box(self, sdio, fixture_phantom):
        sd = sdio.cosmx(fixture_phantom, skip_empty_fovs=True, add_fovs_as_shapes=True, **self._COMMON, flip_image=True)
        keys = [k for k in sd.shapes if "fov_box" in k]
        assert keys and len(sd.shapes[keys[0]]) == 1, "phantom FOV box not pruned"

    def test_no_skip_still_tightens_image_via_seen_filter(self, sdio, fixture_phantom):
        # Part 2: even with skip_empty_fovs=False, the image canvas is tightened
        # to image-bearing FOVs and stays co-registered with the labels.
        sd = sdio.cosmx(fixture_phantom, skip_empty_fovs=False, **self._COMMON, flip_image=True)
        _, ih, iw = _img_shape(sd)
        lh, lw = _label_shape(sd)
        assert iw <= FOV_SIZE + 10, f"image canvas not tightened w/o skip: {iw}"
        assert (ih, iw) == (lh, lw)
        assert abs(_global_x(next(iter(sd.images.values()))) - FOV_SIZE) <= 1

    def test_no_skip_keeps_phantom_fov_box(self, sdio, fixture_phantom):
        # Read without labels: the label path independently prunes fov_locs to
        # seen labels, so this isolates the skip_empty_fovs=False behaviour
        # (phantom FOV kept in fov_locs → still gets a box).
        sd = sdio.cosmx(
            fixture_phantom,
            skip_empty_fovs=False,
            add_fovs_as_shapes=True,
            n_workers=1,
            read_transcripts=False,
            read_proteins=False,
            read_gexp=False,
            read_polygons=False,
            polygons_as_labels=False,
            read_images=True,
            read_labels=False,
            flip_image=True,
        )
        keys = [k for k in sd.shapes if "fov_box" in k]
        assert keys and len(sd.shapes[keys[0]]) == 2, "skip_empty_fovs=False must keep every listed FOV box"

    def test_explicit_phantom_request_not_read_as_all(self, sdio, fixture_phantom):
        # Requesting only the phantom FOV must NOT collapse to "all FOVs": the
        # reader should produce no image (FOV 1 has none), not silently load FOV 2.
        sd = sdio.cosmx(
            fixture_phantom,
            skip_empty_fovs=True,
            fovs=[1],
            n_workers=1,
            read_transcripts=False,
            read_proteins=False,
            read_gexp=False,
            read_polygons=False,
            polygons_as_labels=False,
            read_images=True,
            read_labels=False,
            flip_image=True,
        )
        assert not sd.images, "requesting a phantom FOV silently read other FOVs' images"

    def test_no_perfov_files_keeps_all_fovs(self, sdio, fixture_no_perfov):
        # detection finds no per-FOV files → must NOT prune (would nuke the set)
        sd = sdio.cosmx(
            fixture_no_perfov,
            skip_empty_fovs=True,
            n_workers=1,
            read_images=False,
            read_labels=False,
            read_transcripts=False,
            read_gexp=False,
            read_polygons=False,
            polygons_as_labels=False,
            add_fovs_as_shapes=True,
        )
        keys = [k for k in sd.shapes if "fov_box" in k]
        assert keys and len(sd.shapes[keys[0]]) == 2
        assert sd.attrs["cosmx"]["fov_size_source"] == "local_px_lower_bound"


class TestDetectFovsWithData:
    """Unit tests for the per-FOV data detector (#37)."""

    def test_detects_across_sources(self, tmp_path):
        from spatialdata_io.readers.cosmx._utils import detect_fovs_with_data

        morph = tmp_path / "Morphology2D"
        _write_morphology_tiff(morph / "20240101_S0_F00003.TIF", fov_size=TIFF_FOV_SIZE)
        labels = tmp_path / "CellLabels"
        _write_cell_label_tiff(labels / "CellLabels_F007.tif")
        # CellStatsDir: a FOV with a label TIF counts; an empty FOV dir does NOT.
        _write_cell_label_tiff(tmp_path / "CellStatsDir" / "FOV010" / "CellLabels_F010.tif")
        (tmp_path / "CellStatsDir" / "FOV011").mkdir(parents=True)
        got = detect_fovs_with_data(
            morphology_2d_dir=morph,
            cell_labels_dir=labels,
            cell_stats_dir=tmp_path / "CellStatsDir",
        )
        assert got == {3, 7, 10}  # 11 excluded: empty dir, no TIF

    def test_empty_when_no_files(self, tmp_path):
        from spatialdata_io.readers.cosmx._utils import detect_fovs_with_data

        assert detect_fovs_with_data(morphology_2d_dir=tmp_path / "missing") == set()


# ═══════════════════════════════════════════════════════════════════════════
# IMAGE NORMALIZATION (issue #38) — opt-in, scale-only
# ═══════════════════════════════════════════════════════════════════════════


def _write_low_signal_morphology_tiff(
    path: Path, n_channels: int = N_CHANNELS, fov_size: int = TIFF_FOV_SIZE, bg: int = 100, bright: int = 5000
):
    """Morphology TIFF whose real signal (``bright``) sits FAR below the uint16
    ceiling (65535) — so dtype-max scaling renders it near-black (#38) while a
    per-channel percentile stretch recovers it.  A quarter-FOV block is bright
    (well above the 99.9th-percentile floor); the rest is low background.
    """
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((n_channels, fov_size, fov_size), bg, dtype=np.uint16)
    q = fov_size // 4
    data[:, :q, :q] = bright
    tifffile.imwrite(str(path), data, description=_tiff_description(), photometric="minisblack")


@pytest.fixture(scope="session")
def fixture_lowsig(tmp_path_factory) -> Path:
    """px+mm, single modality, TWO ADJACENT FOVs with LOW-signal morphology
    (bright=5000 ≪ 65535) — exercises the #38 stretch end-to-end.
    """
    root = tmp_path_factory.mktemp("fixture_lowsig")
    prefix = "S0"
    fovs = [1, 2]
    fov_pos = {1: (0.0, 0.0), 2: (float(FOV_SIZE), 0.0)}
    x_mm = {f: x / MM_TO_PX for f, (x, _) in fov_pos.items()}
    y_mm = {f: y / MM_TO_PX for f, (_, y) in fov_pos.items()}
    fov_df = pd.DataFrame(
        {
            "FOV": fovs,
            "x_global_px": [fov_pos[f][0] for f in fovs],
            "y_global_px": [fov_pos[f][1] for f in fovs],
            "x_global_mm": [x_mm[f] for f in fovs],
            "y_global_mm": [y_mm[f] for f in fovs],
        }
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv.gz", fov_df, compress=True)
    _write_csv(root / f"{prefix}_exprMat_file.csv.gz", _make_expr_mat(fovs), compress=True)
    _write_csv(root / f"{prefix}_metadata_file.csv.gz", _make_metadata(fovs), compress=True)
    _write_csv(root / f"{prefix}-polygons.csv.gz", _make_polygon_df(fov_pos), compress=True)
    morph = root / "Morphology2D"
    for fov in fovs:
        _write_low_signal_morphology_tiff(morph / f"20240101_S0_F{fov:05d}.TIF", fov_size=TIFF_FOV_SIZE)
    return root


class TestImageNormalizationPrimitive:
    """Unit tests for ``_normalize_image_channels`` (issue #38)."""

    @staticmethod
    def _norm(arr, names, **kw):
        import dask.array as da

        from spatialdata_io.readers.cosmx._utils import _normalize_image_channels

        return _normalize_image_channels(da.from_array(arr, chunks=(1,) + arr.shape[1:]), names, **kw)

    def test_none_is_passthrough(self):
        # Opt-in: percentile=None leaves the (already dtype-max normalized) image untouched.
        ch = np.full((1, 64, 64), 0.0015, dtype="float32")
        ch[0, :8, :8] = 0.05
        out, scales = self._norm(ch, ["DNA"], percentile=None)
        out = np.asarray(out.compute())
        assert out.dtype == np.float32 and scales == {}
        assert np.array_equal(out, ch)

    def test_percentile_recovers_low_signal(self):
        # Regression for #38: signal at 3000 (≪ ceiling) reaches ~1.0 via its own percentile.
        ch = np.full((1, 128, 128), 50, dtype="uint16")
        ch[0, :16, :16] = 3000
        out, scales = self._norm(ch, ["DNA"], percentile=99.9)
        out = np.asarray(out.compute())
        assert out.dtype == np.float32
        assert out.max() > 0.9, f"low-signal channel not recovered: max={out.max()}"
        assert scales["DNA"] > 0

    def test_scale_only_is_reversible(self):
        # No clipping: the brightest pixels (above the percentile) exceed 1.0, and
        # multiplying back by the divisor recovers the input exactly.
        ch = np.full((1, 64, 64), 40, dtype="uint16")
        ch[0, :10, :10] = 5000  # bulk signal -> ~99.9th percentile
        ch[0, 0, :2] = 50000  # a few pixels brighter than the percentile
        out, scales = self._norm(ch, ["DNA"], percentile=99.9)
        out = np.asarray(out.compute())
        assert out.max() > 1.0, "scale-only must not clip the brightest pixels to 1.0"
        np.testing.assert_allclose(out * scales["DNA"], ch.astype("float32"), rtol=1e-4)

    def test_multi_chunk_percentile(self):
        # Production stitched images are multi-chunk, where da.percentile is approximate.
        # Exercise that path: it must run, recover signal, and stay exactly reversible.
        import dask.array as da

        from spatialdata_io.readers.cosmx._utils import _normalize_image_channels

        arr = np.full((1, 300, 300), 40, dtype="uint16")
        arr[0, :30, :30] = 8000
        out, scales = _normalize_image_channels(da.from_array(arr, chunks=(1, 128, 128)), ["DNA"], percentile=99.9)
        out = np.asarray(out.compute())
        assert out.dtype == np.float32 and scales["DNA"] > 0
        assert out.max() > 0.5, "signal not recovered on the multi-chunk path"
        np.testing.assert_allclose(out * scales["DNA"], arr.astype("float32"), rtol=1e-4)

    def test_zeros_ignored_in_percentile(self):
        # Zero padding (inter-FOV gaps) must not bias the percentile toward 0.
        ch = np.zeros((1, 64, 64), dtype="uint16")  # mostly zero "canvas"
        ch[0, :8, :8] = 100  # a single covered FOV: background
        ch[0, :2, :2] = 5000  # signal within it
        _, scales = self._norm(ch, ["DNA"], percentile=99.9)
        assert scales["DNA"] > 100, "percentile collapsed onto the zero padding"

    def test_empty_channel_left_unscaled_without_crash(self):
        zeros = np.zeros((1, 32, 32), dtype="uint16")
        out, scales = self._norm(zeros, ["empty"], percentile=99.9)
        out = np.asarray(out.compute())
        assert out.max() == 0.0 and scales["empty"] == 1.0  # unscaled fallback, no crash

    def test_float_channel_with_nan_does_not_propagate(self):
        fl = np.full((1, 16, 16), 5.0, dtype="float32")
        fl[0, 0, 0] = np.nan
        out, _ = self._norm(fl, ["f"], percentile=99.9)
        out = np.asarray(out.compute())
        assert np.isnan(out).sum() == 1, "a single NaN must not spread to the whole channel"


class TestImageNormalizationEndToEnd:
    """End-to-end through ``read_images`` — single-, multi-FOV, and multimodal paths (#38)."""

    def test_default_is_legacy_dim(self, sdio, fixture_lowsig):
        # Opt-in: the default (None) keeps dtype-max scaling, so low signal stays dim.
        arr = _img_array(_read(sdio, fixture_lowsig, fovs=[1]))
        assert arr.dtype == np.float32
        assert arr.max() < 0.2, "default must keep legacy dtype-max (dim) scaling"

    def test_percentile_recovers_single_fov(self, sdio, fixture_lowsig):
        arr = _img_array(_read(sdio, fixture_lowsig, fovs=[1], image_normalization_percentile=99.9))
        assert arr.max() > 0.9, "opt-in percentile did not recover the low-signal single-FOV image (#38)"

    def test_percentile_recovers_stitched_multi_fov(self, sdio, fixture_lowsig):
        arr = _img_array(_read(sdio, fixture_lowsig, fovs=[1, 2], image_normalization_percentile=99.9))
        assert arr.dtype == np.float32
        assert arr.max() > 0.9, "opt-in percentile did not reach the stitched multi-FOV image (#38)"

    def test_multimodal_percentile_reaches_morphology(self, sdio, fixture_multimodal):
        # The param must thread through _cosmx_multi; fixture morphology is low-signal.
        kw = {
            "fovs": [1],
            "n_workers": 1,
            "read_transcripts": False,
            "read_proteins": False,
            "read_gexp": False,
            "read_labels": False,
            "read_polygons": True,
        }
        arr = _img_array(sdio.cosmx(fixture_multimodal, image_normalization_percentile=99.9, **kw, flip_image=True))
        assert arr.max() > 0.9, "opt-in normalization did not reach the multimodal morphology image"
        arr0 = _img_array(sdio.cosmx(fixture_multimodal, **kw, flip_image=True))
        assert arr0.max() < 0.05, "default should keep legacy (dim) scaling on the multimodal path"

    def test_scales_recorded_reversible_and_survive_round_trip(self, sdio, fixture_lowsig, tmp_path):
        import spatialdata as sd_mod

        sd = _read(sdio, fixture_lowsig, fovs=[1], image_normalization_percentile=99.9)
        meta = sd.attrs.get("cosmx_image_normalization")
        assert meta, "per-channel normalization divisors not recorded in sdata.attrs"
        (img_meta,) = list(meta.values())
        assert img_meta["percentile"] == 99.9 and img_meta["channel_scales"]
        # Reversible: normalized * divisor recovers the dtype-max image read with percentile=None.
        a_norm = np.asarray(_img_array(sd))
        a_raw = np.asarray(_img_array(_read(sdio, fixture_lowsig, fovs=[1])))
        divs = np.array(list(img_meta["channel_scales"].values()), dtype="float32")[:, None, None]
        np.testing.assert_allclose(a_norm * divs, a_raw, rtol=1e-3, atol=1e-4)
        zp = tmp_path / "norm.zarr"
        sd.write(zp)
        assert sd_mod.read_zarr(zp).attrs.get("cosmx_image_normalization"), "normalization attrs lost on round-trip"

    def test_out_of_range_percentile_raises(self, sdio, fixture_lowsig):
        with pytest.raises(ValueError, match="image_normalization_percentile"):
            _read(sdio, fixture_lowsig, fovs=[1], image_normalization_percentile=150.0)


def test_big_tx_threshold_uses_uncompressed_estimate(tmp_path):
    from spatialdata_io.readers.cosmx._io import _maybe_warn_big_file

    gz, csv = tmp_path / "a_tx_file.csv.gz", tmp_path / "a_tx_file.csv"
    for f in (gz, csv):
        f.write_bytes(b"0" * 200_000)
    assert _maybe_warn_big_file(gz, threshold_gb=0.001) and not _maybe_warn_big_file(csv, threshold_gb=0.001)


class TestExprMatMetadataColumns:
    """Non-gene columns in exprMat files go to obs, not X (AtoMx ``cell`` column, R-exported GEO files)."""

    def test_atomx_string_cell_column(self, tmp_path):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        p = tmp_path / "x_exprMat_file.csv"
        pd.DataFrame({"fov": [1, 1], "cell_ID": [0, 1], "cell": ["c_1_1_0", "c_1_1_1"], "GENE1": [3, 4]}).to_csv(
            p, index=False
        )
        adata, bg = _read_expr_mat_polars(p)
        assert list(adata.var_names) == ["GENE1"]
        assert adata.obs["cell"].tolist() == ["c_1_1_1"]
        assert adata.X.toarray().tolist() == [[4]]
        assert bg.columns.tolist() == ["fov", "GENE1"]

    def test_batched_read_matches_single_batch(self, tmp_path, monkeypatch):
        from spatialdata_io.readers.cosmx import _io

        # background rows (cell_ID 0) inside and across batches; the X blocks must stack in file order
        p = tmp_path / "x_exprMat_file.csv"
        pd.DataFrame(
            {"fov": [1, 1, 1, 2, 2], "cell_ID": [0, 1, 2, 0, 1], "G1": [9, 0, 3, 8, 1], "G2": [7, 5, 0, 6, 2]}
        ).to_csv(p, index=False)
        full, full_bg = _io._read_expr_mat_polars(p)
        monkeypatch.setattr(_io, "_EXPR_BLOCK_BYTES", 24)  # a few rows per block
        adata, bg = _io._read_expr_mat_polars(p)
        assert adata.obs_names.tolist() == full.obs_names.tolist() == ["1_1", "1_2", "2_1"]
        assert adata.X.toarray().tolist() == full.X.toarray().tolist() == [[0, 5], [3, 0], [1, 2]]
        assert bg.equals(full_bg) and bg.values.tolist() == [[1, 9, 7], [2, 8, 6]]

    @pytest.mark.parametrize("pad", ["NA", None])  # NA-padded lines (sddb_njfiyowyqo), short lines (sddb_kdbxjw425i)
    @pytest.mark.parametrize("block", [None, 40])  # 40 bytes: the cell's rows straddle read blocks
    def test_split_cell_rebuilt_in_gene_order(self, tmp_path, monkeypatch, pad, block):
        from spatialdata_io.readers.cosmx import _io
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        if block:
            monkeypatch.setattr(_io, "_EXPR_BLOCK_BYTES", block)

        tail = "" if pad is None else f",{pad},{pad}"
        p = tmp_path / "x_exprMat_file.csv"
        p.write_text(
            "fov,cell_ID,cell,G1,G2,G3\n1,1,c_1_1_1,1,2,3\n"
            + "".join(f"1,2,c_1_1_2,{v}{tail}\n" for v in (4, 0, 6))
            + "1,3,c_1_1_3,7,8,9\n"
        )
        adata, _ = _read_expr_mat_polars(p)
        assert adata.obs_names.tolist() == ["1_1", "1_3", "1_2"]
        assert adata.X.toarray().tolist() == [[1, 2, 3], [7, 8, 9], [4, 0, 6]]
        assert adata.uns["spatialdata_io"]["split_cells_rebuilt"] == ["1_2"]

    @pytest.mark.parametrize(
        "rows",
        [
            "1,2,c_1_1_2,4,NA,NA\n1,2,c_1_1_2,0,NA,NA\n",
            "1,2,c_1_1_2,4,NA,5\n1,2,c_1_1_2,0,NA,NA\n1,2,c_1_1_2,6,NA,NA\n",
        ],
    )
    def test_split_cell_not_one_value_per_gene_raises(self, tmp_path, rows):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        p = tmp_path / "x_exprMat_file.csv"
        p.write_text("fov,cell_ID,cell,G1,G2,G3\n1,1,c_1_1_1,1,2,3\n" + rows)
        with pytest.raises(ValueError, match="gene column"):
            _read_expr_mat_polars(p)

    def test_r_exported_rownames_and_metadata(self, tmp_path):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        # R write.csv: quoted rownames under an empty header, metadata before fov/cell_ID, numeric-looking "case"
        p = tmp_path / "GSM1_exprMat_file.csv"
        p.write_text(
            '"","sampleID","slide","case","fov","cell_ID","AATK","ABL1"\n'
            '"1","TMA_B_10,Case_8,FOV_10","TMA_B_10","8",10,1,2,0\n'
            '"2","TMA_B_10,Case_8,FOV_10","TMA_B_10","8",10,2,0,5\n'
        )
        adata, _ = _read_expr_mat_polars(p)
        assert list(adata.var_names) == ["AATK", "ABL1"]
        assert adata.X.toarray().tolist() == [[2, 0], [0, 5]]
        assert {"sampleID", "slide", "case"} <= set(adata.obs.columns)
        assert "" not in adata.obs.columns
        assert adata.obs["slide"].tolist() == ["TMA_B_10", "TMA_B_10"]


class TestBackgroundSignal:
    def test_slash_probe_names_round_trip(self, sdio, fixture_a, tmp_path):
        # Multi-gene probes ("Gstp1/2") are not valid zarr keys, so the per-FOV background (cell_ID=0 rows)
        # is stored var-aligned in varm instead of as an uns DataFrame with gene columns.
        import shutil

        import spatialdata as sd

        root = tmp_path / "bg"
        shutil.copytree(fixture_a, root)
        expr_path = root / "S0_exprMat_file.csv.gz"
        expr = pd.read_csv(expr_path)
        gene = next(c for c in expr.columns if c not in ("fov", "cell_ID"))
        expr = expr.rename(columns={gene: "Gstp1/2"})
        bg = expr.iloc[[0, 0]].assign(fov=[1, 2], cell_ID=0, **{"Gstp1/2": [7, 9]})
        _write_csv(expr_path, pd.concat([bg, expr]), compress=True)

        table = _read(sdio, root, read_images=False)["cell_data"]
        np.testing.assert_array_equal(table.varm["fov_bg_signal"].loc["Gstp1/2"].to_numpy(), [7, 9])
        assert list(table.varm["fov_bg_signal"].columns) == ["fov_1", "fov_2"]
        sd.SpatialData(tables={"t": table}).write(tmp_path / "bg.zarr")


class TestAtomxStringIdsWithoutPositions:
    """GSE337336 layout: exprMat keyed only by AtoMx string ids, positions file without coordinates."""

    @staticmethod
    def _write(root: Path) -> None:
        root.mkdir()
        (root / "P6_exprMat_file.csv").write_text("cell_id,AATK,ABL1\nc_4_39_126,1,0\nc_4_39_127,0,2\nc_4_3_5,4,4\n")
        (root / "P6_fov_positions_file.csv").write_text("fov,slide_ID_numeric,Run_Tissue_name\n1,4,S3\n")
        (root / "P6_metadata_file.csv").write_text(
            '"","cell_ID","fov","x_FOV_px","y_FOV_px","x_slide_mm","y_slide_mm","Area"\n'
            '"c_4_39_126","c_4_39_126",39,741,4078,6.28892,11.23664,5412\n'
            '"c_4_39_127","c_4_39_127",39,10,20,6.2,11.7,100\n'
            '"c_4_3_5","c_4_3_5",3,5,5,1.0,2.0,50\n'
        )

    def test_expr_ids_parsed(self, tmp_path):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars, _read_metadata_polars

        self._write(tmp_path / "d")
        adata, _ = _read_expr_mat_polars(tmp_path / "d" / "P6_exprMat_file.csv")
        assert list(adata.obs_names) == ["39_126", "39_127", "3_5"]
        assert adata.obs["cell"].tolist() == ["c_4_39_126", "c_4_39_127", "c_4_3_5"]
        assert list(adata.var_names) == ["AATK", "ABL1"]
        meta = _read_metadata_polars(tmp_path / "d" / "P6_metadata_file.csv")
        assert list(meta.index) == ["39_126", "39_127", "3_5"]
        assert meta["cell_ID"].tolist() == [126, 127, 5]

    def test_tables_only(self, sdio, tmp_path):
        self._write(tmp_path / "d")
        sdata = sdio.cosmx(
            tmp_path / "d", read_transcripts=True, read_images=True, add_fovs_as_shapes=True, flip_image=True
        )
        assert not sdata.shapes and not sdata.images and not sdata.points
        table = sdata["cell_data"]
        assert table.shape == (3, 2)
        assert table.obs["x_slide_mm"].tolist() == [6.28892, 6.2, 1.0]
        assert table.obs["cell"].tolist() == ["c_4_39_126", "c_4_39_127", "c_4_3_5"]

    def test_ids_repeating_across_slides_get_the_slide(self, sdio, tmp_path):
        # GSE337336 patch exports: one file holds several slides, so fov_cell ids repeat (e.g. "39_126")
        root = tmp_path / "d"
        root.mkdir()
        (root / "P6_exprMat_file.csv").write_text("cell_id,AATK,ABL1\nc_3_39_126,1,0\nc_4_39_126,0,2\nc_4_3_5,4,4\n")
        (root / "P6_fov_positions_file.csv").write_text("fov,slide_ID_numeric,Run_Tissue_name\n39,3,S2\n39,4,S3\n")
        (root / "P6_metadata_file.csv").write_text(
            '"","cell_ID","fov","x_slide_mm","y_slide_mm"\n'
            '"c_3_39_126","c_3_39_126",39,6.2,11.2\n"c_4_39_126","c_4_39_126",39,1.0,2.0\n"c_4_3_5","c_4_3_5",3,5.0,5.0\n'
        )
        table = sdio.cosmx(root, read_transcripts=False, read_images=False)["cell_data"]
        assert list(table.obs_names) == ["3_39_126", "4_39_126", "4_3_5"]
        assert table.obs["x_slide_mm"].tolist() == [6.2, 1.0, 5.0]
        assert table.obs["global_cell_id"].is_unique
        assert table.uns["spatialdata_io"]["instance_id_includes_slide"] is True

    def test_repeating_ids_without_slide_raise(self, tmp_path):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        p = tmp_path / "x_exprMat_file.csv"
        p.write_text("fov,cell_ID,AATK\n1,5,3\n1,5,4\n")
        with pytest.raises(ValueError, match="no slide column"):
            _read_expr_mat_polars(p)

    def test_unparseable_ids_raise(self, tmp_path):
        from spatialdata_io.readers.cosmx._io import _read_expr_mat_polars

        p = tmp_path / "x_exprMat_file.csv"
        p.write_text("cell_id,AATK\ncell-1,3\n")
        with pytest.raises(ValueError, match="AtoMx"):
            _read_expr_mat_polars(p)


class TestPrescanTranscripts:
    def test_prescan_includes_tx_when_read(self, tmp_path):
        # GSE304160: the tx file assigns transcripts to a cell beyond every polygon/exprMat row (2755 vs 2754).
        from spatialdata_io.readers.cosmx._reader import _prescan_max_cell_id

        (tmp_path / "poly.csv").write_text("fov,cellID,x,y\n1,10,0,0\n")
        (tmp_path / "expr.csv").write_text("fov,cell_ID,Gene_0\n1,10,5\n")
        (tmp_path / "tx.csv").write_text("fov,cell_ID,x_local_px\n1,11,0\n")

        class FakeDataset:
            polygons_file = tmp_path / "poly.csv"
            exprMat_file = tmp_path / "expr.csv"
            metadata_file = None
            tx_file = tmp_path / "tx.csv"

        class FakeReader:
            max_cell_id = None

        reader = FakeReader()
        _prescan_max_cell_id(reader, FakeDataset(), fov_set=None)
        assert reader.max_cell_id == 10
        _prescan_max_cell_id(reader, FakeDataset(), fov_set=None, read_transcripts=True)
        assert reader.max_cell_id == 11


def test_metadata_with_only_atomx_cell_column(tmp_path):
    # GSE305393: the metadata has no cell_ID, only the AtoMx string id in `cell`.
    from spatialdata_io.readers.cosmx._io import _read_metadata_polars

    p = tmp_path / "m_metadata_file.csv"
    pd.DataFrame({"fov": [1, 1], "Area": [10, 12], "cell": ["c_1_1_1", "c_1_1_2"]}).to_csv(p, index=False)
    meta = _read_metadata_polars(p)
    assert list(meta.index) == ["1_1", "1_2"]
    assert meta["cell"].tolist() == ["c_1_1_1", "c_1_1_2"]


def test_metadata_row_names_are_kept(tmp_path):
    # GSM8021353: R write.csv row names in an unnamed first column
    from spatialdata_io.readers.cosmx._io import _read_metadata_polars

    p = tmp_path / "m_metadata_file.csv"
    p.write_text('"","fov","cell_ID","Area"\n"TMA_26_1",26,1,10\n"TMA_26_2",26,2,12\n')
    meta = _read_metadata_polars(p)
    assert meta["row_name"].tolist() == ["TMA_26_1", "TMA_26_2"]


def test_tx_csv_with_sorted_high_cardinality_column_streams_to_parquet(tmp_path: Path) -> None:
    import gzip

    import pyarrow.parquet as pq

    from spatialdata_io.readers.cosmx._io import _stream_csvgz_to_parquet

    # sorted by cell, so the first block has few distinct cells and a later one many (GSE278133, GSE292268)
    rows = [f"1,{i},c_1_1_{i},0,0,1.0,2.0,1,G{i % 7},None" for i in range(400)]
    src = tmp_path / "x_tx_file.csv.gz"
    with gzip.open(src, "wt") as f:
        f.write(
            "fov,cell_ID,cell,x_local_px,y_local_px,x_global_px,y_global_px,z,target,CellComp\n"
            + "\n".join(rows)
            + "\n"
        )

    _stream_csvgz_to_parquet(src, tmp_path / "x.parquet", block_size=1 << 10)

    table = pq.read_table(tmp_path / "x.parquet")
    assert table.num_rows == 400 and table.column("cell").to_pylist()[-1] == "c_1_1_399"


def _tx_with_a_malformed_number(path: Path, n: int = 400) -> None:
    # sddb_w5bcqjndet: Bruker's Run5642_S3_Quarter_tx_file.csv line 29,518,023 holds "-6384.2.499666667"
    rows = [f"1,{i},c_1_1_{i},{i}.5,2.0,1.0,2.0,1,G{i % 7},None" for i in range(n)]
    rows[300] = "1,300,c_1_1_300,-6384.2.499666667,2.0,1.0,2.0,1,G6,None"
    path.write_text(
        "fov,cell_ID,cell,x_local_px,y_local_px,x_global_px,y_global_px,z,target,CellComp\n" + "\n".join(rows) + "\n"
    )


@pytest.mark.parametrize("big", [False, True])
def test_an_unparseable_number_is_nan_with_its_row_kept_and_recorded(tmp_path: Path, big: bool) -> None:
    import pyarrow.parquet as pq

    from spatialdata_io.readers.cosmx._io import UNPARSEABLE_SUFFIX, _parquet_cache_for_tx, _read_transcripts_csv

    src = tmp_path / "x_tx_file.csv"
    _tx_with_a_malformed_number(src)
    if big:
        df = pq.read_table(_parquet_cache_for_tx(src, None)).to_pandas()
        defects = json.loads(src.with_suffix(UNPARSEABLE_SUFFIX).read_text())
    else:
        df = _read_transcripts_csv(src, None)
        defects = df.attrs["unparseable"]
    assert len(df) == 400 and np.isnan(df["x_local_px"].iloc[300]) and df["x_local_px"].iloc[299] == 299.5
    assert defects == [
        {
            "line": 302,
            "column": "x_local_px",
            "value": "-6384.2.499666667",
            "row": "1,300,c_1_1_300,-6384.2.499666667,2.0,1.0,2.0,1,G6,None",
        }
    ]


def test_failed_tx_conversion_leaves_no_parquet_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from spatialdata_io.readers.cosmx import _io

    src = tmp_path / "x_tx_file.csv"
    src.write_text("fov,cell_ID,target\n1,1,G\n")

    def fail(src: Path, out: Path, **kwargs: object) -> None:
        out.write_bytes(b"partial")  # what an interrupted writer leaves behind
        raise OSError("disk full")

    monkeypatch.setattr(_io, "_stream_csvgz_to_parquet", fail)
    monkeypatch.setattr(_io, "_resolve_tx_path", lambda path, dataset_id: src)
    with pytest.raises(OSError, match="disk full"):
        _io._parquet_cache_for_tx(tmp_path, None)
    assert not list(tmp_path.glob("*.parquet*"))


def test_dataset_id_selects_only_its_own_flat_files(tmp_path: Path) -> None:
    # sddb_2lqsgigobg: one export folder holds Run5452_S2_* plus CXC10_* / CXCR3_* transcript files of other analyses
    from spatialdata_io.readers.cosmx._discovery import _scan_for_files_to_read

    for name in ("CXC10_tx_file.csv", "CXCR3_tx_file.csv", "Run5452_S2_tx_file.csv", "Run5452_S2_exprMat_file.csv"):
        (tmp_path / name).write_text("fov\n")
    found = _scan_for_files_to_read(tmp_path, ["tx_file", "exprMat_file"], dataset_id="Run5452_S2")
    assert found["tx_file"] == tmp_path / "Run5452_S2_tx_file.csv"
    assert found["exprMat_file"] == tmp_path / "Run5452_S2_exprMat_file.csv"
    (tmp_path / "Run5452_S2_tx_file.csv").unlink()
    assert _scan_for_files_to_read(tmp_path, ["tx_file"], dataset_id="Run5452_S2")["tx_file"] is None


def test_discovery_skips_the_readers_own_parquet_cache(tmp_path: Path) -> None:
    # job 43232842_1: a rerun picked <id>_tx_file.csv.parquet (written by _parquet_cache_for_tx) as the transcript file
    from spatialdata_io.readers.cosmx._discovery import _scan_for_files_to_read

    for name in ("S0_tx_file.csv", "S0_tx_file.parquet", "S0_tx_file.csv.parquet"):
        (tmp_path / name).write_text("fov\n")
    for ds in (None, "S0"):
        assert _scan_for_files_to_read(tmp_path, ["tx_file"], dataset_id=ds)["tx_file"] == tmp_path / "S0_tx_file.csv"


def test_second_read_with_transcripts_ignores_the_parquet_cache(sdio, fixture_a, tmp_path, monkeypatch) -> None:
    import shutil

    from spatialdata_io.readers.cosmx import _reader

    monkeypatch.setattr(_reader, "_maybe_warn_big_file", lambda src: True)  # the Parquet path is for big files only

    d = tmp_path / "d"
    shutil.copytree(fixture_a, d)
    rows = [
        {
            "fov": f,
            "cell_ID": c,
            "x_local_px": 10.0 * c,
            "y_local_px": 10.0 * c,
            "x_global_px": 10.0 * c + f * FOV_SIZE,
            "y_global_px": 10.0 * c,
            "target": f"Gene_{c % 3}",
        }
        for f in (1, 2)
        for c in range(1, N_CELLS_PER_FOV + 1)
    ]
    _write_csv(d / "S0_tx_file.csv.gz", pd.DataFrame(rows), compress=True)
    first = _read(sdio, d, read_transcripts=True)
    assert list(d.glob("S0_tx_file*.parquet")), "the first read should leave the reader's cache"
    second = _read(sdio, d, read_transcripts=True)
    assert sorted(second.points) == sorted(first.points) and len(second.points) > 0


class TestFeatureTypes:
    """Controls stay in the table, typed by name in ``var["feature_types"]``; ``controls="drop"`` removes them."""

    CONTROLS = {
        "NegPrb1": "Negative Control Probe",
        "Negative2": "Negative Control Probe",
        "NegativeAdd": "Negative Control Probe",
        "SystemControl3": "System Control",
        "FalseCode4": "System Control",
    }

    @classmethod
    def _with_controls(cls, src: Path, dest: Path, name: str, columns: list[str]) -> pd.DataFrame:
        """Copy ``src`` to ``dest`` and add ``columns`` and one background row (cell_ID 0) per FOV to ``name``."""
        import shutil

        shutil.copytree(src, dest)
        expr = pd.read_csv(dest / name)
        rng = np.random.default_rng(0)
        for c in columns:
            expr[c] = rng.integers(0, 3, len(expr))
        bg = expr.drop_duplicates("fov").assign(cell_ID=0)
        bg.iloc[:, 2:] = rng.integers(0, 5, bg.iloc[:, 2:].shape)
        expr = pd.concat([bg, expr], ignore_index=True)
        _write_csv(dest / name, expr, compress=name.endswith(".gz"))
        return expr

    @staticmethod
    def _cells(expr: pd.DataFrame, obs_names: pd.Index) -> pd.DataFrame:
        cells = expr[expr["cell_ID"] != 0]
        return cells.set_index(cells["fov"].astype(str) + "_" + cells["cell_ID"].astype(str)).loc[obs_names]

    def test_controls_kept_and_typed(self, sdio, fixture_a, tmp_path):
        expr = self._with_controls(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(self.CONTROLS))
        table = _read(sdio, tmp_path / "d", read_images=False)["cell_data"]

        features = expr.columns[2:].tolist()  # all but fov and cell_ID
        assert table.var_names.tolist() == features
        assert table.var["feature_types"].to_dict() == {
            **{c: "Gene Expression" for c in features if c.startswith("Gene_")},
            **self.CONTROLS,
        }
        np.testing.assert_array_equal(table.X.toarray(), self._cells(expr, table.obs_names)[features].to_numpy())
        bg = expr[expr["cell_ID"] == 0].set_index("fov")
        np.testing.assert_array_equal(table.varm["fov_bg_signal"].to_numpy(), bg[features].to_numpy().T)

    def test_drop_controls(self, sdio, fixture_a, tmp_path):
        expr = self._with_controls(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(self.CONTROLS))
        table = _read(sdio, tmp_path / "d", read_images=False, controls="drop")["cell_data"]

        genes = [c for c in expr.columns if c.startswith("Gene_")]
        assert table.var_names.tolist() == genes
        assert set(table.var["feature_types"]) == {"Gene Expression"}
        np.testing.assert_array_equal(table.X.toarray(), self._cells(expr, table.obs_names)[genes].to_numpy())
        assert table.varm["fov_bg_signal"].index.tolist() == genes

    def test_round_trip(self, sdio, fixture_a, tmp_path):
        import spatialdata as sd

        self._with_controls(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(self.CONTROLS))
        sdata = _read(sdio, tmp_path / "d", read_images=False)
        sdata.write(tmp_path / "x.zarr")
        back = sd.read_zarr(tmp_path / "x.zarr")["cell_data"]
        pd.testing.assert_frame_equal(back.var, sdata["cell_data"].var)
        assert (back.X != sdata["cell_data"].X).nnz == 0

    @pytest.mark.parametrize("controls", ["keep", "drop"])
    def test_multimodal_protein_is_typed_and_never_dropped(self, sdio, fixture_multimodal, tmp_path, controls):
        unverified = ["Channel-DNA", "Ms IgG1", "Rb IgG"]
        self._with_controls(fixture_multimodal, tmp_path / "mm", "S0RNA_exprMat_file.csv", list(self.CONTROLS))
        self._with_controls(tmp_path / "mm", tmp_path / "p", "S0Protein_exprMat_file.csv", unverified)
        sdata = sdio.cosmx(tmp_path / "p", n_workers=1, read_transcripts=False, read_images=False, controls=controls)

        rna, protein = sdata["RNA"], sdata["Protein"]
        assert rna.n_vars == N_GENES + (len(self.CONTROLS) if controls == "keep" else 0)
        assert protein.var["feature_types"].to_dict() == {
            **{f"Gene_{i}": "Protein Expression" for i in range(N_GENES)},
            **dict.fromkeys(unverified, "unverified"),
        }


class TestUnassignedPerFov:
    """The exprMat's cell_ID == 0 rows are kept as read in their own table, never as cells."""

    _with_bg = TestFeatureTypes._with_controls

    def test_counts_land_exactly_and_cells_unchanged(self, sdio, fixture_a, tmp_path):
        expr = self._with_bg(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(TestFeatureTypes.CONTROLS))
        sdata = _read(sdio, tmp_path / "d", read_images=False)
        plain = _read(sdio, fixture_a, read_images=False)["cell_data"]
        cells, un = sdata["cell_data"], sdata["unassigned_per_fov"]

        bg = expr[expr["cell_ID"] == 0]
        features = expr.columns[2:].tolist()
        assert un.obs_names.tolist() == bg["fov"].astype(str).tolist()
        assert un.obs["fov"].tolist() == bg["fov"].tolist()
        np.testing.assert_array_equal(un.X.toarray(), bg[features].to_numpy())
        pd.testing.assert_frame_equal(un.var, cells.var)
        assert un.uns["cosmx_unassigned"] == {
            "source": "exprMat rows with cell_ID == 0",
            "n_rows": len(bg),
            "n_fovs": bg["fov"].nunique(),
            "note": "cell_ID 0 rows of the exprMat (vendor definition: see vendor_definition)",
            "vendor_definition": "All transcripts not assigned to a cell are show with a cell_ID value of 0.",
            "vendor_source": "https://nanostring.com/wp-content/uploads/2024/11/MK6578_CosMx_Human_Lymph_Node_FFPE_Dataset_webpage.html",
            "lossless_copy": 'tables["unassigned_per_fov"] is the lossless copy of the exprMat cell_ID == 0 rows, with slide ids; '
            'cell_data.varm["fov_bg_signal"] is kept for backward compatibility',
        }
        assert "spatialdata_attrs" not in un.uns  # annotates no element
        assert un.uns.get("spatialdata_io", {}).get("observation_unit") is None
        # the cell table is the one read without the cell_ID == 0 rows
        assert cells.obs_names.tolist() == plain.obs_names.tolist()
        np.testing.assert_array_equal(cells[:, plain.var_names].X.toarray(), plain.X.toarray())

    def test_drop_controls_filters_like_the_cell_table(self, sdio, fixture_a, tmp_path):
        expr = self._with_bg(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(TestFeatureTypes.CONTROLS))
        sdata = _read(sdio, tmp_path / "d", read_images=False, controls="drop")
        un = sdata["unassigned_per_fov"]
        genes = [c for c in expr.columns if c.startswith("Gene_")]
        pd.testing.assert_frame_equal(un.var, sdata["cell_data"].var)
        assert un.var_names.tolist() == genes
        np.testing.assert_array_equal(un.X.toarray(), expr.loc[expr["cell_ID"] == 0, genes].to_numpy())

    def test_round_trip(self, sdio, fixture_a, tmp_path):
        import spatialdata as sd

        self._with_bg(fixture_a, tmp_path / "d", "S0_exprMat_file.csv.gz", list(TestFeatureTypes.CONTROLS))
        sdata = _read(sdio, tmp_path / "d", read_images=False)
        sdata.write(tmp_path / "x.zarr")
        back = sd.read_zarr(tmp_path / "x.zarr")
        for name in ("cell_data", "unassigned_per_fov"):
            assert (back[name].X != sdata[name].X).nnz == 0
            pd.testing.assert_frame_equal(back[name].var, sdata[name].var)
        pd.testing.assert_frame_equal(back["unassigned_per_fov"].obs, sdata["unassigned_per_fov"].obs)
        assert back["unassigned_per_fov"].uns["cosmx_unassigned"] == sdata["unassigned_per_fov"].uns["cosmx_unassigned"]

    def test_no_table_without_cell_id_zero_rows(self, sdio, fixture_a):
        assert "unassigned_per_fov" not in _read(sdio, fixture_a, read_images=False).tables

    def test_multimodal_one_table_per_modality(self, sdio, fixture_multimodal, tmp_path):
        rna = self._with_bg(fixture_multimodal, tmp_path / "mm", "S0RNA_exprMat_file.csv", [])
        prot = self._with_bg(tmp_path / "mm", tmp_path / "p", "S0Protein_exprMat_file.csv", [])
        sdata = sdio.cosmx(tmp_path / "p", n_workers=1, read_transcripts=False, read_images=False)

        for mod, expr in (("RNA", rna), ("Protein", prot)):
            un = sdata[f"unassigned_per_fov_{mod}"]
            bg = expr[expr["cell_ID"] == 0]
            np.testing.assert_array_equal(un.X.toarray(), bg[un.var_names].to_numpy())
            pd.testing.assert_frame_equal(un.var, sdata[mod].var)
        assert sdata["unassigned_per_fov_Protein"].uns["cosmx_unassigned"]["note"] == (
            "cell_ID 0 rows of the exprMat (vendor definition: pending)"
        )
        assert "vendor_definition" not in sdata["unassigned_per_fov_Protein"].uns["cosmx_unassigned"]
        assert "vendor_definition" in sdata["unassigned_per_fov_RNA"].uns["cosmx_unassigned"]

    def test_fov_ids_repeating_across_slides_are_keyed_by_slide(self):
        from spatialdata_io.readers.cosmx._reader import _unassigned_table

        bg = pd.DataFrame({"fov": [1, 1], "slide": ["A", "B"], "G1": [3, 4]})
        un = _unassigned_table(bg, pd.DataFrame(index=pd.Index(["G1"])), is_protein=False)
        assert un.obs_names.tolist() == ["A_1", "B_1"]
        assert un.obs["slide"].tolist() == ["A", "B"]
        assert un.uns["cosmx_unassigned"]["n_fovs"] == 2


# ═══════════════════════════════════════════════════════════════════════════
# mm-only FOV orientation from the export's global px, and the seam test
# ═══════════════════════════════════════════════════════════════════════════

# FOV 2 abuts FOV 1 in x and FOV 3 abuts it in y, in stage mm
_STAGE_MM = {1: (1.0, 2.0), 2: (1.0 + FOV_SIZE / MM_TO_PX, 2.0), 3: (1.0, 2.0 + FOV_SIZE / MM_TO_PX)}
_EXPORT_C = 50_000.0
# a fourth FOV, diagonal to FOV 1, for the FOVs the export does not resolve by themselves
_EXTRA_FOV, _EXTRA_MM = 4, (1.0 + FOV_SIZE / MM_TO_PX, 2.0 + FOV_SIZE / MM_TO_PX)


def _local_cells(n: int = N_CELLS_PER_FOV) -> list[tuple[int, float, float]]:
    """Cell id and local (x, y) centre: distinct on both axes, so each FOV's sign is resolvable."""
    s = FOV_SIZE / (n + 1)
    return [(c, s * c, s * (n + 1 - c) + 7.0) for c in range(1, n + 1)]


def _export_global(fov: int, x: float, y: float, rx: int, ry: int, x_sign: int = 1) -> tuple[float, float]:
    """The export's global px for a local px: local y always runs against global y (sign -1), as in every export of
    job 43237132; the relative signs (rx, ry) are those of report section 1 (Leuven_4: (-1, +1), GSM8554642: (+1, -1))."""
    xm, ym = _STAGE_MM[fov] if fov in _STAGE_MM else _EXTRA_MM
    return _EXPORT_C + rx * x_sign * xm * MM_TO_PX + x_sign * x, _EXPORT_C - ry * ym * MM_TO_PX - y


def _mm_only_export(
    root: Path,
    rx: int,
    ry: int,
    *,
    meta_global: bool = True,
    tx_global: bool = False,
    x_sign: int = 1,
    bump: float = 0,
    shift: float = 0,
    extra: str | None = None,
) -> Path:
    """Three mm-only FOVs, plus FOV 4 with one cell (``extra="single"``), with all cells (``"data"``) or in
    fov_positions only (``"empty"``). *shift* moves FOV 2's export global x by a constant (still a translation)."""
    fovs = list(_STAGE_MM)
    stage = _STAGE_MM | ({_EXTRA_FOV: _EXTRA_MM} if extra else {})
    prefix = "MMO"
    pos = pd.DataFrame(
        {"Slide": 1, "FOV": list(stage), "X_mm": [v[0] for v in stage.values()], "Y_mm": [v[1] for v in stage.values()]}
    )
    _write_csv(root / f"{prefix}_fov_positions_file.csv", pos)
    meta, poly, tx = [], [], []
    cells = dict.fromkeys(fovs, _local_cells()) | (
        {_EXTRA_FOV: [(1, 200.0, 300.0)]}
        if extra == "single"
        else {_EXTRA_FOV: _local_cells()}
        if extra == "data"
        else {}
    )
    for f, fov_cells in cells.items():
        for c, x, y in fov_cells:
            gx, gy = _export_global(f, x, y, rx, ry, x_sign)
            row = {"fov": f, "cell_ID": c, "CenterX_local_px": x, "CenterY_local_px": y}
            if meta_global:
                gx += (bump if (f, c) == (2, 3) else 0.0) + (shift if f == 2 else 0.0)
                row |= {"CenterX_global_px": gx, "CenterY_global_px": gy}
            meta.append(row)
            poly += _make_polygon_rows(f, c, x, y, r=3.0)
            for dx in (-2.0, 2.0):
                t = {"fov": f, "cell_ID": c, "x_local_px": x + dx, "y_local_px": y, "target": "Gene_0"}
                if tx_global:
                    t["x_global_px"], t["y_global_px"] = _export_global(f, x + dx, y, rx, ry, x_sign)
                else:  # _read_transcripts_csv needs the columns; NaN carries no frame
                    t["x_global_px"] = t["y_global_px"] = float("nan")
                tx.append(t)
    _write_csv(root / f"{prefix}_metadata_file.csv", pd.DataFrame(meta))
    _write_csv(root / f"{prefix}-polygons.csv", pd.DataFrame(poly))
    expr = _make_expr_mat(fovs)
    if extra in ("single", "data"):
        expr = pd.concat([expr, _make_expr_mat([_EXTRA_FOV], n_cells=1 if extra == "single" else N_CELLS_PER_FOV)])
    _write_csv(root / f"{prefix}_exprMat_file.csv", expr)
    _write_csv(root / f"{prefix}_tx_file.csv", pd.DataFrame(tx))
    return root


class TestMmOnlyOrientation:
    @staticmethod
    def _read(sdio, root, **kw):
        # the hub's read (spatialdata-db 420bf09 src/spatialdata_db/convert/cosmx.py:413-423), without images
        hub = {"read_labels": False, "polygons_as_labels": False, "read_polygons": True}
        return _read(sdio, root, fov_size_px=(FOV_SIZE, FOV_SIZE), **hub | kw)

    @staticmethod
    def _offsets(sdata, rx, ry, x_sign=1) -> np.ndarray:
        """Per cell, reader global polygon centre minus the export's global px."""
        from spatialdata import transform

        shapes = transform(sdata["cells_polygons"], to_coordinate_system="global")
        obs = sdata["cell_data"].obs.set_index("global_cell_id")
        c = shapes.geometry.centroid
        exp = np.array(
            [
                _export_global(
                    int(obs.at[g, "fov"]), obs.at[g, "CenterX_local_px"], obs.at[g, "CenterY_local_px"], rx, ry, x_sign
                )
                for g in shapes.index
            ]
        )
        return np.c_[c.x.to_numpy(), c.y.to_numpy()] - exp

    @pytest.mark.parametrize(("rx", "ry"), [(-1, 1), (1, -1)])
    def test_cells_land_at_the_export_global_px(self, sdio, tmp_path, rx, ry):
        sdata = self._read(sdio, _mm_only_export(tmp_path, rx, ry))
        assert sdata.attrs["cosmx"]["orientation"] == "from_export_global_px"
        assert "MMO_metadata_file.csv" in sdata.attrs["cosmx"]["orientation_reason"]
        assert sdata["cell_data"].n_obs == len(_STAGE_MM) * N_CELLS_PER_FOV
        np.testing.assert_allclose(self._offsets(sdata, rx, ry), 0.0, atol=1e-6)

    @pytest.mark.parametrize(("rx", "ry"), [(-1, 1), (1, -1)])
    def test_without_global_px_is_unverified_and_misplaced(self, sdio, tmp_path, rx, ry):
        # the placement before this fix (sign +1 on both axes against the mm positions): not a translation of the
        # export's frame, so no single offset maps the cells there
        sdata = self._read(sdio, _mm_only_export(tmp_path, rx, ry, meta_global=False))
        assert sdata.attrs["cosmx"]["orientation"] == "unverified"
        assert "neither the metadata" in sdata.attrs["cosmx"]["orientation_reason"]
        d = self._offsets(sdata, rx, ry)
        assert (d.max(axis=0) - d.min(axis=0)).max() > 100

    def test_transcripts_settle_the_frame_without_metadata_global_px(self, sdio, tmp_path):
        from spatialdata import transform

        root = _mm_only_export(tmp_path, -1, 1, meta_global=False, tx_global=True)
        sdata = self._read(sdio, root, read_transcripts=True)
        assert sdata.attrs["cosmx"]["orientation"] == "from_export_global_px"
        assert "MMO_tx_file.csv" in sdata.attrs["cosmx"]["orientation_reason"]
        np.testing.assert_allclose(self._offsets(sdata, -1, 1), 0.0, atol=1e-6)
        pts = transform(sdata["points"], to_coordinate_system="global").compute()
        exp = np.array(
            [
                _export_global(f, x, y, -1, 1)
                for f, x, y in pts[["fov", "x_local_px", "y_local_px"]].itertuples(index=False)
            ]
        )
        np.testing.assert_allclose(pts[["x", "y"]].to_numpy(), exp, atol=1e-6)

    def test_cells_lie_in_their_fov_boxes(self, sdio, tmp_path):
        from spatialdata import transform

        sdata = self._read(sdio, _mm_only_export(tmp_path, -1, 1), add_fovs_as_shapes=True)
        boxes = transform(sdata["fov_boxes"], to_coordinate_system="global").set_index("fov")
        cells = transform(sdata["cells_polygons"], to_coordinate_system="global")
        fov = sdata["cell_data"].obs.set_index("global_cell_id").loc[cells.index, "fov"].astype(int)
        assert all(boxes.geometry[f].contains(g) for f, g in zip(fov, cells.geometry, strict=True))

    def test_fov_with_one_local_px_takes_the_runs_sign(self, sdio, tmp_path):
        sdata = self._read(sdio, _mm_only_export(tmp_path, -1, 1, extra="single"))
        cosmx = sdata.attrs["cosmx"]
        assert cosmx["orientation"] == "from_export_global_px"
        assert "1 FOV(s) with one distinct local x px take the run's x sign +1" in cosmx["orientation_reason"]
        assert "1 FOV(s) with one distinct local y px take the run's y sign -1" in cosmx["orientation_reason"]
        assert sdata["cell_data"].n_obs == len(_STAGE_MM) * N_CELLS_PER_FOV + 1
        np.testing.assert_allclose(self._offsets(sdata, -1, 1), 0.0, atol=1e-6)

    @pytest.mark.parametrize(("rx", "ry"), [(-1, 1), (1, -1)])
    def test_fov_without_data_lands_where_the_export_frame_puts_it(self, sdio, tmp_path, rx, ry):
        # sddb-lead ruling 03:17 (i): through the run's own mm -> export px relation, fitted on the FOVs with data
        from spatialdata import transform

        sdata = self._read(sdio, _mm_only_export(tmp_path / "e", rx, ry, extra="empty"), add_fovs_as_shapes=True)
        cosmx = sdata.attrs["cosmx"]
        assert cosmx["orientation"] == "from_export_global_px"
        assert (
            "1 empty FOVs placed from the run's mm→px relation (max fit residual 0.00 px over 3 data FOVs"
            in (cosmx["orientation_reason"])
        )
        assert cosmx["orientation_reason"].endswith(f"FOV(s) [{_EXTRA_FOV}]")
        np.testing.assert_allclose(self._offsets(sdata, rx, ry), 0.0, atol=1e-6)

        full = self._read(sdio, _mm_only_export(tmp_path / "d", rx, ry, extra="data"), add_fovs_as_shapes=True)
        assert full.attrs["cosmx"]["orientation"] == "from_export_global_px"
        box, data_box = (
            transform(s["fov_boxes"], to_coordinate_system="global").set_index("fov").geometry[_EXTRA_FOV]
            for s in (sdata, full)
        )
        assert box.equals_exact(data_box, 1e-6)

    def test_data_fovs_off_one_mm_relation_leave_the_empty_fov_without_a_box(self, sdio, tmp_path):
        # sddb-lead ruling 03:42 (b): no raise; data FOVs stay at their export px, the empty FOV is unverified, no box
        from spatialdata import transform

        sdata = self._read(sdio, _mm_only_export(tmp_path, -1, 1, shift=10.0, extra="empty"), add_fovs_as_shapes=True)
        cosmx = sdata.attrs["cosmx"]
        assert cosmx["orientation"] == "from_export_global_px, 1 empty FOV unverified (no box)"
        assert (
            "1 empty FOVs unverified (no box): the run's mm→px relation does not fit: max residual 5.0 px over 3 "
            "data FOVs (worst FOV" in cosmx["orientation_reason"]
        )
        assert cosmx["orientation_reason"].endswith(f"FOV(s) [{_EXTRA_FOV}]")
        assert sorted(sdata["fov_boxes"]["fov"].astype(int)) == sorted(_STAGE_MM)
        shifted = self._offsets(sdata, -1, 1)
        fov = (
            sdata["cell_data"]
            .obs.set_index("global_cell_id")
            .loc[transform(sdata["cells_polygons"], to_coordinate_system="global").index, "fov"]
        )
        np.testing.assert_allclose(shifted[:, 0], np.where(fov.to_numpy() == 2, 10.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(shifted[:, 1], 0.0, atol=1e-6)
        assert sdata["cell_data"].n_obs == len(_STAGE_MM) * N_CELLS_PER_FOV
        # without an empty FOV nothing is fitted, so the same shift reads plainly
        plain = self._read(sdio, _mm_only_export(tmp_path / "n", -1, 1, shift=10.0))
        assert plain.attrs["cosmx"]["orientation"] == "from_export_global_px"

    def test_fov_without_data_and_no_fit_is_unverified(self):
        from spatialdata_io.readers.cosmx._orientation import _orient_mm_only

        locs = pd.DataFrame({"xmin": [10.0, 5000.0], "ymin": [20.0, 20.0], "flip_y": True}, index=pd.Index([1, 2]))
        out, notes, unverified, dropped = _orient_mm_only(
            locs, {1: {"x": (1, 100.0, 0.0), "y": (-1, 0.0, 900.0)}}, (50, 50)
        )
        assert (unverified, dropped) == ([2], [])
        assert "fewer than 2 FOVs have data" in notes[-1]
        assert out.loc[2, ["xmin", "ymin", "flip_y"]].tolist() == [5000.0, 20.0, True]
        assert out.loc[1, ["xmin", "ymin", "flip_y"]].tolist() == [100.0, 850.0, False]

    def test_not_a_translation_raises(self, sdio, tmp_path):
        with pytest.raises(ValueError, match="not a translation of the local px"):
            self._read(sdio, _mm_only_export(tmp_path, -1, 1, bump=10.0))

    def test_global_x_against_local_x_raises(self, sdio, tmp_path):
        with pytest.raises(ValueError, match="global x runs against the local x px"):
            self._read(sdio, _mm_only_export(tmp_path, 1, -1, x_sign=-1))

    def test_px_mm_records_its_source(self, sdio, fixture_a):
        assert _read(sdio, fixture_a).attrs["cosmx"]["orientation"] == "fov_positions_px_mm"


def _seam_export(root: Path, rx: int, ry: int, size: int = 512, grid: int = 4, n: int = 40_000) -> Path:
    """grid x grid mm-only FOVs over one smooth random tissue, laid out with relative signs (rx, ry): a FOV at stage
    origin (X0, Y0) covers [X0, X0 + size] for sign +1 and [X0 - size, X0] for -1, local x = (X - X0) / rx."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    cell, origin = 8.0, -2.0 * size  # field[0, 0] sits at global (origin, origin)
    field = gaussian_filter(rng.normal(size=(int((grid + 4) * size / cell),) * 2), 8)
    field = (field - field.min()) / (field.max() - field.min())  # acceptance probability
    stage = {1 + i + grid * j: (i * size, j * size) for i in range(grid) for j in range(grid)}
    pos, tx = [], []
    for f, (x0, y0) in stage.items():
        pos.append({"Slide": 1, "FOV": f, "X_mm": x0 / MM_TO_PX, "Y_mm": y0 / MM_TO_PX})
        lx, ly = rng.uniform(0, size, n), rng.uniform(0, size, n)
        gx, gy = x0 + rx * lx, y0 + ry * ly
        keep = rng.uniform(0, 1, n) < field[((gy - origin) / cell).astype(int), ((gx - origin) / cell).astype(int)]
        tx.append(pd.DataFrame({"fov": f, "cell_ID": 0, "x_local_px": lx[keep], "y_local_px": ly[keep], "target": "g"}))
    _write_csv(root / "SEAM_fov_positions_file.csv", pd.DataFrame(pos))
    _write_csv(root / "SEAM_tx_file.csv", pd.concat(tx))
    _write_csv(root / "SEAM_exprMat_file.csv", _make_expr_mat(list(stage)))
    return root


class TestCheckFovOrientation:
    @pytest.mark.parametrize(("rx", "ry"), [(-1, 1), (1, -1)])
    def test_right_orientation_scores_clearly_higher(self, tmp_path, rx, ry):
        from spatialdata_io.readers.cosmx import check_fov_orientation

        res = check_fov_orientation(_seam_export(tmp_path, rx, ry), fov_size_px=(512, 512))
        assert res["winner"] == {"x": rx, "y": ry}
        for ax, s in (("x", rx), ("y", ry)):
            right, wrong = res[ax][f"{s:+d}"], res[ax][f"{-s:+d}"]
            assert right["n_pairs"] > 0 and wrong["n_pairs"] > 0
            assert right["median_r"] - wrong["median_r"] > 0.3, res


def test_cellstats_stitcher_places_with_the_given_fov_table(tmp_path):
    """An mm-only run oriented from the export's global px hands its FOV table to the CellStatsDir stitcher."""
    from spatialdata_io.readers.cosmx._io import _read_fov_locs
    from spatialdata_io.readers.cosmx._stitching import stitch_segmentation_label_image

    pos = tmp_path / "S0_fov_positions_file.csv"
    _write_csv(pos, pd.DataFrame({"FOV": [1], "X_mm": [1.0], "Y_mm": [2.0]}))
    cs = tmp_path / "CellStatsDir"
    _write_csv(
        cs / "S0_cell_info.csv", pd.DataFrame({"fov": [1] * N_CELLS_PER_FOV, "cellID": range(1, N_CELLS_PER_FOV + 1)})
    )
    _write_cell_label_tiff(cs / "FOV001" / "CellLabels_F001.tif", fov_size=FOV_SIZE)
    kw = {
        "path": tmp_path,
        "fov_position_file": str(pos),
        "cell_info_file": str(cs / "S0_cell_info.csv"),
        "dataset_id": "S0",
    }
    file_table, _ = stitch_segmentation_label_image(**kw)
    oriented = _read_fov_locs(pos, fov_size=(FOV_SIZE, FOV_SIZE)).assign(flip_y=False, frame="export_global_px")
    given, _ = stitch_segmentation_label_image(**kw, fov_locs=oriented)
    np.testing.assert_array_equal(np.asarray(given), np.asarray(file_table)[::-1, :])


def test_vendor_frame_offset_is_recorded_when_one_translation():
    from spatialdata_io.readers.cosmx._reader import _vendor_frame_offset

    # sddb_hwz6am5fuv: the vendor's global y is fov_y - y_local; io places y at fov_y + (4256 - y_local)
    fov_locs = pd.DataFrame({"xmin": [21280.0, 25536.0], "ymin": [123424.0, 123424.0]}, index=[1, 2])
    obs = pd.DataFrame({"fov": [1, 1, 2], "CenterX_local_px": [4170, 3109, 10], "CenterY_local_px": [88, 758, 4000]})
    obs["CenterX_global_px"] = obs["fov"].map(fov_locs["xmin"]) + obs["CenterX_local_px"]
    obs["CenterY_global_px"] = obs["fov"].map(fov_locs["ymin"]) - obs["CenterY_local_px"]
    info = _vendor_frame_offset(obs, fov_locs, 4256.0)
    assert info["offset_px"] == [0.0, 4256.0] and info["columns"] == ["CenterX_global_px", "CenterY_global_px"]
    obs["CenterY_global_px"] = obs["fov"].map(fov_locs["ymin"]) + obs["CenterY_local_px"]  # mirrored: no translation
    assert "offset_px" not in _vendor_frame_offset(obs, fov_locs, 4256.0)


class TestTranscriptColumnsAreKept:
    """No column of the transcript file is dropped without an error (`z` was, spatialdata's 2D points ignore it)."""

    def _read(self, tmp_path, big, monkeypatch, **columns):
        import spatialdata_io as sdio
        from spatialdata_io.readers.cosmx import _reader

        (tmp_path / "in").mkdir()
        root = TestTranscriptAlignmentE2E._build(tmp_path / "in", "S0", 0.0)
        (src,) = root.glob("*_tx_file.csv.gz")
        df = pd.read_csv(src)
        for name, value in columns.items():
            df[name] = value(len(df)) if callable(value) else value
        _write_csv(src, df, compress=True)
        monkeypatch.setattr(_reader, "_maybe_warn_big_file", lambda *a, **kw: big)
        sdata = sdio.cosmx(
            root, n_workers=1, read_transcripts=True, read_proteins=False, polygons_as_labels=False, flip_image=True
        )
        return df, sdata

    @pytest.mark.parametrize("big", [False, True])
    def test_z_is_kept_as_z_plane(self, tmp_path, big, monkeypatch):
        df, sdata = self._read(tmp_path, big, monkeypatch, z=lambda n: np.arange(n) % 9)
        (name,) = sdata.points
        points = sdata.points[name].compute()
        assert points["z_plane"].dtype.kind == "i" and "z" not in points
        assert np.array_equal(
            points.sort_values(["fov", "cell_ID"])["z_plane"], df.sort_values(["fov", "cell_ID"])["z"]
        )
        assert sdata.attrs["cosmx"]["transcript_columns_renamed"] == {name: {"z_plane": "z"}}

    def test_z_plane_survives_writing(self, tmp_path, monkeypatch):
        import spatialdata as sd

        df, sdata = self._read(tmp_path, False, monkeypatch, z=lambda n: np.arange(n) % 9)
        sdata.write(tmp_path / "s.zarr")
        back = sd.read_zarr(tmp_path / "s.zarr")
        (name,) = back.points
        assert sorted(back.points[name].compute()["z_plane"]) == sorted(df["z"])
        assert back.attrs["cosmx"]["transcript_columns_renamed"] == {name: {"z_plane": "z"}}

    @pytest.mark.parametrize("big", [False, True])
    def test_every_column_of_the_file_is_in_the_points(self, tmp_path, big, monkeypatch):
        df, sdata = self._read(tmp_path, big, monkeypatch, CellComp="Nuclear", codeword=7)
        (name,) = sdata.points
        assert set(df.columns) <= set(sdata.points[name].columns)
        assert "transcript_columns_renamed" not in sdata.attrs["cosmx"]

    @pytest.mark.parametrize("big", [False, True])
    def test_the_deposited_global_positions_are_kept(self, tmp_path, big, monkeypatch):
        # deposited positions that differ from the stitched ones, which the reader writes to x_global_px / y_global_px
        df, sdata = self._read(
            tmp_path,
            big,
            monkeypatch,
            x_global_px=lambda n: np.arange(n) + 0.25,
            y_global_px=lambda n: np.arange(n) + 1000,
        )
        (name,) = sdata.points
        points = sdata.points[name].compute().sort_values(["fov", "cell_ID"])
        df = df.sort_values(["fov", "cell_ID"])
        assert np.array_equal(points["x_global_px_deposited"], df["x_global_px"])
        assert np.array_equal(points["y_global_px_deposited"], df["y_global_px"])
        assert not np.array_equal(points["x_global_px"], df["x_global_px"])

    @pytest.mark.parametrize("missing", ["x_local_px", "y_local_px"])
    def test_positions_that_are_not_overwritten_have_no_second_column(self, tmp_path, missing, monkeypatch):
        import spatialdata_io as sdio

        (tmp_path / "in").mkdir()
        root = TestTranscriptAlignmentE2E._build(tmp_path / "in", "S0", 0.0)
        (src,) = root.glob("*_tx_file.csv.gz")
        _write_csv(src, pd.read_csv(src).drop(columns=missing), compress=True)
        sdata = sdio.cosmx(
            root, n_workers=1, read_transcripts=True, read_proteins=False, polygons_as_labels=False, flip_image=True
        )
        (points,) = sdata.points.values()
        assert not [c for c in points.columns if c.endswith("_deposited")]

    @pytest.mark.parametrize("big", [False, True])
    @pytest.mark.parametrize("z", [0.5, float("nan")])
    def test_a_z_that_is_no_plane_index_is_refused(self, tmp_path, big, z, monkeypatch):
        with pytest.raises(ValueError, match="plane index"):
            self._read(tmp_path, big, monkeypatch, z=lambda n: np.where(np.arange(n) == 0, z, 1.0))

    @pytest.mark.parametrize("big", [False, True])
    @pytest.mark.parametrize("name", ["x", "y", "z_plane", "global_cell_id"])
    def test_a_column_the_reader_would_overwrite_is_refused(self, tmp_path, big, name, monkeypatch):
        with pytest.raises(ValueError, match="overwritten"):
            self._read(tmp_path, big, monkeypatch, **{name: 1})


def test_a_transcript_column_lost_by_the_parser_is_refused(monkeypatch):
    from spatialdata_io.readers._utils._utils import _check_columns_kept

    points = pd.DataFrame(columns=["x", "y", "gene"])
    _check_columns_kept(["", "gene", "a"], pd.DataFrame(columns=["", "x", "gene", "b"]), renamed={"a": "b"})
    with pytest.raises(ValueError, match=r"\['z'\] are not in the stored points"):
        _check_columns_kept(["gene", "z"], points, renamed={})
    with pytest.raises(ValueError, match="Unnamed: 0"):
        _check_columns_kept(["gene", "Unnamed: 0"], points, renamed={})


def test_degenerate_polygons_are_kept_in_attrs(tmp_path):
    # GSM9539188: polygons of 1-2 vertices or 3 collinear ones are no shape; their vertices are kept, not dropped
    import pandas as pd

    from spatialdata_io.readers.cosmx._io import _read_polygons_csv

    rows = [(1, 1, x, y) for x, y in ((0, 0), (10, 0), (10, 10), (0, 10))]  # a square
    rows += [(1, 2, 5, 5), (1, 2, 6, 6)]  # 2 vertices
    rows += [(1, 3, 0, 0), (1, 3, 1, 1), (1, 3, 2, 2)]  # 3 collinear
    p = tmp_path / "x-polygons.csv"
    pd.DataFrame(rows, columns=["fov", "cellID", "x_local_px", "y_local_px"]).to_csv(p, index=False)
    fov_locs = pd.DataFrame({"xmin": [0.0], "ymin": [0.0], "ymax": [100.0]}, index=pd.Index([1], name="fov"))
    pdf = _read_polygons_csv(p, fov_locs=fov_locs, use_polars=True, fov_height=100.0)
    assert len(pdf) == 1
    deg = pdf.attrs["degenerate_polygons"]
    assert (deg["n"], deg["n_cells_without_polygon"]) == (2, 2)
    assert sorted(zip(deg["cells"], deg["n_vertices"], strict=True)) == [("1_2", 2), ("1_3", 3)]
    assert sorted(deg["vertex_x_local_px"]) == [0.0, 1.0, 2.0, 5.0, 6.0]


def test_px_mm_positions_place_local_px_as_the_export_does(tmp_path):
    """AtoMx px + mm positions: the export's global y is Y_px - y_local (GSM9170946), not Y_px + height - y_local."""
    from spatialdata_io.readers.cosmx._io import _read_fov_locs, place_local_in_fov_grid
    from spatialdata_io.readers.cosmx._orientation import _orient_fov_locs

    pos = tmp_path / "fov_positions_file.csv"
    pd.DataFrame(
        {
            "FOV": [1, 2],
            "x_global_px": [100, 5000],
            "y_global_px": [9000, 20000],
            "x_global_mm": [0.0, 0.6],
            "y_global_mm": [1.1, 2.4],
        }
    ).to_csv(pos, index=False)
    # the flat-file reader reads the positions without a FOV size, then orients them with it (_reader.py)
    locs, orientation = _orient_fov_locs(_read_fov_locs(pos), pos, [], (4256.0, 4256.0))
    assert orientation["orientation"] == "fov_positions_px_mm"
    tx = pd.DataFrame({"fov": [1, 2, 2], "x_local_px": [10.0, 0.0, 4000.0], "y_local_px": [20.0, 0.0, 4000.0]})
    out = place_local_in_fov_grid(tx, locs, fov_height=4256.0)
    np.testing.assert_allclose(out["x_global_px"], [110.0, 5000.0, 9000.0])
    np.testing.assert_allclose(out["y_global_px"], [8980.0, 20000.0, 16000.0])


def test_transcripts_in_a_fov_without_position_are_refused():
    """Audit item 3: a transcript FOV missing from the FOV table must raise, not get NaN coordinates."""
    from types import SimpleNamespace

    import dask.dataframe as dd

    from spatialdata_io.readers.cosmx._reader import CosMxDatasetReader

    locs = pd.DataFrame({"xmin": [0.0, 100.0], "ymin": [0.0, 0.0], "flip_y": [True, True]}, index=[1, 2])
    df = dd.from_pandas(
        pd.DataFrame({"fov": [1, 2, 3], "x_local_px": [1.0, 2, 3], "y_local_px": [1.0, 2, 3]}), npartitions=1
    )
    fake = SimpleNamespace(fov_locs=locs, _fov_height=50)
    with pytest.raises(ValueError, match=r"FOV\(s\) \[3\]"):
        CosMxDatasetReader._place_transcripts(fake, df)
    placed = CosMxDatasetReader._place_transcripts(fake, df[df["fov"] < 3]).compute()
    assert placed[["x_global_px", "y_global_px"]].notna().all().all()


def test_native_rows_flipped_is_decided_two_sided(tmp_path):
    """Audit item 2: the raster orientation comes from CellLabels vs centroids, both readings, else it raises."""
    import tifffile

    from spatialdata_io.readers.cosmx._stitching import native_rows_flipped

    lab = np.zeros((40, 60), dtype=np.uint16)
    centres = pd.DataFrame({"fov": [1, 1], "cell_ID": [1, 2], "x": [10.0, 40.0], "y": [5.0, 30.0]})
    lab[40 - 1 - 5 - 2 : 40 - 1 - 5 + 3, 8:13] = 1  # stored bottom-up: row = height - 1 - y
    lab[40 - 1 - 30 - 2 : 40 - 1 - 30 + 3, 38:43] = 2
    tifffile.imwrite(tmp_path / "CellLabels_F001.tif", lab)
    tifs = {1: tmp_path / "CellLabels_F001.tif"}
    assert native_rows_flipped(tifs, centres) is True
    tifffile.imwrite(tmp_path / "CellLabels_F001.tif", lab[::-1])
    assert native_rows_flipped(tifs, centres) is False
    tifffile.imwrite(tmp_path / "CellLabels_F001.tif", np.zeros_like(lab))
    with pytest.raises(ValueError, match="orientation is not clear"):
        native_rows_flipped(tifs, centres)


def test_tile_flip_combines_orientation_and_flip_y():
    from spatialdata_io.readers.cosmx._stitching import _tile_flip

    locs = pd.DataFrame({"flip_y": [True, False]}, index=[1, 2])
    # bottom-up rows (Run5469_S2) are reversed for y = y0 + y_local, kept for y = y0 + height - y_local
    assert (_tile_flip(locs, 1, True), _tile_flip(locs, 2, True)) == (True, False)
    assert (_tile_flip(locs, 1, False), _tile_flip(locs, 2, False)) == (False, True)


def test_label_stitch_scratch_is_removed_and_ids_are_unsigned(tmp_path, monkeypatch):
    """Audit item 14: CellLabels are streamed tile by tile into an unsigned canvas whose scratch folder goes with it."""
    import gc
    import tempfile

    from spatialdata_io.readers.cosmx._stitching import _read_stitched_cell_labels_from_dir

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    labels_dir = tmp_path / "CellLabels"
    for fov in (1, 2):
        _write_cell_label_tiff(labels_dir / f"CellLabels_F{fov:03d}.tif", n_cells=3, fov_size=FOV_SIZE)
    locs = pd.DataFrame(
        {"xmin": [0.0, float(FOV_SIZE)], "ymin": [0.0, 0.0], "flip_y": [True, True]}, index=pd.Index([1, 2], name="fov")
    )
    luts = {f: np.arange(4) + (f * 10) * (np.arange(4) > 0) for f in (1, 2)}
    stitched, ids, _ = _read_stitched_cell_labels_from_dir(
        labels_dir, locs, native_flipped=False, fov_local_to_global=luts, fov_size=(FOV_SIZE, FOV_SIZE)
    )
    assert stitched.dtype == np.uint32 and ids == {11, 12, 13, 21, 22, 23}
    assert len(list(scratch.iterdir())) == 1
    del stitched
    gc.collect()
    assert not list(scratch.iterdir())
