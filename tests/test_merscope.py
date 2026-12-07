from __future__ import annotations

import shutil
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import shapely
from scipy.sparse import issparse
from shapely.geometry import MultiPolygon, Polygon
from spatialdata import read_zarr
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io._constants._constants import MerscopeKeys
from spatialdata_io.readers.merscope import (
    _dask_image_load_merscope,
    _get_channel_names,
    _get_reader,
    _rioxarray_load_merscope,
    merscope,
)

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


@pytest.fixture
def broken_rioxarray(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shadow `rioxarray` with a module that can be found but not imported.

    This is what a `rioxarray` installation with a broken `rasterio` looks like.
    """
    (tmp_path / "rioxarray.py").write_text("raise ModuleNotFoundError(\"No module named 'rasterio'\")\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "rioxarray", raising=False)


def test_get_reader_honours_an_explicit_backend() -> None:
    assert _get_reader("rioxarray") is _rioxarray_load_merscope
    assert _get_reader("dask_image") is _dask_image_load_merscope


@pytest.mark.usefixtures("broken_rioxarray")
def test_get_reader_falls_back_when_rioxarray_cannot_be_imported() -> None:
    """A `rioxarray` that is installed but raises on import must not select the rioxarray backend."""
    assert _get_reader(None) is _dask_image_load_merscope


GENES = ["GeneA", "GeneB", "GeneC"]
BLANKS = ["Blank-1", "Blank-2"]
CELL_IDS = ["1001", "1002", "1003", "1004"]


def _square(cx: float, cy: float, r: float = 1.0) -> Polygon:
    return Polygon([(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)])


def _write_dataset(
    root: Path,
    *,
    with_images_transform: bool = True,
    polygon_geometry: bool = False,
) -> Path:
    """Write a tiny standard-layout MERSCOPE dataset and return the region directory."""
    region = root / "region0"
    region.mkdir(parents=True)

    rng = np.random.default_rng(0)
    xs = [10.0 * i for i in range(len(CELL_IDS))]
    ys = [5.0 * i for i in range(len(CELL_IDS))]

    # counts: cells x (genes + blanks)
    counts = pd.DataFrame(
        rng.integers(0, 5, size=(len(CELL_IDS), len(GENES) + len(BLANKS))),
        index=pd.Index(CELL_IDS, name="cell"),
        columns=GENES + BLANKS,
    )
    counts.to_csv(region / "cell_by_gene.csv")

    # metadata: same cell order as the counts (as Vizgen writes them)
    meta = pd.DataFrame(
        {"center_x": xs, "center_y": ys, "volume": 1.0},
        index=pd.Index(CELL_IDS, name="EntityID"),
    )
    meta.to_csv(region / "cell_metadata.csv")

    # transcripts: every gene appears; include the junk/local columns a real file carries
    tx = pd.DataFrame(
        {
            "barcode_id": range(len(GENES) * 2),
            "global_x": np.tile(xs[: len(GENES)], 2),
            "global_y": np.tile(ys[: len(GENES)], 2),
            "global_z": 0.0,
            "x": 0.0,
            "y": 0.0,
            "fov": 0,
            "gene": GENES + GENES,
            "transcript_id": [f"t{i}" for i in range(len(GENES) * 2)],
            "cell_id": -1,
        }
    )
    tx.to_csv(region / "detected_transcripts.csv")

    # boundaries parquet with a capital "Geometry" column (as Vizgen VPT writes)
    import geopandas as gpd

    geoms = []
    for cx, cy in zip(xs, ys, strict=True):
        sq = _square(cx, cy)
        geoms.append(sq if polygon_geometry else MultiPolygon([sq]))
    gdf = gpd.GeoDataFrame({"EntityID": CELL_IDS, "ZIndex": 0}, geometry=geoms).rename_geometry("Geometry")
    gdf.to_parquet(region / "cell_boundaries.parquet")

    if with_images_transform:
        images = region / "images"
        images.mkdir()
        (images / "micron_to_mosaic_pixel_transform.csv").write_text("1.0 0.0 0.0\n0.0 1.0 0.0\n0.0 0.0 1.0\n")

    return region


def test_table_is_sparse_and_values_aligned(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path)
    sdata = merscope(region, mosaic_images=False)
    adata = sdata["table"]

    # X must be sparse (like the other scverse readers), not a dense int64 array
    assert issparse(adata.X), f"table X should be sparse, got {type(adata.X)}"

    # values / var names stay correct (reader preserves the count-matrix row order)
    counts = pd.read_csv(region / "cell_by_gene.csv", index_col=0)
    np.testing.assert_array_equal(adata.to_df()[GENES].to_numpy(), counts[GENES].to_numpy())
    assert list(adata.var_names) == GENES + BLANKS


def test_blanks_stay_in_x(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path)
    sdata = merscope(region, mosaic_images=False, transcripts=False, cells_boundaries=False)
    table = sdata["table"]
    counts = pd.read_csv(region / "cell_by_gene.csv", index_col=0)
    assert table.var_names.tolist() == counts.columns.tolist()
    assert table.var["feature_types"].tolist() == ["Gene Expression"] * len(GENES) + ["Blank Codeword"] * len(BLANKS)
    np.testing.assert_array_equal(table.X.toarray(), counts.to_numpy())
    assert "blank" not in table.obsm

    sdata.write(tmp_path / "x.zarr")
    back = read_zarr(tmp_path / "x.zarr")["table"]
    pd.testing.assert_frame_equal(back.var, table.var)
    np.testing.assert_array_equal(back.X.toarray(), counts.to_numpy())


def test_drop_controls(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path)
    table = merscope(region, mosaic_images=False, transcripts=False, cells_boundaries=False, controls="drop")["table"]
    counts = pd.read_csv(region / "cell_by_gene.csv", index_col=0)
    assert table.var_names.tolist() == GENES
    np.testing.assert_array_equal(table.X.toarray(), counts[GENES].to_numpy())


def test_reading_does_not_warn_about_deprecated_dtype(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merscope(region, mosaic_images=False, transcripts=False, cells_boundaries=False)
    assert not any("dtype argument is deprecated" in str(w.message) for w in caught)


def test_transcript_gene_categories_known_across_partitions(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    # A gene confined to a later dask partition must survive. Force >=2 partitions by shrinking the
    # reader's dd.read_csv blocksize; "GeneC" only appears in the tail, so the first partition does not
    # contain it -> on the unfixed reader its transcripts become NaN.
    import dask.dataframe as dd

    region = _write_dataset(tmp_path)
    genes = ["GeneA", "GeneB"] * 400 + ["GeneC"] * 20
    tx = pd.DataFrame({"global_x": 0.0, "global_y": 0.0, "global_z": 0.0, "gene": genes})
    tx.to_csv(region / "detected_transcripts.csv", index=False)
    read_csv = dd.read_csv
    monkeypatch.setattr(dd, "read_csv", lambda p, **kw: read_csv(p, blocksize="2kB", **kw))

    sdata = merscope(region, mosaic_images=False, cells_boundaries=False, cells_table=False)
    gene = next(iter(sdata.points.values()))["gene"]
    assert gene.npartitions >= 2
    assert gene.cat.known
    computed = gene.compute()
    assert not computed.isna().any()
    assert set(computed.astype(str).unique()) == set(GENES)


def test_read_without_images_directory(tmp_path: Path) -> None:
    # A dataset without the images/ dir must still read with the defaults (mosaic_images=True):
    # identity transform + no channels found, not a crash.
    region = _write_dataset(tmp_path, with_images_transform=False)
    sdata = merscope(region)
    assert "table" in sdata.tables
    assert len(sdata.images) == 0
    gdf = next(iter(sdata.shapes.values()))
    assert isinstance(get_transformation(gdf, "global"), Identity)


def test_vpt_dict_mode_accepts_string_paths(tmp_path: Path) -> None:
    # dict VPT mode with string paths must not crash on `.exists()`
    region = _write_dataset(tmp_path)
    vpt = {
        "cell_by_gene": str(region / "cell_by_gene.csv"),
        "cell_metadata": str(region / "cell_metadata.csv"),
        "cell_boundaries": str(region / "cell_boundaries.parquet"),
    }
    sdata = merscope(region, vpt_outputs=vpt, mosaic_images=False)
    assert "table" in sdata.tables
    assert len(sdata.shapes) == 1


@pytest.mark.parametrize(
    ("counts", "metadata", "transcripts"),
    [
        # BioImage Archive S-BIAD1093: <region>/Cellpose_polyT_CB3/cellpose_cell_by_gene.csv, transcripts in the region
        ("cellpose_cell_by_gene.csv", "cellpose_cell_metadata.csv", None),
        # Allen (BIL, merfish_output/cellpose_cyto2_nuclei/): all VPT outputs, transcripts included, in one folder
        ("cellpose-cell-by-gene.csv", "cellpose_metadata.csv", "cellpose-detected_transcripts.csv"),
    ],
)
def test_vpt_folder_with_prefixed_names(tmp_path: Path, counts: str, metadata: str, transcripts: str | None) -> None:
    region = _write_dataset(tmp_path)
    vpt = region / "Cellpose_polyT_CB3"
    vpt.mkdir()
    (region / "cell_by_gene.csv").rename(vpt / counts)
    (region / "cell_metadata.csv").rename(vpt / metadata)
    (region / "cell_boundaries.parquet").rename(vpt / "cellpose_micron_space.parquet")
    if transcripts:
        (region / "detected_transcripts.csv").rename(vpt / transcripts)
    sdata = merscope(region, vpt_outputs=vpt, mosaic_images=False)
    assert sdata["table"].n_obs == len(CELL_IDS)
    assert len(next(iter(sdata.shapes.values()))) == len(CELL_IDS)
    assert len(next(iter(sdata.points.values()))) == len(GENES) * 2


def test_counts_built_from_transcripts_without_cell_by_gene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # GSE327192: cell_metadata + detected_transcripts (with cell_id) but no cell_by_gene. Unassigned (-1) transcripts
    # are dropped, and a cell without transcripts keeps an all-zero row.
    from spatialdata_io.readers import merscope as mod

    region = _write_dataset(tmp_path, with_images_transform=False)
    (region / "cell_by_gene.csv").unlink()
    tx = pd.read_csv(region / "detected_transcripts.csv", index_col=0)
    tx["cell_id"] = [CELL_IDS[i % 2] for i in range(len(tx) - 1)] + [-1]
    tx.to_csv(region / "detected_transcripts.csv")
    monkeypatch.setattr(mod, "_TX_CHUNK_ROWS", 3)  # several chunks
    table = merscope(region, mosaic_images=False, cells_boundaries=False, transcripts=False)["table"]
    assigned = tx[tx["cell_id"] != -1]
    expected = pd.crosstab(assigned["cell_id"].astype(str), assigned["gene"]).reindex(
        index=[str(c) for c in CELL_IDS], columns=table.var_names, fill_value=0
    )
    assert table.obs_names.tolist() == [str(c) for c in CELL_IDS]
    assert table.X.toarray().tolist() == expected.to_numpy().tolist()
    assert table.X.sum() == len(tx) - 1


def test_polygon_boundaries_supported(tmp_path: Path) -> None:
    # plain Polygon geometries must not crash the MultiPolygon normalisation
    region = _write_dataset(tmp_path, polygon_geometry=True)
    sdata = merscope(region, mosaic_images=False, transcripts=False, cells_table=False)
    gdf = next(iter(sdata.shapes.values()))
    assert (gdf.geom_type == "MultiPolygon").all()
    assert len(gdf) == len(CELL_IDS)


def test_invalid_boundaries_are_repaired_not_dropped(tmp_path: Path) -> None:
    # a self-intersecting (invalid) boundary must be repaired: dropping it leaves its table row
    # annotating a shape that does not exist
    import geopandas as gpd
    from shapely.geometry import Polygon

    region = _write_dataset(tmp_path)
    gdf = gpd.read_parquet(region / "cell_boundaries.parquet")
    bowtie = Polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
    assert not bowtie.is_valid
    gdf.loc[[0], "Geometry"] = gpd.GeoSeries([MultiPolygon([bowtie])], index=[0])
    gdf.to_parquet(region / "cell_boundaries.parquet")

    sdata = merscope(region, mosaic_images=False, transcripts=False)
    shapes = next(iter(sdata.shapes.values()))
    assert len(shapes) == len(CELL_IDS)
    assert shapes.geometry.is_valid.all()
    assert (shapes.geom_type == "MultiPolygon").all()
    assert set(sdata["table"].obs["EntityID"].astype(str)) <= set(shapes.index)


def test_channel_names_sorted_deterministic(tmp_path: Path) -> None:
    # channel order must be deterministic (sorted), independent of set iteration order
    images = tmp_path / "images"
    images.mkdir()
    stains = ["PolyT", "DAPI", "Cellbound1", "Cellbound2"]
    for stain in stains:
        for z in range(3):
            (images / f"mosaic_{stain}_z{z}.tif").touch()
    result = _get_channel_names(images)
    assert result == sorted(stains)


def test_channel_names_per_z_layer(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("mosaic_PolyT_z0.tif", "mosaic_DAPI_z0.tif", "mosaic_DAPI_z1.tif", "mosaic_Cellbound1_z1.tif"):
        (images / name).touch()
    assert _get_channel_names(images, 0) == ["DAPI", "PolyT"]
    assert _get_channel_names(images, 1) == ["Cellbound1", "DAPI"]
    assert _get_channel_names(images, 2) == []
    assert _get_channel_names(images) == ["Cellbound1", "DAPI", "PolyT"]


@pytest.mark.parametrize("backend", ["dask_image", "rioxarray"])
def test_planes_with_different_stains_each_keep_their_own(tmp_path: Path, backend: str) -> None:
    # a stain imaged on some planes only: each plane is read with the stains it has, none is dropped or raises
    import tifffile
    from spatialdata.models import get_channel_names

    if backend == "rioxarray":
        pytest.importorskip("rioxarray")
    region = _write_dataset(tmp_path)
    rng = np.random.default_rng(0)
    planes = {0: ["PolyT", "DAPI"], 1: ["DAPI", "Cellbound1"]}
    for z, stains in planes.items():
        for stain in stains:
            tile = rng.integers(0, 9, (32, 40), dtype=np.uint16)
            tifffile.imwrite(region / "images" / f"mosaic_{stain}_z{z}.tif", tile)
    sdata = merscope(region, z_layers=[0, 1, 2], backend=backend, slide_name="s", region_name="r")
    assert set(sdata.images) == {"s_r_z0", "s_r_z1"}  # z2 has no mosaic: skipped, not a crash
    assert [str(c) for c in get_channel_names(sdata.images["s_r_z0"])] == ["DAPI", "PolyT"]
    assert [str(c) for c in get_channel_names(sdata.images["s_r_z1"])] == ["Cellbound1", "DAPI"]


def test_geo_export_unnamed_id_column_and_shuffled_metadata(tmp_path: Path) -> None:
    # GEO re-exports (GSE329718, GSE202623): the id column has an empty header, ids are 39-digit
    # EntityIDs (beyond int64), and cell_metadata lists the cells in another order than cell_by_gene.
    region = _write_dataset(tmp_path, with_images_transform=False)
    ids = ["102900918346939267033741478067796675139", "103451196512055018926220489218674221826"]
    ids += [str(10**38 + i) for i in range(len(CELL_IDS) - 2)]
    counts = pd.read_csv(region / "cell_by_gene.csv", index_col=0)
    counts.index = pd.Index(ids, name=None)
    counts.to_csv(region / "cell_by_gene.csv")
    meta = pd.read_csv(region / "cell_metadata.csv", index_col=0)
    meta.index = pd.Index(ids, name=None)
    meta.iloc[::-1].to_csv(region / "cell_metadata.csv")
    (region / "cell_boundaries.parquet").unlink()

    sdata = merscope(region, mosaic_images=False, cells_boundaries=False)
    table = sdata["table"]
    assert list(table.obs_names) == ids
    np.testing.assert_array_equal(table.obs["center_x"].to_numpy(), meta["center_x"].to_numpy())
    np.testing.assert_array_equal(table.to_df()[GENES].to_numpy(), counts[GENES].to_numpy())
    np.testing.assert_array_equal(table.to_df()[BLANKS].to_numpy(), counts[BLANKS].to_numpy())


def test_counts_cells_missing_from_metadata_raise(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path, with_images_transform=False)
    meta = pd.read_csv(region / "cell_metadata.csv", index_col=0)
    meta.iloc[1:].to_csv(region / "cell_metadata.csv")
    with pytest.raises(ValueError, match="cell_metadata"):
        merscope(region, mosaic_images=False, cells_boundaries=False)


def test_boundaries_on_other_z_planes_are_kept(tmp_path: Path) -> None:
    # GSE307719: 3D segmentation, so each z-plane has its own polygon set and many cells have no
    # z=0 polygon. Cells keep z=0 when it exists, else their largest polygon from another plane.
    import geopandas as gpd

    region = _write_dataset(tmp_path, with_images_transform=False)
    a, b, c = CELL_IDS[0], CELL_IDS[1], CELL_IDS[2]
    rows = [
        (a, 0, _square(0, 0, 1.0)),
        (a, 1, _square(0, 0, 3.0)),  # bigger, but a has z=0: keep z=0
        (b, 1, _square(5, 5, 1.0)),
        (b, 2, _square(5, 5, 2.0)),  # b has no z=0: take the largest (z=2)
        (c, 0, Polygon()),  # empty at z=0
        (c, 3, _square(9, 9, 1.0)),
    ]
    rows += [(i, 0, _square(20, 20)) for i in CELL_IDS[3:]]
    gdf = gpd.GeoDataFrame(
        {"EntityID": [r[0] for r in rows], "ZIndex": [r[1] for r in rows]}, geometry=[r[2] for r in rows]
    ).rename_geometry("Geometry")
    gdf.to_parquet(region / "cell_boundaries.parquet")

    shapes = next(iter(merscope(region, mosaic_images=False).shapes.values()))
    assert set(shapes.index) == {str(i) for i in CELL_IDS}
    z = shapes["ZIndex"]
    assert (z[str(a)], z[str(b)], z[str(c)]) == (0, 2, 3)
    assert shapes.geometry[str(a)].area == pytest.approx(4.0)
    assert shapes.geometry[str(b)].area == pytest.approx(16.0)


def test_metadata_column_names_are_sanitized(tmp_path: Path) -> None:
    # GSE269617: lab-added cell_metadata columns with spaces ("Custom cell groups") made TableModel.parse raise.
    region = _write_dataset(tmp_path, with_images_transform=False)
    meta = pd.read_csv(region / "cell_metadata.csv", index_col=0)
    meta["Custom cell groups"] = "R_CP"
    meta.to_csv(region / "cell_metadata.csv")
    table = merscope(region, mosaic_images=False, cells_boundaries=False)["table"]
    assert "Custom_cell_groups" in table.obs.columns


def test_counts_ids_with_a_uniform_prefix_match_metadata(tmp_path: Path) -> None:
    # GSE269617: cell_by_gene ids carry a sample prefix ("AbxF_<EntityID>") that cell_metadata (unfiltered,
    # more cells) does not. The table keeps the counted cells under their bare EntityID.
    region = _write_dataset(tmp_path, with_images_transform=False)
    counts = pd.read_csv(region / "cell_by_gene.csv", index_col=0)
    counts.iloc[:3].rename(index=lambda i: f"AbxF_{i}").to_csv(
        region / "cell_by_gene.csv", index_label=""
    )  # GEO: no id header
    table = merscope(region, mosaic_images=False, cells_boundaries=False)["table"]
    assert list(table.obs_names) == [str(i) for i in CELL_IDS[:3]]
    assert table.obs.index.name is None or isinstance(table.obs.index.name, str)  # anndata writes only str keys
    table.write_zarr(tmp_path / "table.zarr")


def test_strip_uniform_prefix_keeps_the_index_name() -> None:
    # pandas 3.0 names `obs.loc[ids]` after `ids`; the rpartition column name (2) broke the zarr write.
    from spatialdata_io.readers.merscope import _strip_uniform_prefix

    assert _strip_uniform_prefix(pd.Index(["AbxF_1", "AbxF_2"], name="cell")).tolist() == ["1", "2"]
    assert _strip_uniform_prefix(pd.Index(["AbxF_1", "AbxF_2"], name="cell")).name == "cell"
    assert _strip_uniform_prefix(pd.Index(["AbxF_1", "AbxF_2"])).name is None


def test_transcripts_fov_with_missing_values(tmp_path: Path) -> None:
    # GSE255892: `fov` is int in the first rows and empty later, so dask's dtype inference failed.
    region = _write_dataset(tmp_path, with_images_transform=False)
    tx = pd.read_csv(region / "detected_transcripts.csv", index_col=0)
    tx["fov"] = tx["fov"].astype(object)
    tx.loc[tx.index[-1], "fov"] = None
    tx.to_csv(region / "detected_transcripts.csv")
    sdata = merscope(region, mosaic_images=False, cells_boundaries=False, transcripts=True)
    points = next(iter(sdata.points.values()))
    assert str(points["fov"].dtype) == "Int64"  # read nullable up front, so later partitions can't disagree
    assert points["fov"].compute().isna().sum() == 1


LEGACY_FIXTURE = Path(__file__).parent / "fixtures" / "merscope-legacy-hdf5-tiny"


def test_legacy_hdf5_boundaries_are_read_without_parquet(tmp_path: Path) -> None:
    """GEO GSE329718 (GSM9709838) ships cell_boundaries/feature_data_<fov>.hdf5 instead of the parquet."""
    region = tmp_path / "region_0"
    shutil.copytree(LEGACY_FIXTURE, region)
    meta = pd.read_csv(region / "cell_metadata.csv", index_col=0)
    meta.index = meta.index.astype(str)

    sdata = merscope(region, transcripts=False, mosaic_images=False)

    (key,) = sdata.shapes
    polygons = sdata.shapes[key]
    assert sorted(polygons.index) == sorted(meta.index)  # 5 cells over 2 FOV files, one polygon each
    # z=0 when the cell has a polygon there; 1031974... has none on planes 0-2, so its largest (z=6) is kept
    z = polygons[MerscopeKeys.Z_INDEX].to_dict()
    assert z.pop("103197424733985720356507711758054607796") == 6 and set(z.values()) == {0}
    for cell, geom in polygons.geometry.items():  # micron space: each polygon sits on its cell's metadata box
        row = meta.loc[cell]
        assert geom.is_valid and geom.area > 0
        assert geom.bounds[0] >= row["min_x"] - 1 and geom.bounds[2] <= row["max_x"] + 1
        assert geom.bounds[1] >= row["min_y"] - 1 and geom.bounds[3] <= row["max_y"] + 1
        assert geom.distance(shapely.Point(row["center_x"], row["center_y"])) < 5  # the centre is the 3D centroid
    table = sdata.tables["table"]
    assert table.uns["spatialdata_attrs"]["region"] == key
    assert sorted(table.obs[MerscopeKeys.METADATA_CELL_KEY].astype(str)) == sorted(meta.index)


def test_parquet_wins_over_legacy_hdf5(tmp_path: Path) -> None:
    region = _write_dataset(tmp_path)
    (region / "cell_boundaries").mkdir()
    shutil.copy(LEGACY_FIXTURE / "cell_boundaries" / "feature_data_0.hdf5", region / "cell_boundaries")
    polygons = next(iter(merscope(region, transcripts=False, mosaic_images=False).shapes.values()))
    assert sorted(polygons.index) == sorted(CELL_IDS)


@pytest.mark.parametrize("name", ["cell_by_gene.csv", "detected_transcripts.csv"])
def test_file_cut_mid_row_is_refused(tmp_path: Path, name: str) -> None:
    # GSM8082299: cell_by_gene stops at 419,119 of 1,603,401 cells, its last row at 121 of 551 fields
    region = _write_dataset(tmp_path)
    f = region / name
    lines = f.read_text().splitlines()
    f.write_text("\n".join([*lines[:-2], ",".join(lines[-2].split(",")[:3])]))
    match = r"truncated: .*last row has 3 of \d+ fields"
    if name == "cell_by_gene.csv":
        match = rf"truncated: {len(CELL_IDS) - 1} rows vs {len(CELL_IDS)} cells in cell_metadata.csv, last row has 3"
    with pytest.raises(ValueError, match=match):
        merscope(region, mosaic_images=False)


def test_gzipped_table_cut_mid_row_is_refused(tmp_path: Path) -> None:
    import gzip

    from spatialdata_io.readers.merscope import _check_not_truncated

    f = tmp_path / "t.csv"
    f.write_bytes(gzip.compress(b"a,b,c\n1,2,3\n4,5"))
    with pytest.raises(ValueError, match="last row has 2 of 3 fields"):
        _check_not_truncated(f)
    f.write_bytes(gzip.compress(b"a,b,c\n1,2,3\n"))
    _check_not_truncated(f)


@pytest.mark.parametrize("extra", [{}, {"z": [5.0, 6.0, 7.0]}])
def test_the_files_own_x_and_y_are_kept(tmp_path: Path, extra: dict[str, list[float]]) -> None:
    # a Vizgen export holds global_x / global_y in um and x / y in pixels of the FOV; only the first pair was stored
    from spatialdata.transformations import Identity

    from spatialdata_io.readers.merscope import _get_points

    df = pd.DataFrame(
        {
            "barcode_id": [1, 2, 3],
            "global_x": [10.0, 20.0, 30.0],
            "global_y": [1.0, 2.0, 3.0],
            "global_z": [0.0, 1.0, 2.0],
            "x": [314.5, 176.0, 99.0],
            "y": [477.5, 656.0, 12.0],
            "fov": [0, 0, 1],
            "gene": ["A", "B", "A"],
            **extra,
        }
    )
    path = tmp_path / "detected_transcripts.csv"
    df.to_csv(path)
    points = _get_points(path, {"global": Identity()}).compute()
    for c in ("x", "y", "z"):
        assert points[c].tolist() == df[f"global_{c}"].tolist()
        if c in df:
            assert points[f"{c}_deposited"].tolist() == df[c].tolist()
    assert "Unnamed: 0" in points and {"barcode_id", "fov", "gene"} <= set(points)


def test_a_second_column_under_a_taken_name_is_lost(tmp_path: Path) -> None:
    from spatialdata_io.readers._utils._utils import _check_columns_kept

    points = pd.DataFrame(columns=["x", "y", "gene"])
    with pytest.raises(ValueError, match=r"\['x'\] are not in the stored points"):
        _check_columns_kept(["global_x", "x", "gene"], points, renamed={"global_x": "x"})
    _check_columns_kept(["global_x", "gene"], points, renamed={"global_x": "x"})


@pytest.mark.parametrize("code", [0, -1])
def test_cell_id_0_or_minus_1_is_unassigned_and_recorded(tmp_path: Path, code: int) -> None:
    """GSE325861 (MERSCOPE software 234b) writes cell_id 0 for transcripts outside every cell; newer VPT writes -1."""
    region = _write_dataset(tmp_path, with_images_transform=False)
    (region / "cell_by_gene.csv").unlink()
    tx = pd.read_csv(region / "detected_transcripts.csv", index_col=0)
    tx["cell_id"] = [CELL_IDS[i % 2] for i in range(len(tx) - 2)] + [code, code]
    tx.to_csv(region / "detected_transcripts.csv")
    table = merscope(region, mosaic_images=False, cells_boundaries=False, transcripts=False)["table"]
    assert table.X.sum() == len(tx) - 2
    u = table.uns["spatialdata_io"]["unassigned_transcripts"]
    assert u == {"cell_id": str(code), "n_unassigned": 2, "n_assigned": len(tx) - 2, "n_total": len(tx)}
