import math
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from click.testing import CliRunner
from pytest_mock import MockerFixture
from spatialdata import SpatialData, match_table_to_element, read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io.__main__ import xenium_wrapper
from spatialdata_io.readers.xenium import (
    _cell_id_str_from_prefix_suffix_uint32_reference,
    _warn_if_scaled_protein,
    cell_id_str_from_prefix_suffix_uint32,
    prefix_suffix_uint32_from_cell_id_str,
    xenium,
)
from tests._utils import skip_if_below_python_version


def test_cell_id_str_from_prefix_suffix_uint32() -> None:
    cell_id_prefix = np.array([1, 1437536272, 1437536273], dtype=np.uint32)
    dataset_suffix = np.array([1, 1, 2])
    expected = np.array(["aaaaaaab-1", "ffkpbaba-1", "ffkpbabb-2"])

    result = cell_id_str_from_prefix_suffix_uint32(cell_id_prefix, dataset_suffix)
    reference = _cell_id_str_from_prefix_suffix_uint32_reference(cell_id_prefix, dataset_suffix)
    assert np.array_equal(result, expected)
    assert np.array_equal(reference, expected)


def test_cell_id_str_optimized_matches_reference() -> None:
    rng = np.random.default_rng(42)
    cell_id_prefix = rng.integers(0, 2**32, size=10_000, dtype=np.uint32)
    dataset_suffix = rng.integers(0, 10, size=10_000)

    result = cell_id_str_from_prefix_suffix_uint32(cell_id_prefix, dataset_suffix)
    reference = _cell_id_str_from_prefix_suffix_uint32_reference(cell_id_prefix, dataset_suffix)
    assert np.array_equal(result, reference)


def test_prefix_suffix_uint32_from_cell_id_str() -> None:
    cell_id_str = np.array(["aaaaaaab-1", "ffkpbaba-1", "ffkpbabb-2"])

    cell_id_prefix, dataset_suffix = prefix_suffix_uint32_from_cell_id_str(cell_id_str)
    assert np.array_equal(cell_id_prefix, np.array([1, 1437536272, 1437536273], dtype=np.uint32))
    assert np.array_equal(dataset_suffix, np.array([1, 1, 2]))


def test_roundtrip_with_data_limits() -> None:
    # min and max values for uint32
    cell_id_prefix = np.array([0, 4294967295], dtype=np.uint32)
    dataset_suffix = np.array([1, 1])
    cell_id_str = np.array(["aaaaaaaa-1", "pppppppp-1"])
    f0 = cell_id_str_from_prefix_suffix_uint32
    f1 = prefix_suffix_uint32_from_cell_id_str
    assert np.array_equal(cell_id_prefix, f1(f0(cell_id_prefix, dataset_suffix))[0])
    assert np.array_equal(dataset_suffix, f1(f0(cell_id_prefix, dataset_suffix))[1])
    assert np.array_equal(cell_id_str, f0(*f1(cell_id_str)))


# See https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/prepare_test_data.yaml for instructions on
# how to download and place the data on disk
# TODO: add tests for Xenium 3.0.0
@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset,expected",
    [
        (
            "Xenium_V1_human_Breast_2fov_outs",
            "{'y': (0, 3529), 'x': (0, 5792), 'z': (10, 25)}",
        ),
        (
            "Xenium_V1_human_Lung_2fov_outs",
            "{'y': (0, 3553), 'x': (0, 5793), 'z': (7, 32)}",
        ),
        (
            "Xenium_V1_Protein_Human_Kidney_tiny_outs",
            "{'y': (0, 6915), 'x': (0, 2963), 'z': (6, 22)}",
        ),
    ],
)
def test_example_data_data_extent(dataset: str, expected: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False)
    from spatialdata import get_extent

    extent = get_extent(sdata, exact=False)
    extent = {ax: (math.floor(extent[ax][0]), math.ceil(extent[ax][1])) for ax in extent}
    assert str(extent) == expected


# TODO: add tests for Xenium 3.0.0
@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset",
    ["Xenium_V1_human_Breast_2fov_outs", "Xenium_V1_human_Lung_2fov_outs", "Xenium_V1_Protein_Human_Kidney_tiny_outs"],
)
def test_example_data_index_integrity(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False)

    if dataset == "Xenium_V1_human_Breast_2fov_outs":
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=20.5, x=20.5).data.compute() == 94
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="AlphaSMA/Vimentin", y=3528.5, x=5775.5).data.compute() == 1
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=73.5, x=33.5).data.compute() == 4088
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=76.5, x=33.5).data.compute() == 4081
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=11.5, x=1687.5).data.compute() == 5030
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=3515.5, x=4618.5).data.compute() == 6392
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 1113949]]['x'], [2.608911, 194.917831, 1227.499268])
        assert np.isclose(sdata['cell_boundaries'].loc['oipggjko-1'].geometry.centroid.x,736.4864931162789)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('oipggjko-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x,736.4931256878282)
        assert np.array_equal(sdata['table'].X.indices[:3], [1, 3, 34])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 7275
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aaaiikim-1",
            "aaaljapa-1",
            "aabhbgmg-1",
        ]
    elif dataset == "Xenium_V1_human_Lung_2fov_outs":
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=0.5, x=2215.5).data.compute() == 1
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=11.5, x=4437.5).data.compute() == 2007
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=0.5, x=2940.5).data.compute() == 2605
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=3.5, x=4801.5).data.compute() == 7618
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=8.5, x=4359.5).data.compute() == 7000
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=18.5, x=3015.5).data.compute() == 2764
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 20000]]['x'], [174.258392, 12.210024, 214.759186])
        assert np.isclose(sdata['cell_boundaries'].loc['aaanbaof-1'].geometry.centroid.x, 43.96894317275074)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('aaanbaof-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x,43.31874577809517)
        assert np.array_equal(sdata['table'].X.indices[:3], [1, 8, 19])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 11898
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aaafiiei-1",
            "aaanbaof-1",
            "aabdiein-1",
        ]
    else:
        assert dataset == "Xenium_V1_Protein_Human_Kidney_tiny_outs"
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="VISTA", y=2876.5, x=32.5).data.compute() == 99
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="VISTA", y=4040.5, x=28.5).data.compute() == 103
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=128.5, x=297.5).data.compute() == 358
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=4059.5, x=637.5).data.compute() == 340
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=151.5, x=297.5).data.compute() == 368
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=4039.5, x=93.5).data.compute() == 274
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 20000]]['x'], [43.296875, 62.484375, 93.125])
        assert np.isclose(sdata['cell_boundaries'].loc['aadmbfof-1'].geometry.centroid.x, 64.54541104696033)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('aadmbfof-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x, 65.43305896114295)
        assert np.array_equal(sdata['table'].X.indices[:3], [3, 49, 53])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 358
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aadmbfof-1",
            "aageapbo-1",
            "aakefffb-1",
        ]


# TODO: add tests for Xenium 3.0.0
@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset",
    ["Xenium_V1_human_Breast_2fov_outs", "Xenium_V1_human_Lung_2fov_outs", "Xenium_V1_Protein_Human_Kidney_tiny_outs"],
)
def test_cli_xenium(runner: CliRunner, dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    with TemporaryDirectory() as tmpdir:
        output_zarr = Path(tmpdir) / "data.zarr"
        result = runner.invoke(
            xenium_wrapper,
            [
                "--input",
                str(f),
                "--output",
                str(output_zarr),
            ],
        )
        assert result.exit_code == 0, result.output
        _ = read_zarr(output_zarr)


# A real pre-1.3.0 (XOA 1.0.2) bundle reduced to the CSV outputs a GEO deposit typically keeps:
# cells.csv.gz, cell/nucleus_boundaries.csv.gz, transcripts.csv.gz, cell_feature_matrix.h5,
# experiment.xenium -- no parquet and no cells.zarr.zip. Subset to 30 cells of the 10x Mouse Brain
# dataset (sddb 104cz).
XENIUM_CSV_ONLY = Path(__file__).parent / "fixtures" / "xenium-1.0.2-csv-tiny"


def test_xenium_csv_only_bundle() -> None:
    # defaults: cells_as_circles=False, cells_labels/nucleus_labels=True. The labels, which live only
    # in cells.zarr.zip, are reconstructed by rasterizing the boundary polygons read from the CSVs.
    sdata = xenium(
        XENIUM_CSV_ONLY,
        morphology_mip=False,
        morphology_focus=False,
        aligned_images=False,
    )
    assert sdata["table"].n_obs == 30
    uns = sdata["table"].uns["spatialdata_io"]
    assert (uns["observation_unit"], uns["unit_size_um"]) == ("cell", None)
    assert len(sdata["cell_boundaries"]) == 30
    assert len(sdata["nucleus_boundaries"]) == 30
    assert len(sdata["transcripts"]) > 0
    # labels reconstructed from the boundaries, keyed by the 30 integer cell_ids
    for name in ("cell_labels", "nucleus_labels"):
        assert _label_ids(sdata[name]) == set(range(1, 31))


def test_xenium_csv_only_circles() -> None:
    sdata = xenium(
        XENIUM_CSV_ONLY,
        cells_as_circles=True,
        morphology_mip=False,
        morphology_focus=False,
        aligned_images=False,
    )
    assert len(sdata["cell_circles"]) == 30


def test_xenium_csv_only_uncompressed(tmp_path: Path) -> None:
    # some GEO deposits ship uncompressed .csv rather than .csv.gz
    import gzip
    import shutil

    for f in XENIUM_CSV_ONLY.iterdir():
        if f.suffixes[-2:] == [".csv", ".gz"]:
            with gzip.open(f, "rb") as src, open(tmp_path / f.stem, "wb") as dst:  # f.stem drops .gz
                shutil.copyfileobj(src, dst)
        else:
            shutil.copy(f, tmp_path / f.name)

    sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert sdata["table"].n_obs == 30
    assert len(sdata["cell_boundaries"]) == 30


def test_xenium_csv_only_mtx_matrix(tmp_path: Path) -> None:
    # some GEO deposits ship the MatrixMarket cell_feature_matrix/ dir instead of the .h5
    import gzip
    import shutil

    import scanpy as sc
    from scipy.io import mmwrite

    for f in XENIUM_CSV_ONLY.iterdir():
        if f.name != "cell_feature_matrix.h5":
            shutil.copy(f, tmp_path / f.name)
    adata = sc.read_10x_h5(XENIUM_CSV_ONLY / "cell_feature_matrix.h5", gex_only=False)
    mdir = tmp_path / "cell_feature_matrix"
    mdir.mkdir()
    with gzip.open(mdir / "matrix.mtx.gz", "wb") as fh:
        mmwrite(fh, adata.X.T)  # type: ignore[arg-type]  # MatrixMarket is features x barcodes
    with gzip.open(mdir / "features.tsv.gz", "wt") as fh:
        for gid, name, ft in zip(adata.var["gene_ids"], adata.var_names, adata.var["feature_types"], strict=True):
            fh.write(f"{gid}\t{name}\t{ft}\n")
    with gzip.open(mdir / "barcodes.tsv.gz", "wt") as fh:
        fh.writelines(f"{b}\n" for b in adata.obs_names)

    sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert sdata["table"].n_obs == 30
    assert "cell_labels" in sdata.labels


def test_warn_if_scaled_protein() -> None:
    # protein counts read outside HDF5 cannot be descaled (the factor lives only in the .h5), so warn
    from anndata import AnnData

    gex = AnnData(np.zeros((2, 1)), var=pd.DataFrame({"feature_types": ["Gene Expression"]}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_scaled_protein(gex)  # no protein -> no warning

    prot = AnnData(np.zeros((2, 1)), var=pd.DataFrame({"feature_types": ["Protein Expression"]}))
    with pytest.warns(UserWarning, match="scaled units"):
        _warn_if_scaled_protein(prot)


_XENIUM_TABLE_ONLY = {
    "morphology_mip": False,
    "morphology_focus": False,
    "aligned_images": False,
    "transcripts": False,
    "cells_labels": False,
    "nucleus_labels": False,
}


def _xenium_with_feature_types(path: Path, retype: dict[int, str], scaling: float | None = None) -> Path:
    """The 30-cell CSV-only bundle in ``path``, with the feature types at the given positions replaced."""
    import shutil

    import h5py

    path.mkdir(exist_ok=True)
    for f in XENIUM_CSV_ONLY.iterdir():
        shutil.copy(f, path / f.name)
    with h5py.File(path / "cell_feature_matrix.h5", "r+") as f:
        types = f["matrix/features/feature_type"][:].astype(str)
        for i, t in retype.items():
            types[i] = t
        del f["matrix/features/feature_type"]
        f["matrix/features/feature_type"] = types.astype("S")
        if scaling is not None:
            f.attrs["protein_scaling_factor"] = scaling
    return path


def _source_matrix(path: Path) -> AnnData:
    import scanpy as sc

    return sc.read_10x_h5(path / "cell_feature_matrix.h5", gex_only=False)


def _assert_every_feature_kept(sdata: SpatialData, source: AnnData) -> None:
    names = [n for t in sdata.tables.values() for n in t.var_names]
    assert len(names) == len(set(names)) == source.n_vars


def test_xenium_keeps_controls() -> None:
    sdata = xenium(XENIUM_CSV_ONLY, **_XENIUM_TABLE_ONLY)
    source = _source_matrix(XENIUM_CSV_ONLY)
    table = sdata["table"]
    _assert_every_feature_kept(sdata, source)
    assert set(sdata.tables) == {"table"}
    # the fixture's 10x feature_type strings
    assert table.var["feature_types"].value_counts().to_dict() == {
        "Gene Expression": 248,
        "Blank Codeword": 225,
        "Negative Control Codeword": 41,
        "Negative Control Probe": 27,
    }
    assert table.var_names.tolist() == source.var_names.tolist()
    np.testing.assert_array_equal(table.X.toarray(), source[table.obs_names].X.toarray())


def test_xenium_drop_controls() -> None:
    keep = xenium(XENIUM_CSV_ONLY, **_XENIUM_TABLE_ONLY)["table"]
    drop = xenium(XENIUM_CSV_ONLY, controls="drop", **_XENIUM_TABLE_ONLY)["table"]
    genes = keep.var["feature_types"] == "Gene Expression"
    assert drop.var_names.tolist() == keep.var_names[genes].tolist()
    np.testing.assert_array_equal(drop.X.toarray(), keep[:, genes.to_numpy()].X.toarray())
    pd.testing.assert_frame_equal(drop.obs, keep.obs)


def test_xenium_controls_round_trip(tmp_path: Path) -> None:
    sdata = xenium(XENIUM_CSV_ONLY, **_XENIUM_TABLE_ONLY)
    sdata.write(tmp_path / "x.zarr")
    back = read_zarr(tmp_path / "x.zarr")["table"]
    pd.testing.assert_frame_equal(back.var, sdata["table"].var)
    assert (back.X != sdata["table"].X).nnz == 0


@pytest.mark.parametrize("controls", ["keep", "drop"])
def test_xenium_protein_and_other_tables(tmp_path: Path, controls: str) -> None:
    # positions 0-2 are genes in the fixture; make two of them protein and one a CRISPR guide
    retype = {0: "Protein Expression", 1: "Protein Expression", 2: "CRISPR Guide Capture"}
    path = _xenium_with_feature_types(tmp_path / "in", retype, scaling=2.0)
    sdata = xenium(path, cells_as_circles=True, controls=controls, **_XENIUM_TABLE_ONLY)
    source = _source_matrix(path)
    if controls == "keep":
        _assert_every_feature_kept(sdata, source)
    assert set(sdata.tables) == {"table", "table_protein", "table_crispr_guide_capture"}

    keys = get_table_keys(sdata["table"])
    for name in ("table_protein", "table_crispr_guide_capture"):
        t = sdata[name]
        assert get_table_keys(t) == keys
        pd.testing.assert_frame_equal(t.obs, sdata["table"].obs)
        assert t.uns["spatialdata_io"]["observation_unit"] == "cell"
    protein = sdata["table_protein"]
    assert protein.var_names.tolist() == source.var_names[:2].tolist()
    # protein counts are descaled by protein_scaling_factor, the other types are as stored
    source = source[protein.obs_names]
    np.testing.assert_allclose(protein.X.toarray(), source[:, :2].X.toarray() / 2.0)
    np.testing.assert_array_equal(sdata["table_crispr_guide_capture"].X.toarray(), source[:, [2]].X.toarray())
    sdata.write(tmp_path / "x.zarr")
    assert set(read_zarr(tmp_path / "x.zarr").tables) == set(sdata.tables)


@pytest.mark.parametrize(("gex_only", "n_vars"), [(True, 248), (False, 541)])
def test_xenium_gex_only_is_deprecated(gex_only: bool, n_vars: int) -> None:
    with pytest.warns(DeprecationWarning, match="gex_only"):
        sdata = xenium(XENIUM_CSV_ONLY, gex_only=gex_only, **_XENIUM_TABLE_ONLY)
    assert sdata["table"].n_vars == n_vars


def test_xenium_gex_only_keeps_protein(tmp_path: Path) -> None:
    path = _xenium_with_feature_types(tmp_path / "in", {0: "Protein Expression"})
    with pytest.warns(DeprecationWarning, match="gex_only"):
        sdata = xenium(path, gex_only=True, **_XENIUM_TABLE_ONLY)
    assert sdata["table_protein"].var_names.tolist() == [_source_matrix(path).var_names[0]]
    assert set(sdata["table"].var["feature_types"]) == {"Gene Expression"}


def test_xenium_default_does_not_warn_about_gex_only() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*gex_only.*")
        xenium(XENIUM_CSV_ONLY, **_XENIUM_TABLE_ONLY)


# A v2/v3 (XOA 3.0.0) CSV-only bundle: hex cell_ids, and a label_id column in the boundary CSVs.
# Subset to 12 cells of the 10x Xenium Prime Mouse Brain dataset (sddb efli2b4vhc).
XENIUM_CSV_HEX = Path(__file__).parent / "fixtures" / "xenium-3.0.0-csv-hex-tiny"


def _label_ids(element: object) -> set[int]:
    import xarray as xr
    from xarray import DataTree

    if isinstance(element, DataTree):  # multiscale: take full-res scale0
        node = element["scale0"]
        element = node[str(next(iter(node.data_vars)))]
    assert isinstance(element, xr.DataArray)
    return set(np.unique(np.asarray(element.data)).tolist()) - {0}


def test_xenium_csv_only_hex_labels() -> None:
    # for hex cell_ids the integer raster label comes from the boundary CSVs' label_id column, and
    # multinucleate cells yield more nucleus labels than cells
    sdata = xenium(
        XENIUM_CSV_HEX, morphology_mip=False, morphology_focus=False, aligned_images=False, transcripts=False
    )
    assert sdata["table"].n_obs == 12
    assert isinstance(sdata["table"].obs["cell_id"].iloc[0], str)  # hex ids
    # the raster labels must be the true (non-contiguous) label_id, and must match the table column
    # the instance key resolves against -- not a 1..N rank (which would silently mis-join)
    cell_label_ids = _label_ids(sdata["cell_labels"])
    assert cell_label_ids == set(sdata["table"].obs["cell_labels"])
    assert max(cell_label_ids) > 12  # genuine label_ids have gaps; a 1..12 rank would fail this
    assert len(_label_ids(sdata["nucleus_labels"])) >= 12  # >= cells (multinucleate)


def test_xenium_parquet_only_hex_labels(tmp_path: Path) -> None:
    # XOA 3.1 exports without cells.zarr.zip ship boundaries as parquet only (sddb_2dzyboj2vd); the
    # label_id mapping must come from the parquet and give the same labels as the CSV bundle
    import shutil

    for f in XENIUM_CSV_HEX.iterdir():
        if f.name.endswith(".csv.gz"):
            pd.read_csv(f).to_parquet(tmp_path / f.name.replace(".csv.gz", ".parquet"), index=False)
        else:
            shutil.copy(f, tmp_path / f.name)
    kwargs = {"morphology_mip": False, "morphology_focus": False, "aligned_images": False, "transcripts": False}
    sdata, ref = xenium(tmp_path, **kwargs), xenium(XENIUM_CSV_HEX, **kwargs)
    for name in ("cell_labels", "nucleus_labels"):
        assert _label_ids(sdata[name]) == _label_ids(ref[name])
    assert set(sdata["table"].obs["cell_labels"]) == set(ref["table"].obs["cell_labels"])


def test_xenium_degenerate_boundary_kept_in_uns(tmp_path: Path) -> None:
    # XOA occasionally emits boundaries with < 4 coordinates, which shapely cannot turn into a ring
    import shutil

    for f in XENIUM_CSV_ONLY.iterdir():
        shutil.copy(f, tmp_path / f.name)
    b = pd.read_csv(XENIUM_CSV_ONLY / "cell_boundaries.csv.gz")
    first = b["cell_id"].iloc[0]
    b = pd.concat([b[b["cell_id"] == first].head(3), b[b["cell_id"] != first]])
    b.to_csv(tmp_path / "cell_boundaries.csv.gz", index=False)
    with pytest.warns(UserWarning, match="1 boundaries with fewer than 4 vertices"):
        sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert len(sdata["cell_boundaries"]) == 29
    assert first not in sdata["cell_boundaries"].index
    assert sdata["table"].n_obs == 30
    # never dropped: the deposited vertices of the non-polygon stay in the table's uns (sddb p75xb535ug)
    sdata.write(tmp_path / "s.zarr")
    from spatialdata import read_zarr

    kept = read_zarr(tmp_path / "s.zarr")["table"].uns["spatialdata_io"]["degenerate_polygons"]["cell_boundaries"]
    assert kept["n"] == 1 and list(kept["n_vertices"]) == [3]
    want = b[b["cell_id"] == first][["vertex_x", "vertex_y"]].to_numpy()
    np.testing.assert_allclose(np.column_stack([kept["vertex_x"], kept["vertex_y"]]), want)


def test_xenium_csv_only_hex_without_label_id(tmp_path: Path) -> None:
    # XOA 1.3-1.x deposits stripped of cells.zarr.zip: hex cell_ids but no label_id column. The labels
    # fall back to the decoded hex prefix, consistently in the raster and in the table.
    import shutil

    for f in XENIUM_CSV_HEX.iterdir():
        if f.name.endswith("_boundaries.csv.gz"):
            pd.read_csv(f).drop(columns="label_id").to_csv(tmp_path / f.name, index=False)
        else:
            shutil.copy(f, tmp_path / f.name)
    sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False, transcripts=False)
    table = sdata["table"]
    prefix, _ = prefix_suffix_uint32_from_cell_id_str(table.obs["cell_id"].to_numpy())
    np.testing.assert_array_equal(table.obs["cell_labels"].to_numpy(), prefix)
    assert _label_ids(sdata["cell_labels"]) == set(prefix.tolist())
    assert table.uns["spatialdata_attrs"]["instance_key"] == "cell_labels"
    assert _label_ids(sdata["nucleus_labels"]) <= set(prefix.tolist())


@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset",
    [
        "Xenium_V1_human_Lung_2fov_outs",
        "Xenium_V1_Human_Ovary_tiny_outs",
        "Xenium_V1_MultiCellSeg_Human_Ovary_tiny_outs",
        "Xenium_V1_Protein_Human_Kidney_tiny_outs",
    ],
)
def test_xenium_other_feature_types(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False)
    table = sdata["table"]
    if dataset == "Xenium_V1_human_Lung_2fov_outs":
        assert set(table.var["feature_types"]) == {
            "Deprecated Codeword",
            "Gene Expression",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
    elif dataset in {"Xenium_V1_Human_Ovary_tiny_outs", "Xenium_V1_MultiCellSeg_Human_Ovary_tiny_outs"}:
        assert set(table.var["feature_types"]) == {
            "Gene Expression",
            "Genomic Control",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
    elif dataset == "Xenium_V1_Protein_Human_Kidney_tiny_outs":
        assert set(table.var["feature_types"]) == {
            "Gene Expression",
            "Genomic Control",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
        protein = sdata["table_protein"]
        assert set(protein.var["feature_types"]) == {"Protein Expression"}
        # Protein feature
        assert np.allclose(protein.X[0:3, protein.var_names.str.match("VISTA")].toarray().squeeze(), [0.7, 1.2, 0.0])
        # RNA feature
        assert np.allclose(table.X[[6, 7, 24], table.var_names.str.match("ACTG2")].toarray().squeeze(), [1, 0, 2])
    else:
        raise ValueError(f"Unexpected dataset {dataset}")


# ── CLI JSON kwargs tests (no real data needed) ───────────────────────────────


@pytest.mark.parametrize(
    "kwarg_name",
    ["--imread-kwargs", "--image-models-kwargs", "--labels-models-kwargs"],
)
def test_cli_xenium_invalid_json_rejected(runner: CliRunner, tmp_path: Path, kwarg_name: str) -> None:
    """Invalid JSON for any kwargs option must produce a non-zero exit and a clear error."""
    result = runner.invoke(
        xenium_wrapper,
        [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.zarr"),
            kwarg_name,
            "not-valid-json{",
        ],
    )
    assert result.exit_code != 0
    assert "Invalid JSON" in result.output


@pytest.mark.parametrize(
    ("kwarg_name", "kwarg_param"),
    [
        ("--imread-kwargs", "imread_kwargs"),
        ("--image-models-kwargs", "image_models_kwargs"),
        ("--labels-models-kwargs", "labels_models_kwargs"),
    ],
)
def test_cli_xenium_valid_json_forwarded(
    runner: CliRunner, tmp_path: Path, mocker: MockerFixture, kwarg_name: str, kwarg_param: str
) -> None:
    """Valid JSON kwargs must be parsed and forwarded to the xenium reader as a dict."""
    mock_xenium = mocker.patch("spatialdata_io.readers.xenium.xenium")
    mock_xenium.return_value = mocker.MagicMock()
    result = runner.invoke(
        xenium_wrapper,
        [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.zarr"),
            kwarg_name,
            '{"chunks": 512}',
        ],
    )
    assert result.exit_code == 0, result.output
    call_kwargs = mock_xenium.call_args.kwargs
    assert call_kwargs[kwarg_param] == {"chunks": 512}


def _write_transcripts_zarr(tx: pd.DataFrame, dest: Path, n_tiles: int = 3) -> None:
    """Write ``tx`` (parquet/csv columns) as an XOA ``transcripts.zarr.zip``: level-0 tiles plus gene_names."""
    import shutil

    genes = sorted(tx["feature_name"].unique())
    src = dest.with_suffix("")  # written as a directory store, then zipped (as XOA ships it)
    root = zarr.group(store=zarr.storage.LocalStore(src), zarr_format=2)
    root.attrs["gene_names"] = genes
    grid = root.create_group("grids/0")
    tid = tx["transcript_id"].to_numpy(np.uint64)
    for i, chunk in enumerate(np.array_split(np.arange(len(tx)), n_tiles)):
        t, tile = tx.iloc[chunk], grid.create_group(f"0,{i}")
        cols = {
            "location": t[["x_location", "y_location", "z_location"]].to_numpy(np.float32),
            "uuid": np.stack([tid[chunk] & 0xFFFFFFFF, tid[chunk] >> np.uint64(32)], axis=1).astype(np.uint32),
            "gene_identity": t["feature_name"].map({g: j for j, g in enumerate(genes)}).to_numpy(np.uint16)[:, None],
            "quality_score": t[["qv"]].to_numpy(np.float32),
        }
        for name, arr in cols.items():
            tile.create_array(name, data=arr)
    shutil.make_archive(str(src), "zip", src)
    shutil.rmtree(src)


def test_xenium_transcripts_zarr_only(tmp_path: Path) -> None:
    # GEO deposits that keep XOA's transcripts.zarr.zip but no transcripts.parquet/csv (GSE296053).
    import shutil

    for f in XENIUM_CSV_ONLY.iterdir():
        if f.name != "transcripts.csv.gz":
            shutil.copy(f, tmp_path / f.name)
    tx = pd.read_csv(XENIUM_CSV_ONLY / "transcripts.csv.gz")
    _write_transcripts_zarr(tx, tmp_path / "transcripts.zarr.zip")

    kw = {"morphology_mip": False, "morphology_focus": False, "aligned_images": False}
    pts = xenium(tmp_path, **kw)["transcripts"].compute()
    ref = xenium(XENIUM_CSV_ONLY, **kw)["transcripts"].compute()
    assert "cell_id" not in pts.columns  # the zarr has no per-transcript cell assignment
    cols = ["transcript_id", "x", "y", "z", "qv"]
    a = pts.sort_values("transcript_id").reset_index(drop=True)
    b = ref.sort_values("transcript_id").reset_index(drop=True)
    np.testing.assert_allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), rtol=1e-6)
    assert (a["feature_name"].astype(str) == b["feature_name"].astype(str)).all()


def test_read_transcripts_zarr_partitions(tmp_path: Path) -> None:
    from spatialdata_io.readers.xenium import _read_transcripts_zarr

    tx = pd.read_csv(XENIUM_CSV_ONLY / "transcripts.csv.gz")
    _write_transcripts_zarr(tx, tmp_path / "transcripts.zarr.zip", n_tiles=4)
    ddf = _read_transcripts_zarr(tmp_path / "transcripts.zarr.zip", rows_per_partition=len(tx) // 3)
    assert ddf.npartitions > 1
    assert len(ddf.compute()) == len(tx)


def test_xenium_csv_only_empty_nucleus_boundaries(tmp_path: Path) -> None:
    # zenodo:17729106: a run without nucleus segmentation ships an empty nucleus_boundaries.csv.gz
    import gzip
    import shutil

    for f in XENIUM_CSV_ONLY.iterdir():
        shutil.copy(f, tmp_path / f.name)
    with gzip.open(tmp_path / "nucleus_boundaries.csv.gz", "wb"):
        pass

    with pytest.warns(UserWarning, match="nucleus boundary file is empty"):
        sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert "nucleus_boundaries" not in sdata.shapes and "nucleus_labels" not in sdata.labels
    assert len(sdata["cell_boundaries"]) == 30


def test_xenium_images_are_read_by_their_tiles(tmp_path: Path) -> None:
    """A tiled OME-TIFF is chunked by its tiles, not one chunk per plane (whole-plane chunks OOM on large slides)."""
    import tifffile

    from spatialdata_io.readers.xenium import _get_images

    data = np.arange(2 * 64 * 48, dtype=np.uint16).reshape(2, 64, 48)
    tifffile.imwrite(tmp_path / "m.ome.tif", data, tile=(16, 16), metadata={"axes": "CYX"})
    image = _get_images(tmp_path, "m.ome.tif", image_models_kwargs={"c_coords": ["a", "b"]})
    assert image.data.chunksize == (1, 16, 16)
    np.testing.assert_array_equal(image.data.compute(), data)

    one = np.arange(64 * 48, dtype=np.uint16).reshape(1, 64, 48)  # a single-channel mip keeps its c axis
    tifffile.imwrite(tmp_path / "mip.ome.tif", one, tile=(16, 16), metadata={"axes": "CYX"})
    image = _get_images(tmp_path, "mip.ome.tif")
    assert image.dims == ("c", "y", "x") and image.shape == (1, 64, 48)
    np.testing.assert_array_equal(image.data.compute(), one)


def test_labels_from_boundaries_tiled_match_one_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Labels rebuilt from polygons tile by tile equal one fill of the whole raster (overlaps: later polygon wins)."""
    import geopandas as gpd
    from shapely import Polygon
    from skimage.draw import polygon

    from spatialdata_io.readers import xenium as xenium_mod

    polys = [
        Polygon([(0, 0), (9, 1), (8, 12), (1, 10)]),
        Polygon([(5, 4), (20, 3), (19, 17), (6, 16)]),  # overlaps the first and crosses tile edges
        Polygon([(15, 15), (30, 14), (28, 25), (16, 26)]),
    ]
    shapes = gpd.GeoDataFrame(geometry=polys, index=pd.Index([3, 7, 11]))
    monkeypatch.setattr(xenium_mod, "_LABELS_TILE", (7, 5))
    tiled = xenium_mod._get_labels_from_boundaries(shapes, {"pixel_size": 1.0})
    assert tiled.data.chunksize == (7, 5)

    expected = np.zeros(tiled.shape, dtype=np.uint32)
    for geom, value in zip(polys, (3, 7, 11), strict=True):
        xs, ys = geom.exterior.coords.xy
        rr, cc = polygon(np.asarray(ys), np.asarray(xs), shape=expected.shape)
        expected[rr, cc] = value
    np.testing.assert_array_equal(tiled.data.compute(), expected)


def test_zarr_polygons_from_cells_zarr_without_masks() -> None:
    """An ROI subset export ships polygons in cells.zarr but no masks: boundaries and labels come from the polygons."""
    import packaging.version
    import zarr

    from spatialdata_io.readers.xenium import (
        _get_labels_from_boundaries,
        _XeniumCells,
        _zarr_polygons,
        cell_id_str_from_prefix_suffix_uint32,
    )

    g = zarr.group()
    ids = np.array([[1, 1], [2, 1], [3, 1]], dtype=np.uint32)
    square = [0, 0, 4, 0, 4, 4, 0, 4, 0, 0]  # x, y interleaved, microns
    verts = np.zeros((2, 3, 10), dtype=np.float32)
    verts[:, 0] = square
    verts[:, 1] = [10 + v if i % 2 == 0 else v for i, v in enumerate(square)]
    verts[:, 2, :4] = [20, 0, 21, 0]
    g.create_array("polygon_vertices", data=verts)
    g.create_array("polygon_num_vertices", data=np.array([[5, 5, 2], [5, 5, 2]], dtype=np.int32))
    g.create_array("cell_id", data=ids)
    g.create_array("seg_mask_value", data=np.array([7, 8, 9], dtype=np.uint32))
    cells = _XeniumCells(
        group=g,
        cell_id_str=cell_id_str_from_prefix_suffix_uint32(ids[:, 0], ids[:, 1]),
        version=packaging.version.parse("1.3.0"),
        has_polygon_sets=False,
        has_seg_mask_value=True,
        has_masks=False,
    )
    with pytest.warns(UserWarning, match="Dropping 1 polygons"):
        polys = _zarr_polygons(cells, 1, {"pixel_size": 1.0})
    assert list(polys.index) == list(cells.cell_id_str[:2]) and polys.geometry.area.tolist() == [16.0, 16.0]
    labels = _get_labels_from_boundaries(polys, {"pixel_size": 1.0}, cells.cell_indices_mapping)
    assert set(np.unique(labels.data.compute())) == {0, 7, 8}  # the zarr's seg_mask_value labels
    mapping = cells.cell_indices_mapping.assign(label_index=[0, 8, 9])  # a deposit labelling a cell 0 (background)
    with pytest.warns(UserWarning, match="1 polygon"):
        labels = _get_labels_from_boundaries(polys, {"pixel_size": 1.0}, mapping)
    assert set(np.unique(labels.data.compute())) == {0, 8}


def _masks_group(transform: np.ndarray | None) -> "zarr.Group":
    import zarr

    g = zarr.group()
    masks = g.create_group("masks")
    masks.create_array("1", data=np.arange(12, dtype=np.uint32).reshape(3, 4))
    if transform is not None:
        masks.create_array("homogeneous_transform", data=transform.astype(np.float32))
    return g


@pytest.mark.parametrize(("pixel_size", "scale"), [(0.2125, 1.0), (1.0, 0.2125), (0.425, 0.5)])
def test_masks_are_scaled_from_their_own_pixels_to_global(pixel_size: float, scale: float) -> None:
    # zenodo:20388043 and zenodo:17818852: read with pixel_size 1.0 (no image), masks 4.7 times finer than `global`
    from spatialdata.transformations import Identity, get_transformation

    from spatialdata_io.readers.xenium import _get_labels

    labels = _get_labels(_masks_group(np.diag([4.705882, 4.705882, 1, 1])), 1, {"pixel_size": pixel_size})
    t = get_transformation(labels)
    matrix = t.to_affine_matrix(("x", "y"), ("x", "y"))
    np.testing.assert_allclose(np.diag(matrix), [scale, scale, 1], rtol=1e-5)
    assert isinstance(t, Identity) == (scale == 1.0)  # native bundles are stored as before
    assert np.array_equal(labels.data.compute(), np.arange(12).reshape(3, 4))


@pytest.mark.parametrize(
    ("transform", "match"),
    [
        (None, "no masks/homogeneous_transform"),
        (np.diag([4.705882, 4.0, 1, 1]), "not one xy scale"),
        (np.diag([0.0, 0.0, 1, 1]), "not one xy scale"),
        (np.array([[4.7, 0, 0, 5], [0, 4.7, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]), "not one xy scale"),
        (np.eye(3), "not one xy scale"),
    ],
)
def test_masks_without_a_usable_transform_are_refused(transform: np.ndarray | None, match: str) -> None:
    from spatialdata_io.readers.xenium import _get_labels

    with pytest.raises(ValueError, match=match):
        _get_labels(_masks_group(transform), 1, {"pixel_size": 1.0})
