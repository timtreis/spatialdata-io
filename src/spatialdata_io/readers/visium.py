from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData, read_h5ad
from dask_image.imread import imread
from imageio import imread as imread2
from spatialdata import SpatialData
from spatialdata._logging import logger
from spatialdata.models import Image2DModel, ShapesModel, TableModel
from spatialdata.transformations.transformations import Identity, Scale
from xarray import DataArray

from spatialdata_io._constants._constants import VisiumKeys
from spatialdata_io._docs import inject_docs
from spatialdata_io.readers._utils._features import GENE_EXPRESSION, split_by_feature_type
from spatialdata_io.readers._utils._fullres import FULLRES_PLACEMENT_ATTR, fullres_placement
from spatialdata_io.readers._utils._utils import (
    _add_gene_id_and_genome,
    _read_counts,
    _set_observation_unit,
    _set_reader_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["visium"]


@inject_docs(vx=VisiumKeys)
def visium(
    path: str | Path,
    dataset_id: str | None = None,
    counts_file: str = VisiumKeys.FILTERED_COUNTS_FILE,
    fullres_image_file: str | Path | None = None,
    tissue_positions_file: str | Path | None = None,
    scalefactors_file: str | Path | None = None,
    var_names_make_unique: bool = True,
    protein_file: str | Path | None = None,
    controls: Literal["keep", "drop"] = "keep",
    barcode_rule: Mapping[str, str] | None = None,
    min_barcode_match: float = 1.0,
    array_reference: str | Path | None = None,
    barcode_coordinates: str | Path | None = None,
    whole_slide: bool = False,
    loupe_alignment: str | Path | None = None,
    imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs: Any,
) -> SpatialData:
    """Read *10x Genomics* Visium formatted dataset.

    This function reads the following files:

        - ``(<dataset_id>_)`{vx.FILTERED_COUNTS_FILE!r}```: Counts and metadata file.
        - ``{vx.IMAGE_HIRES_FILE!r}``: High resolution image.
        - ``{vx.IMAGE_LOWRES_FILE!r}``: Low resolution image.
        - ``{vx.SCALEFACTORS_FILE!r}``: Scalefactors file.
        - ``{vx.SPOTS_FILE_1!r}`` (SpaceRanger 1) or ``{vx.SPOTS_FILE_2!r}`` (SpaceRanger 2):
            Spots positions file.
        - ``fullres_image_file``: large microscopy image used as input for space ranger.

    The gene expression is the table ``"table"``. A Gene and Protein (CytAssist) counts file also holds Antibody
    Capture features, which become a second table ``"table_protein"`` annotating the same spots; antibody counts in
    a separate file are read with ``protein_file``. Any other feature type becomes ``"table_<type>"``.

    The spot circles have the physical size of the capture spots: 10x states Visium spots are 55 µm in diameter, spaced
    100 µm apart. The pixels per µm follow from the spots' array positions and that 100 µm spacing. Space Ranger's
    ``spot_diameter_fullres`` is not used for the circles: 10x describes it as a visualization estimate of 60-70 µm, not
    the spot size.

    .. seealso::

        - `Space Ranger output <https://support.10xgenomics.com/spatial-gene-expression/software/pipelines/latest/output/overview>`_.

    Parameters
    ----------
    path
        Path to the directory containing the data.
    dataset_id
        Dataset identifier to name the constructed `SpatialData` elements. The reader will try to infer it from the
        counts_file filen name (which defaults to ``{vx.FILTERED_COUNTS_FILE!r}``) file name. If the file name does not
        contain the dataset id, it needs to be provided.
    counts_file
        Name of the counts file, defaults to ``{vx.FILTERED_COUNTS_FILE!r}``; a common alternative is
        ``{vx.RAW_COUNTS_FILE!r}``. Also, use when the file names are not following the standard SpaceRanger
        conventions.
    fullres_image_file
        Path to the full-resolution image (the one passed to Space Ranger). If fewer than 99% of the spots fall
        inside it, it is not that image (e.g. a deposited crop or the CytAssist capture image): a warning is logged
        and it is skipped.
    tissue_positions_file
        Path to the tissue positions file.
    scalefactors_file
        Path to the scalefactors file.
    var_names_make_unique
        If `True`, call `.var_names_make_unique()` on each `AnnData` table.
    protein_file
        Antibody counts deposited apart from the counts file (e.g. SPOTS ``*_ADT.csv.gz``, GSE198353, or a CytAssist
        ``*_Protein.h5ad``): a delimited table of antibodies x barcodes (either orientation) or an ``.h5ad`` with
        the barcodes as ``obs_names``. It becomes ``"table_protein"`` on the spots it shares with the counts file;
        its values are taken as deposited.
    controls
        ``"keep"`` keeps any control features in ``"table"``, ``"drop"`` removes them. Every feature is typed by
        ``var["feature_types"]``, the 10x ``feature_type`` (``Gene Expression`` where the counts file has none);
        Antibody Capture goes to ``"table_protein"`` and any other type to ``"table_<type>"``.
    barcode_rule
        How the counts file's barcodes map to the ``tissue_positions`` barcodes when a re-export spells them
        differently (e.g. ``Injury72h_AAACAAGTATCTCCCA.1`` for ``AAACAAGTATCTCCCA-1``). ``"strip_prefix"`` is a
        regular expression removed from the start of each barcode; ``"suffix_from"`` and ``"suffix_to"`` replace a
        trailing suffix. The rule is never guessed. With a rule, the deposited barcodes stay in
        ``obs["barcode_deposited"]``. The rule, the match rate and the unmatched barcodes are recorded in each table's
        ``uns["visium_barcodes"]``.
    min_barcode_match
        Share of the counts barcodes (after ``barcode_rule``) that must be in ``tissue_positions``, else this raises.
        The default 1.0 raises on any miss. Below 1.0, every counts barcode is still kept: an unmatched one has no
        position (NaN) and is listed in ``uns["visium_barcodes"]["unmatched"]``.
    array_reference
        CSV of ``barcode,array_row,array_col`` for the slide's barcode set. A barcode's array position is fixed by
        the slide design, so ``array_row``/``array_col`` are taken from it (deposits can number them mirrored,
        zenodo 10404412); the deposited values are kept in ``obs["array_row_deposited"]``/``["array_col_deposited"]``
        and the count of differing spots in ``uns["spatialdata_io"]["array_reference"]``. Raises if a barcode is
        not in the reference, or the spots don't fit the reference array (see :func:`_lattice_fits`).
    barcode_coordinates
        Folder of Space Ranger's slide barcode lists (``visium-v<N>_coordinates.txt``: barcode, column, row; in a
        Space Ranger install under ``lib/python/cellranger/barcodes``), for a deposit of the counts only (no
        ``tissue_positions``). Each spot is placed at its slide position: the lists that hold every counts barcode
        (after ``barcode_rule`` and without the ``-1`` suffix) must give each the same position, else this raises.
        Coordinates are µm in the array frame, whose orientation relative to the tissue is unknown; there are no
        images. Recorded in each table's ``uns["spatialdata_io"]["positions_from_barcodes"]``.
    whole_slide
        With ``barcode_coordinates``: the counts hold every spot of the slide and no in-tissue call was deposited, so
        all spots are kept and there is no ``in_tissue`` information (recorded as such). Without it, counts that hold
        every spot are refused as a raw matrix.
    loupe_alignment
        With ``barcode_coordinates`` and ``fullres_image_file``: a Loupe Browser manual alignment json (``.json`` or
        ``.json.gz``) giving each array position's pixel position in that image. The spots are placed in the image only
        if the json's fiducials land on the image's fiducial dots and the image's own pixel size (OME-TIFF), if stated,
        is within 2% of the one from the 100 µm spot spacing; else the spots stay in the array frame and the image is
        not read. The checks and their outcome are recorded under ``positions_from_barcodes["loupe_alignment"]``.
    imread_kwargs
        Keyword arguments passed to :func:`dask_image.imread.imread`.
    image_models_kwargs
        Keyword arguments passed to :class:`spatialdata.models.Image2DModel`.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    path = Path(path)
    imread_kwargs = dict(imread_kwargs)
    image_models_kwargs = dict(image_models_kwargs)

    # try to infer library_id from the counts file
    library_id = None
    try:
        patt = re.compile(f".*{counts_file}")
        first_file = [i for i in os.listdir(path) if patt.match(i)][0]

        if f"_{counts_file}" in first_file:
            library_id = first_file.replace(f"_{counts_file}", "")
            counts_file = f"{library_id}_{counts_file}"
        elif counts_file == first_file:
            library_id = None
            counts_file = counts_file
        else:
            raise ValueError(
                f"Cannot determine the library_id. Expecting a file with format (<library_id>_)"
                f"{counts_file}. If the files have been renamed you may need to specify their file "
                f"names (not their paths), with some of the following arguments: `counts_file`, `fullres_image_file`, "
                f"`tissue_positions_file`, `scalefactors_file` arguments."
            )
    except IndexError as e:
        if counts_file is None:
            logger.error(
                f"{e}. \nError is due to the fact that the library id could not be found, if the counts file is `.mtx` "
                f"(or else), Please provide a `counts_file`.",
            )
            raise e
    assert counts_file is not None

    if library_id is None and dataset_id is None:
        raise ValueError(
            "Cannot determine the `library_id`. Please provide `dataset_id`; the `dataset_id` value will be used to "
            "name the elements in the `SpatialData` object."
        )

    if dataset_id is not None:
        if dataset_id != library_id and library_id is not None:
            logger.warning(
                f"`dataset_id: {dataset_id}` does not match `library_id: {library_id}`. `dataset_id: {dataset_id}` "
                f"will be used to build SpatialData."
            )
        library_id = dataset_id
    else:
        dataset_id = library_id
    assert dataset_id is not None

    # The second element of the returned tuple is the full library as contained in the metadata of
    # VisiumKeys.FILTERED_COUNTS_FILE. For instance, for the spatialdata-sandbox/visium dataset it is:
    #     spaceranger100_count_30458_ST8059048_mm10-3_0_0_premrna
    # We discard this value and use the one inferred from the filename of VisiumKeys.FILTERED_COUNTS_FILE, or the one
    # provided by the user in dataset_id
    if counts_file.endswith((".h5", ".mtx.gz")):
        kwargs.setdefault("gex_only", False)  # keep Antibody Capture features for `table_protein`
    if counts_file.endswith(".mtx.gz"):
        kwargs.setdefault("make_unique", False)  # names are made unique per table below
    adata, _ = _read_counts(path, counts_file=counts_file, library_id=library_id, **kwargs)

    from_barcodes = None
    if loupe_alignment is not None and (barcode_coordinates is None or fullres_image_file is None):
        raise ValueError("`loupe_alignment` needs `barcode_coordinates` and `fullres_image_file`.")
    if barcode_coordinates is not None and fullres_image_file is not None and loupe_alignment is None:
        raise ValueError("`barcode_coordinates` places spots in the array frame; an image needs `loupe_alignment`.")
    if barcode_coordinates is not None:
        if tissue_positions_file is not None or any(
            (path / "spatial" / f).exists() for f in (VisiumKeys.SPOTS_FILE_1, VisiumKeys.SPOTS_FILE_2)
        ):
            raise ValueError(f"{path} has tissue_positions; `barcode_coordinates` is for a deposit without them.")
        coords, from_barcodes = _barcode_positions(
            adata.obs_names, Path(barcode_coordinates), barcode_rule, whole_slide=whole_slide
        )
        if loupe_alignment is not None:
            assert fullres_image_file is not None
            placed, from_barcodes["loupe_alignment"] = _loupe_alignment(
                coords, path / loupe_alignment, path / fullres_image_file
            )
            if placed is None:
                logger.warning(f"{loupe_alignment} not used ({from_barcodes['loupe_alignment']['reason']}): no image.")
                fullres_image_file = None
            else:
                coords = placed
                from_barcodes["frame"] = f"{Path(fullres_image_file).name} pixels (Loupe alignment)"
        what = f"{counts_file} vs {'/'.join(from_barcodes['whitelists'])}"
    elif (path / "spatial" / VisiumKeys.SPOTS_FILE_1).exists() or (
        tissue_positions_file is not None and str(VisiumKeys.SPOTS_FILE_1) in str(tissue_positions_file)
    ):
        tissue_positions_file = (
            path / "spatial" / VisiumKeys.SPOTS_FILE_1
            if tissue_positions_file is None
            else path / tissue_positions_file
        )
    elif (path / "spatial" / VisiumKeys.SPOTS_FILE_2).exists() or (
        tissue_positions_file is not None and str(VisiumKeys.SPOTS_FILE_2) in str(tissue_positions_file)
    ):
        tissue_positions_file = (
            path / "spatial" / VisiumKeys.SPOTS_FILE_2
            if tissue_positions_file is None
            else path / tissue_positions_file
        )
    else:
        raise ValueError(f"Cannot find `tissue_positions` file in `{path}`.")
    if from_barcodes is None:
        coords = _read_tissue_positions(tissue_positions_file)
        what = f"{counts_file} vs {tissue_positions_file.name}"

    assert isinstance(adata.obs, pd.DataFrame)
    barcodes = _match_barcodes(adata, coords.index, barcode_rule, min_barcode_match, what)
    adata.obs = pd.merge(adata.obs, coords, how="left", left_index=True, right_index=True)
    # `coords` above is the raw `tissue_positions` table; the circles are built from the
    # spot coordinates in the order of `adata`, so keep them in a separate variable
    spot_coords = adata.obs[[VisiumKeys.SPOTS_X, VisiumKeys.SPOTS_Y]].to_numpy()
    adata.obsm["spatial"] = spot_coords
    adata.obs = pd.DataFrame(adata.obs)
    adata.obs.drop(columns=[VisiumKeys.SPOTS_X, VisiumKeys.SPOTS_Y], inplace=True)
    adata.obs["spot_id"] = np.arange(len(adata))
    var_names = adata.var_names.copy()  # antibodies share names with their genes (CD163), so dedupe per table
    adata.var_names_make_unique()

    if not adata.obs_names.is_unique:
        logger.info("Non-unique obs names detected, calling `obs_names_make_unique`.")
        # This is required for napari-spatialdata because of the join operation that would otherwise fail
        adata.obs_names_make_unique()

    if (path / "spatial" / VisiumKeys.SCALEFACTORS_FILE).exists() or (
        scalefactors_file is not None and (path / scalefactors_file).exists()
    ):
        scalefactors_file = (
            path / "spatial" / VisiumKeys.SCALEFACTORS_FILE if scalefactors_file is None else path / scalefactors_file
        )
        scalefactors = json.loads(scalefactors_file.read_bytes())
    else:
        # e.g. GSE263617: the hires/lowres images cannot be placed without their scale factors
        scalefactors = {}
        if from_barcodes is None:  # positions from barcodes have no images to place
            logger.warning(f"No scale factors file in {path}: the hires/lowres images are skipped.")
    # the circles are the physical spots, placed by the array (spots 100 µm apart), never by spot_diameter_fullres
    placed = ~np.isnan(spot_coords.astype(float)).any(axis=1)  # unmatched barcodes (min_barcode_match < 1) have none
    reference = None
    if array_reference is not None:
        ref = pd.read_csv(path / array_reference, index_col="barcode")
        key = adata.obs_names.str.replace(r"-\d+$", "", regex=True)
        if missing := sorted(set(key) - set(ref.index)):
            raise ValueError(f"{len(missing)} barcodes are not in {array_reference}, e.g. {missing[:3]}")
        differ = 0
        for c in ("array_row", "array_col"):
            adata.obs[f"{c}_deposited"] = adata.obs[c].to_numpy()
            adata.obs[c] = ref.loc[key, c].to_numpy()
            differ |= adata.obs[c].to_numpy() != adata.obs[f"{c}_deposited"].to_numpy()
        reference = {"file": Path(array_reference).name, "n_spots_differing": int(np.sum(differ))}
    px_per_um = _px_per_um(adata.obs[["array_col", "array_row"]].to_numpy(float)[placed], spot_coords[placed])
    if reference is not None:
        _lattice_fits(adata.obs[["array_col", "array_row"]].to_numpy(float)[placed], spot_coords[placed])

    transform_original = Identity()
    transforms = {
        res: Scale(np.array([scalefactors[key], scalefactors[key]]), axes=("y", "x"))
        for res, key in (("hires", VisiumKeys.SCALEFACTORS_HIRES), ("lowres", VisiumKeys.SCALEFACTORS_LOWRES))
        if key in scalefactors
    }
    shapes = {}
    circles = ShapesModel.parse(
        spot_coords,
        geometry=0,
        radius=_SPOT_DIAMETER_UM / 2.0 * px_per_um,
        index=adata.obs["spot_id"].copy(),
        transformations={dataset_id: transform_original}
        | {f"{dataset_id}_downscaled_{res}": t for res, t in transforms.items()},
    )
    shapes[dataset_id] = circles
    adata.obs["region"] = dataset_id
    if "feature_types" not in adata.var:
        adata.var["feature_types"] = GENE_EXPRESSION
    adata.var["_name"] = var_names.astype(str).to_numpy()
    tables = split_by_feature_type(adata, controls=controls)
    for t in tables.values():
        t.var_names = t.var.pop("_name").tolist()
    if protein_file is not None:
        if "table_protein" in tables:
            raise ValueError(f"{counts_file} already holds Antibody Capture features; drop `protein_file`.")
        tables["table_protein"] = _read_protein(path / protein_file, adata.obs)
    if "table" in tables:
        _add_gene_id_and_genome(tables["table"])
    for key, t in tables.items():
        t.uns["visium_barcodes"] = barcodes
        _set_observation_unit(t, None, 55)
        if reference is not None:
            t.uns["spatialdata_io"]["array_reference"] = reference
        if from_barcodes is not None:
            t.uns["spatialdata_io"]["positions_from_barcodes"] = from_barcodes
        tables[key] = TableModel.parse(t, region=dataset_id, region_key="region", instance_key="spot_id")
        if var_names_make_unique:
            tables[key].var_names_make_unique()

    images = {}
    placement = None  # the placement check of the given full-resolution image, recorded in sdata.attrs
    if fullres_image_file is not None:
        fullres_image_file = path / Path(fullres_image_file)
        if fullres_image_file.exists():
            image = _read_image(fullres_image_file, imread_kwargs)
            hires_file = path / VisiumKeys.IMAGE_HIRES_FILE
            hires_scalef = scalefactors.get(VisiumKeys.SCALEFACTORS_HIRES)
            in_tissue = adata.obs["in_tissue"].to_numpy() == 1 if "in_tissue" in adata.obs else None
            placement = fullres_placement(
                image.shape[-2:],
                spot_coords,
                in_tissue,
                hires_scalef,
                _read_png(hires_file, imread_kwargs).shape[-2:] if hires_file.exists() else None,
            )
            placement = {"file": fullres_image_file.name, **placement}
            reason = placement["reason"]
            if reason is not None:
                # e.g. a deposited crop or the CytAssist capture image: not the frame the spots were measured in
                logger.warning(
                    f"{fullres_image_file.name} ({image.shape[-1]} x {image.shape[-2]} px) is not the full-resolution "
                    f"image the spot coordinates refer to ({reason}); skipping it."
                )
            else:
                full_image = DataArray(image, dims=("c", "y", "x"))
                images[dataset_id + "_full_image"] = Image2DModel.parse(
                    full_image,
                    scale_factors=[2, 2, 2, 2],
                    transformations={dataset_id: transform_original},
                    rgb=None,
                    **image_models_kwargs,
                )
        else:
            logger.warning(f"File {fullres_image_file} does not exist, skipping...")

    for res, file in (("hires", VisiumKeys.IMAGE_HIRES_FILE), ("lowres", VisiumKeys.IMAGE_LOWRES_FILE)):
        if res in transforms and (path / file).exists():
            images[f"{dataset_id}_{res}_image"] = Image2DModel.parse(
                DataArray(_read_png(path / file, imread_kwargs), dims=("c", "y", "x")),
                transformations={f"{dataset_id}_downscaled_{res}": Identity(), dataset_id: transforms[res].inverse()},
                rgb=None,
            )

    sdata = SpatialData(images=images, shapes=shapes, tables=tables)
    if placement is not None:
        sdata.attrs[FULLRES_PLACEMENT_ATTR] = placement
    return _set_reader_metadata(sdata, "visium")


_BARCODE_RULE_KEYS = frozenset({"strip_prefix", "suffix_from", "suffix_to"})


def _apply_barcode_rule(deposited: pd.Index, rule: Mapping[str, str], what: str) -> pd.Index:
    """``deposited`` barcodes renamed by the declared ``rule``; raise if it changes none or merges two."""
    if unknown := set(rule) - _BARCODE_RULE_KEYS:
        raise ValueError(f"Unknown barcode_rule keys {sorted(unknown)}; expected {sorted(_BARCODE_RULE_KEYS)}.")
    if ("suffix_from" in rule) != ("suffix_to" in rule):
        raise ValueError("barcode_rule needs both `suffix_from` and `suffix_to`.")
    names = deposited.astype(str)
    if "strip_prefix" in rule:
        names = names.str.replace(f"^(?:{rule['strip_prefix']})", "", regex=True)
    if "suffix_from" in rule:
        sfx = names.str.endswith(rule["suffix_from"])
        names = names.where(~sfx, names.str[: -len(rule["suffix_from"])] + rule["suffix_to"])
    if (names == deposited).all():
        raise ValueError(f"barcode_rule {dict(rule)} changes no barcode of {what} (e.g. {deposited[0]!r}).")
    if not names.is_unique:
        raise ValueError(f"barcode_rule {dict(rule)} maps distinct barcodes of {what} to the same name.")
    return names


def _match_barcodes(
    adata: AnnData, positions: pd.Index, rule: Mapping[str, str] | None, min_match: float, what: str
) -> dict[str, Any]:
    """Apply the declared ``rule`` to ``adata.obs_names`` in place; raise below ``min_match`` barcodes in ``positions``.

    Space Ranger's positions list every spot of the array, so a counts barcode outside them is a spelling mismatch
    (or a foreign barcode) and its spot has no coordinates.
    """
    rule = dict(rule or {})
    if rule:
        deposited = adata.obs_names.astype(str)
        adata.obs_names = _apply_barcode_rule(deposited, rule, what)
        adata.obs["barcode_deposited"] = deposited.to_numpy()
    matched = adata.obs_names.isin(positions)
    rate = float(matched.mean()) if len(matched) else 1.0
    missing = adata.obs_names[~matched]
    if rate < min_match:
        raise ValueError(
            f"{len(missing)} of {adata.n_obs} counts barcodes are not in tissue_positions ({what}), e.g. "
            f"{missing[0]!r} (positions: {positions[0]!r}); match rate {rate:.4f} < min_barcode_match {min_match}. "
            "Declare how they map with `barcode_rule`."
        )
    return {
        "rule": rule,
        "min_barcode_match": float(min_match),
        "match_rate": rate,
        "n_counts_barcodes": int(adata.n_obs),
        "n_matched": int(matched.sum()),
        "unmatched": {"n": len(missing), "barcodes": [str(b) for b in missing]},
    }


def _read_protein(file: Path, spots: pd.DataFrame) -> AnnData:
    """Antibodies on the counts file's spots (``spots`` is its ``obs``), oriented by the barcodes."""
    if file.suffix == ".h5ad":
        p = read_h5ad(file)
        df = p.to_df()
    else:
        df = pd.read_csv(file, sep="\t" if ".tsv" in file.suffixes else ",", index_col=0)
        if df.columns.isin(spots.index).sum() > df.index.isin(spots.index).sum():
            df = df.T  # antibodies x barcodes
    common = spots.index[spots.index.isin(df.index)]
    if not len(common):
        raise ValueError(f"No barcode of {file.name} is a spot of the counts file.")
    return AnnData(
        sp.csr_matrix(df.loc[common].to_numpy()),
        obs=spots.loc[common].copy(),
        var=pd.DataFrame(index=df.columns.astype(str)),
    )


def _read_png(image_file: Path, imread_kwargs: dict[str, Any]) -> Any:
    """A hires/lowres image as ``(c, y, x)``; grayscale PNGs (e.g. GSE198353) have no channel axis."""
    im = imread(image_file, **imread_kwargs).squeeze()
    return im[None] if im.ndim == 2 else im.transpose(2, 0, 1)


def _read_image(image_file: Path, imread_kwargs: dict[str, Any]) -> Any:
    if "MAX_IMAGE_PIXELS" in imread_kwargs:
        from PIL import Image as ImagePIL

        ImagePIL.MAX_IMAGE_PIXELS = imread_kwargs.pop("MAX_IMAGE_PIXELS")
    if image_file.suffix.lower() == ".ndpi":  # Hamamatsu (E-MTAB-13024): a TIFF variant, full resolution is series 0
        import tifffile

        im = tifffile.imread(image_file)
    elif image_file.suffix != ".btf":
        im = imread(image_file, **imread_kwargs)
    else:
        # dask_image doesn't recognize .btf automatically
        im = imread2(image_file, **imread_kwargs)
        # Depending on the versions of the pipeline, the axes of the image file from the tiff data is ordered in
        # different ways; here let's implement a simple check on the shape to determine the axes ordering.
        # Note that a more robust check could be implemented; this could be the work of a future PR. Unfortunately,
        # the tif data does not (or does not always) have OME metadata, so even such more general parser could lead
        # to edge cases that could be addressed by a more interoperable file format.
    if len(im.shape) not in [3, 4]:
        raise ValueError(f"Image shape {im.shape} is not supported.")
    if len(im.shape) == 4:
        if im.shape[0] == 1:
            im = im.squeeze(0)
        else:
            raise ValueError(f"Image shape {im.shape} is not supported.")
    # for immunofluerence images there could be an arbitrary number of channels (usually, 2, 3 or 4); we can detect this
    # as the dimension which has the minimum size
    min_size = np.argmin(im.shape)
    if min_size == 0:
        image = im
    elif min_size == 2:
        image = im.transpose(2, 0, 1)
    else:
        raise ValueError(f"Image shape {im.shape} is not supported.")
    return image


# Visium array (10x Space Ranger outputs docs, "Tissue positions"): array_col "uses even numbers ... for even rows, and
# odd numbers ... for odd rows", so spots next to each other in a row are 2 columns apart, and the 10x glossary states the
# spots are "spaced 100 µm apart": one array_col step is 50 µm. The row spacing is not used (on Space Ranger output
# the row step is 1.74 column steps, not the sqrt(3) of an ideal hexagon).
_ARRAY_COL_UM = 50.0
# physical diameter of a Visium v1/v2 capture spot (10x glossary: "55 µm in diameter, spaced 100 µm apart")
_SPOT_DIAMETER_UM = 55.0


# A spot further than 0.75 column steps (37.5 µm) from its array position is not a fit. The nearest other position is
# 2 steps away, so 1.0 is the ambiguous midpoint; 0.75 keeps a quarter step from it. Space Ranger's own positions are
# not affine to that precision: 9 deposits (GSE310073, GSE325755, GSE271077) reach max 0.38 to 0.63, p99 0.28 to 0.35.
_MAX_OFF_LATTICE_COLS = 0.75


def _read_tissue_positions(file: Path) -> pd.DataFrame:
    if file.name == VisiumKeys.SPOTS_FILE_2:
        return pd.read_csv(file, header=0, index_col=0)
    assert file.name == VisiumKeys.SPOTS_FILE_1
    coords = pd.read_csv(file, header=None, index_col=0)
    # spaceranger_version < 2.0.0 but header detected: https://github.com/scverse/spatialdata-io/issues/146
    if "in_tissue" in coords.iloc[0].tolist():
        return pd.read_csv(file, header=0, index_col=0)
    coords.columns = ["in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    return coords


def _barcode_positions(
    deposited: pd.Index, folder: Path, rule: Mapping[str, str] | None, *, whole_slide: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The ``tissue_positions`` columns of the counts barcodes, from Space Ranger's slide barcode lists in ``folder``.

    ``pxl_col_in_fullres``/``pxl_row_in_fullres`` are µm in the array frame: 50 µm per column and 50·√3 µm per row,
    so neighbouring spots are 100 µm apart.
    """
    names = _apply_barcode_rule(deposited.astype(str), rule, "the counts file") if rule else deposited.astype(str)
    key = names.str.replace(r"-\d+$", "", regex=True)
    lists = sorted(folder.glob("visium-v*_coordinates.txt"))
    if not lists:
        raise FileNotFoundError(f"No visium-v*_coordinates.txt in {folder}.")
    hits = {}
    slide_spots = 0
    for f in lists:
        table = pd.read_csv(f, sep="\t", header=None, names=["barcode", "col", "row"], index_col=0)
        if key.isin(table.index).all():
            hits[f.name.removesuffix("_coordinates.txt")] = table.loc[key, ["col", "row"]].to_numpy() - 1
            slide_spots = len(table)
    positions = list(hits.values())
    if not hits or any((p != positions[0]).any() for p in positions[1:]):
        raise ValueError(
            f"no single slide family holds all {len(key)} barcodes (lists holding them all: {sorted(hits) or 'none'})."
        )
    if key.nunique() == slide_spots and not whole_slide:  # in_tissue is the matrix's barcodes: a raw matrix can't be
        raise ValueError(f"the counts hold all {slide_spots} spots of the slide: a raw matrix, not the tissue spots.")
    col, row = positions[0][:, 0], positions[0][:, 1]
    coords = pd.DataFrame(
        {
            "array_row": row,
            "array_col": col,
            VisiumKeys.SPOTS_Y: row * _ARRAY_COL_UM * np.sqrt(3),
            VisiumKeys.SPOTS_X: col * _ARRAY_COL_UM,
        },
        index=names,
    )
    record = {
        "whitelists": sorted(hits),
        "folder": str(folder),
        "frame": "array, orientation vs tissue unknown",
        "in_tissue": "not deposited (whole slide): every spot kept"
        if whole_slide
        else "filtered matrix (assumed spaceranger call)",
    }
    return coords, record


# Loupe alignment gates. Fiducial contrast is 1 - mean(inside the dot) / mean(ring around it). GSE229699 (GSM7173404,
# GSM7173405, GSM7173406) measures 0.098 to 0.106 at the json's positions, and -0.026 to 0.036 with the positions
# shifted by 0.8 dots or mirrored in x; 0.07 sits between them.
_MIN_FIDUCIAL_CONTRAST = 0.07
_MAX_PIXEL_SIZE_DIFF = 0.02  # the image's own pixel size vs the one from the 100 µm spot spacing


def _loupe_alignment(coords: pd.DataFrame, json_file: Path, image_file: Path) -> tuple[pd.DataFrame | None, dict]:
    """Place the spots in ``image_file`` with a Loupe alignment json, or return ``None`` and the reason it was not used.

    ``coords`` are :func:`_barcode_positions`' (array row/col per barcode); the json gives each array position's
    pixel position in the image. It is trusted only if its fiducials land on the image's dark fiducial dots and, when the
    image (OME-TIFF) states its pixel size, that agrees with the one from the 100 µm spot spacing.
    """
    import gzip

    import tifffile
    import zarr

    with (gzip.open if json_file.suffix == ".gz" else open)(json_file, "rb") as f:
        loupe = json.load(f)
    oligo = pd.DataFrame(loupe["oligo"]).set_index(["row", "col"])
    um_per_px = 1 / _px_per_um(
        oligo.index.to_frame()[["col", "row"]].to_numpy(float), oligo[["imageX", "imageY"]].to_numpy()
    )
    record: dict[str, Any] = {"file": json_file.name, "image": image_file.name, "um_per_px": um_per_px}
    with tifffile.TiffFile(image_file) as tif:
        ome = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', tif.ome_metadata or "")
        img = zarr.open(tif.pages[0].aszarr(), mode="r")  # read patch by patch, not the whole image
        r = loupe["fiducial"][0]["dia"] / 2
        h = round(3 * r)
        yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
        d = np.hypot(xx, yy)
        inside, ring = [], []
        for fid in loupe["fiducial"]:
            x, y = round(fid["imageX"]), round(fid["imageY"])
            if x - h < 0 or y - h < 0 or x + h + 1 > img.shape[1] or y + h + 1 > img.shape[0]:
                continue
            patch = np.asarray(img[y - h : y + h + 1, x - h : x + h + 1], float)
            patch = patch if patch.ndim == 2 else patch.mean(axis=2)
            inside.append(patch[d <= 0.7 * r].mean())
            ring.append(patch[(d >= 1.5 * r) & (d <= 2.5 * r)].mean())
    record["fiducial_contrast"] = float(1 - np.mean(inside) / np.mean(ring)) if inside else None
    record["pixel_size"] = f"image {ome.group(1)} µm/px" if ome else "pixel size from array pitch"
    if not inside:
        record["reason"] = "no fiducial lies inside the image"
    elif record["fiducial_contrast"] < _MIN_FIDUCIAL_CONTRAST:
        record["reason"] = f"fiducials don't land on the image's dots (contrast {record['fiducial_contrast']:.3f})"
    elif ome and abs(float(ome.group(1)) / um_per_px - 1) > _MAX_PIXEL_SIZE_DIFF:
        record["reason"] = f"image pixel size {ome.group(1)} µm vs {um_per_px:.4f} from the spot spacing"
    else:
        record["reason"] = None
        xy = oligo.loc[list(zip(coords["array_row"], coords["array_col"], strict=True)), ["imageX", "imageY"]]
        coords = coords.assign(
            **{VisiumKeys.SPOTS_X: xy["imageX"].to_numpy(), VisiumKeys.SPOTS_Y: xy["imageY"].to_numpy()}
        )
        # in_tissue stays the matrix's barcodes; the json's own tissue calls are compared, not used
        tissue = set(oligo.index[oligo["tissue"].fillna(False).astype(bool)]) if "tissue" in oligo else set()
        record["n_tissue_differing"] = len(set(zip(coords["array_row"], coords["array_col"], strict=True)) ^ tissue)
        return coords, record
    return None, record


def _lattice_fits(array_col_row: np.ndarray, spot_xy: np.ndarray) -> None:
    """Raise unless every spot lies within 0.75 column steps of the affine fit of its array position.

    The fit is affine in ``(array_col, array_row)``: a whole-array mirror fits as well as the right numbering, so
    this checks that each spot's pixel position belongs to its array position, not the numbering's direction.
    """
    design = np.column_stack([array_col_row, np.ones(len(array_col_row))])
    coef, *_ = np.linalg.lstsq(design, spot_xy, rcond=None)
    off = np.linalg.norm(design @ coef - spot_xy, axis=1).max() / np.linalg.norm(coef[0])
    if off > _MAX_OFF_LATTICE_COLS:
        raise ValueError(
            f"The spots don't fit the reference array: one lies {off:.2f} column steps from its array position "
            f"(at most {_MAX_OFF_LATTICE_COLS})."
        )


def _px_per_um(array_col_row: np.ndarray, spot_xy: np.ndarray) -> float:
    """Full-resolution pixels per µm, from the spots' array positions and pixel positions.

    A least-squares affine fit of the pixel positions on ``(array_col, array_row)`` gives the pixel step of one array
    column, which is 50 µm. Raises if the array is not Visium's, where a spot's column and row have the same parity.
    """
    col, row = array_col_row[:, 0].astype(int), array_col_row[:, 1].astype(int)
    if np.any((col - row) % 2):
        raise ValueError(
            "The spots are not on a Visium v1/v2 array (array_col and array_row of a spot must be both even or both "
            "odd), so the pixel size cannot be derived from it."
        )
    design = np.column_stack([array_col_row, np.ones(len(array_col_row))])
    coef, *_ = np.linalg.lstsq(design, spot_xy, rcond=None)
    px_per_col = float(np.linalg.norm(coef[0]))
    if px_per_col == 0:
        raise ValueError("Cannot derive the pixel size from spots that all share one array column.")
    return px_per_col / _ARRAY_COL_UM
