from __future__ import annotations

import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import dask.array as da
import pandas as pd
import tifffile
import zarr
from spatialdata import SpatialData, sanitize_name
from spatialdata._logging import logger
from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Affine, BaseTransformation, Identity, Scale

from spatialdata_io.readers._utils._utils import (
    _fit_scale_factors,
    _initialize_raster_models_kwargs,
    _set_observation_unit,
    _set_reader_metadata,
)

__all__ = ["imc", "imc_mcd"]

# Hyperion/XTi ablate a 1 µm spot per pixel; no IMC export states it
PIXEL_SIZE_UM = 1.0
_CHANNEL_NAME = re.compile(r'<(?:\w+:)?Channel [^>]*Name="([^"]+)"')
_ROI_SUFFIX = re.compile(r"(\.ome)?\.tiff?$|\.zarr(\.zip)?$|\.txt$", re.IGNORECASE)


def imc(
    path: str | Path | Sequence[str | Path],
    *,
    panel: str | Path | None = None,
    panel_name_column: str = "name",
    labels: Mapping[str, str | Path | Sequence[str | Path]] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
    labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> SpatialData:
    """Read *imaging mass cytometry* (IMC) regions of interest (ROIs) exported from MCD files.

    ``path`` is one of:

        - an OME-NGFF ``.zarr`` folder or ``.zarr.zip`` (e.g. IDR/BioImage Archive conversions): the full-resolution
          level, with the ``omero`` channel labels, and each ``labels`` image as ``<roi>_<name>_labels``;
        - an OME-TIFF with one single-channel OME-XML document per page (e.g. MCD Viewer exports, which lack
          ``SizeC``), or with one OME-XML document on the first page for all channels (e.g. imctools ``full_stack`` exports): the
          channel names come from the ``<Channel Name>`` entries;
        - a Fluidigm/Hyperion ``.txt`` ROI export (one row per pixel, one column per channel; read with :mod:`readimc`,
          extra ``mcd``): channels are named by their antibody label, else the metal, as in :func:`imc_mcd`, and
          ``sdata.attrs["imc"]["panel_metal"]`` records each channel's metal;
        - a multi-page TIFF or ImageJ hyperstack (e.g. a steinbock ``img/<roi>.tiff``): the channel names are the
          ``name`` column of ``panel`` (steinbock ``panel.csv``), else ``ch0``, ``ch1``, ... steinbock writes every
          panel channel to ``img/``, whatever ``keep`` says, so every channel is read; ``sdata.attrs["imc"]``
          records each image's ``keep`` column under ``"panel_keep"`` (one value per channel). A TIFF with only the
          ``keep`` 1 channels is named by those rows. The metal tag of each channel goes under ``"panel_metal"``,
          from a ``metal`` / ``MetalTag`` / ``metal_tag`` column, or from ``channel`` when every value there is a
          metal isotope (``Pr141``, ``132Xe``).

    The image is stored as ``<roi>_image``, ``<roi>`` being the file name without its image extension (``.ome.tiff``,
    ``.zarr.zip``, ...), made a valid element name by :func:`spatialdata.sanitize_name`. IMC ablates 1 µm per pixel,
    so pixels are µm: all elements have ``Identity`` to ``"global"``, and ``sdata.attrs["imc"]`` records
    ``pixel_size_um`` 1.0 with its source.

    ``path`` may also be a sequence of ROI images (e.g. all ROIs of one patient), each read as above into its own
    elements of one :class:`spatialdata.SpatialData`. Exported ROIs carry no stage position, so each ROI then gets
    its own coordinate system named after it.

    Parameters
    ----------
    path
        The ROI image, or a sequence of ROI images.
    panel
        steinbock ``panel.csv`` (or the same table as ``.xlsx``, which needs ``openpyxl``) naming the channels of a
        TIFF without channel names.
    panel_name_column
        The ``panel`` column holding the channel names (steinbock: ``name``; e.g. ``Target`` in other panels).
    labels
        Segmentation masks of the ROI by name, e.g. ``{"cells": ".../masks/<roi>.tiff"}``. Each is stored as
        ``<roi>_<name>_labels`` and must have the image's shape. For several ROIs, give one mask per ROI, in the
        order of ``path``.
    image_models_kwargs
        Keyword arguments for :class:`spatialdata.models.Image2DModel`.
    labels_models_kwargs
        Keyword arguments for :class:`spatialdata.models.Labels2DModel`.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    paths = [Path(path)] if isinstance(path, str | Path) else [Path(p) for p in path]
    roi_labels = {name: [Path(m)] if isinstance(m, str | Path) else [Path(x) for x in m] for name, m in labels.items()}
    if bad := {name: len(m) for name, m in roi_labels.items() if len(m) != len(paths)}:
        raise ValueError(f"Expected one mask per ROI ({len(paths)}), got {bad}.")
    image_models_kwargs, labels_models_kwargs = _initialize_raster_models_kwargs(
        image_models_kwargs, labels_models_kwargs
    )
    images: dict[str, Any] = {}
    label_elements: dict[str, Any] = {}
    panel_keep: dict[str, list[int]] = {}
    panel_metal: dict[str, list[str]] = {}
    for i, roi_path in enumerate(paths):
        cs = "global" if len(paths) == 1 else _roi_name(roi_path)
        im, lab, keep, metals = _read_roi(
            roi_path,
            panel,
            panel_name_column,
            {name: m[i] for name, m in roi_labels.items()},
            {cs: Identity()},
            image_models_kwargs,
            labels_models_kwargs,
        )
        if im.keys() & images.keys():
            raise ValueError(f"Two ROIs are both named {_roi_name(roi_path)}.")
        images |= im
        label_elements |= lab
        if keep is not None:
            panel_keep |= dict.fromkeys(im, keep)
        if metals is not None:
            panel_metal |= dict.fromkeys(im, metals)

    sdata = SpatialData(images=images, labels=label_elements)
    sdata.attrs["imc"] = {
        "roi": paths[0].name if len(paths) == 1 else [p.name for p in paths],
        "pixel_size_um": PIXEL_SIZE_UM,
        "pixel_size_source": "instrument spec (Hyperion/XTi ablation)",
    }
    if panel_keep:
        sdata.attrs["imc"]["panel_keep"] = panel_keep
    if panel_metal:
        sdata.attrs["imc"]["panel_metal"] = panel_metal
    for table in sdata.tables.values():
        _set_observation_unit(table, "cell", None)
    return _set_reader_metadata(sdata, "imc")


def imc_mcd(
    path: str | Path,
    *,
    acquisitions: Sequence[int] | None = None,
    labels: Mapping[str, Mapping[int, str | Path]] = MappingProxyType({}),
    image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
    labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> SpatialData:
    """Read all acquisitions (ROIs) of a raw *IMC* ``.mcd`` file with :mod:`readimc` (extra ``mcd``).

    Each acquisition becomes the image ``<mcd>_<id>_image``, ``<mcd>`` being the file name without its extension,
    with channels named by their antibody label (the metal, e.g. ``Ir191``, where unlabelled). The pixel size is the
    acquisition's ablation distance. Acquisitions with stage coordinates are placed on the slide in µm in
    ``"global"`` (with the stage y axis negated where it points up, so the images keep their orientation); any other
    gets its own coordinate system in µm, named after the image. Acquisitions that cannot be
    read (e.g. aborted ones) are skipped with a warning. ``sdata.attrs["imc"]`` lists each acquisition's id,
    description, pixel size and placement, and each channel's antibody label and metal (``channel_labels``,
    ``channel_metals``, in image order).

    Parameters
    ----------
    path
        The ``.mcd`` file.
    acquisitions
        Acquisition ids to read (e.g. one core of a tissue microarray); all by default.
    labels
        Deposited segmentation masks by name and acquisition id, e.g. ``{"cells": {1: ".../<mcd>_a1_mask.tiff"}}``.
        Each is stored as ``<mcd>_<id>_<name>_labels`` in the acquisition's frame and must have its shape.
    image_models_kwargs
        Keyword arguments for :class:`spatialdata.models.Image2DModel`.
    labels_models_kwargs
        Keyword arguments for :class:`spatialdata.models.Labels2DModel`.

    Returns
    -------
    :class:`spatialdata.SpatialData`
    """
    from readimc import MCDFile

    path = Path(path)
    image_models_kwargs, labels_models_kwargs = _initialize_raster_models_kwargs(
        image_models_kwargs, labels_models_kwargs
    )
    stem = sanitize_name(path.stem)
    images, label_elements, info = {}, {}, []
    with MCDFile(path) as f:
        for slide in f.slides:
            for acq in slide.acquisitions:
                if acquisitions is not None and acq.id not in acquisitions:
                    continue
                try:
                    data = f.read_acquisition(acq)
                except Exception as e:  # noqa: BLE001 - aborted or truncated acquisitions
                    logger.warning(f"{path.name}: skipping acquisition {acq.id} ({acq.description}): {e}")
                    continue
                key = f"{stem}_{acq.id}"
                names = _label_names(acq.channel_labels, acq.channel_names)
                transform, cs = _stage_transform(acq), "global"
                if transform is None:
                    transform, cs = (
                        Scale([acq.pixel_size_x_um or 1.0, acq.pixel_size_y_um or 1.0], axes=("x", "y")),
                        key,
                    )
                images[f"{key}_image"] = Image2DModel.parse(
                    da.from_array(data),
                    dims=("c", "y", "x"),
                    c_coords=names,
                    transformations={cs: transform},
                    **_fit_scale_factors(image_models_kwargs, data.shape[-2:]),
                )
                for name, masks in labels.items():
                    if acq.id in masks:
                        label_elements[f"{key}_{sanitize_name(name)}_labels"] = _parse_mask(
                            Path(masks[acq.id]), data.shape[-2:], {cs: transform}, labels_models_kwargs
                        )
                info.append(
                    {
                        "id": acq.id,
                        "description": acq.description,
                        "pixel_size_um": acq.pixel_size_x_um,
                        "coordinate_system": cs,
                        # both, per channel in image order: the channel name keeps only one of them
                        "channel_labels": [str(label or "") for label in acq.channel_labels],
                        "channel_metals": [str(metal) for metal in acq.channel_names],
                    }
                )
    if not images:
        raise ValueError(f"No readable acquisition in {path}.")
    read = {a["id"] for a in info}
    if missing := {name: ids for name, m in labels.items() if (ids := sorted(set(m) - read))}:
        raise ValueError(f"Masks for acquisitions that were not read: {missing}.")
    sdata = SpatialData(images=images, labels=label_elements)
    sdata.attrs["imc"] = {
        "mcd": path.name,
        "acquisitions": info,
        "pixel_size_source": "MCD AblationDistanceBetweenShots",
    }
    for table in sdata.tables.values():
        _set_observation_unit(table, "cell", None)
    return _set_reader_metadata(sdata, "imc")


def _stage_transform(acq: Any) -> BaseTransformation | None:
    """Pixels -> slide µm from the acquisition's stage corners (top left, top right, bottom right, bottom left)."""
    corners = acq.roi_coords_um
    if corners is None or not acq.width_px or not acq.height_px:
        return None
    (x0, y0), (x1, y1), _, (x3, y3) = corners
    if y3 < y0:  # the Hyperion stage y axis points up; negate it so the images are not shown upside down
        y0, y1, y3 = -y0, -y1, -y3
    w, h = acq.width_px, acq.height_px
    matrix = [[(x1 - x0) / w, (x3 - x0) / h, x0], [(y1 - y0) / w, (y3 - y0) / h, y0], [0, 0, 1]]
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))


def _read_roi(
    path: Path,
    panel: str | Path | None,
    panel_name_column: str,
    labels: Mapping[str, Path],
    transformations: dict[str, Any],
    image_models_kwargs: Mapping[str, Any],
    labels_models_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[int] | None, list[str] | None]:
    """The image and label elements of one ROI, and the panel's ``keep`` value and metal of each channel, if any."""
    names: list[str] | None
    keep = metals = None
    ngff_labels: dict[str, da.Array] = {}
    if ".zarr" in path.suffixes:
        image, names, ngff_labels = _read_ngff(path)
    elif path.suffix.lower() == ".txt":
        image, names, metals = _read_txt(path)
    else:
        image, names = _read_tiff(path)
        if names is None and panel is not None:
            names, keep, metals = _panel_names(Path(panel), image.shape[0], panel_name_column)
        elif names is None:
            names = [f"ch{i}" for i in range(image.shape[0])]
    if len(names) != image.shape[0]:
        raise ValueError(f"{path.name} has {image.shape[0]} channels, but {len(names)} channel names were found.")

    roi = _roi_name(path)
    images = {
        f"{roi}_image": Image2DModel.parse(
            image,
            dims=("c", "y", "x"),
            c_coords=names,
            transformations=transformations,
            **_fit_scale_factors(image_models_kwargs, image.shape[1:]),
        )
    }
    label_elements = {
        f"{roi}_{sanitize_name(name)}_labels": Labels2DModel.parse(
            mask,
            dims=("y", "x"),
            transformations=transformations,
            **_fit_scale_factors(labels_models_kwargs, mask.shape),
        )
        for name, mask in ngff_labels.items()
    }
    for name, mask_path in labels.items():
        label_elements[f"{roi}_{sanitize_name(name)}_labels"] = _parse_mask(
            mask_path, image.shape[1:], transformations, labels_models_kwargs
        )
    return images, label_elements, keep, metals


def _parse_mask(
    path: Path, shape: tuple[int, ...], transformations: dict[str, Any], labels_models_kwargs: Mapping[str, Any]
) -> Any:
    """A mask TIFF as a labels element; it must have the image's ``(y, x)`` shape.

    A mask larger than its image whose extra rows and columns are all background is cropped to the image: the padding
    holds no cell (zenodo:6838169, 512 x 512 masks of 500 x 500 ROIs).
    """
    mask = tifffile.imread(path, is_ome=False)
    mask = mask.reshape(mask.shape[-2:]) if mask.ndim > 2 and mask.size == mask.shape[-2] * mask.shape[-1] else mask
    h, w = shape
    if mask.shape[0] >= h and mask.shape[1] >= w and not mask[h:].any() and not mask[:, w:].any():
        mask = mask[:h, :w]
    if mask.shape != tuple(shape):
        raise ValueError(f"Mask {path} has shape {mask.shape}; expected {tuple(shape)}.")
    return Labels2DModel.parse(
        mask, dims=("y", "x"), transformations=transformations, **_fit_scale_factors(labels_models_kwargs, mask.shape)
    )


def _read_tiff(path: Path) -> tuple[da.Array, list[str] | None]:
    """The ``(c, y, x)`` image of a TIFF and its OME channel names (``None`` if there is not one per channel)."""
    # is_ome=False: per-page OME-XML without SizeC breaks tifffile's OME series parsing
    with tifffile.TiffFile(path, is_ome=False) as tf:
        descriptions = [getattr(p, "description", "") or "" for p in tf.pages]
    names = [m.group(1) if (m := _CHANNEL_NAME.search(d)) else None for d in descriptions]
    if not all(names):  # one OME-XML document on the first page for all channels (e.g. imctools stacks)
        names = _CHANNEL_NAME.findall(descriptions[0])
    image = da.from_zarr(zarr.open(tifffile.imread(path, is_ome=False, aszarr=True), mode="r"))
    image = image.reshape((-1, *image.shape[-2:]))
    return image, names if all(names) and len(names) == image.shape[0] else None  # type: ignore[return-value]


def _label_names(labels: Sequence[str], metals: Sequence[str]) -> list[str]:
    """Channel names: the antibody label, else the metal; every name gets its metal when two labels repeat."""
    names = [label or metal for label, metal in zip(labels, metals, strict=True)]
    return [f"{n}_{m}" for n, m in zip(names, metals, strict=True)] if len(set(names)) < len(names) else names


def _read_txt(path: Path) -> tuple[da.Array, list[str], list[str]]:
    """The ``(c, y, x)`` image of a Fluidigm/Hyperion ``.txt`` ROI export (read with :mod:`readimc`), names and metals."""
    from readimc import TXTFile

    with TXTFile(path) as f:
        data = f.read_acquisition()
        labels, metals = list(f.channel_labels), list(f.channel_names)
    return da.from_array(data), _label_names(labels, metals), metals


def _read_ngff(path: Path) -> tuple[da.Array, list[str], dict[str, da.Array]]:
    """The full-resolution ``(c, y, x)`` image of an OME-NGFF ROI, its ``omero`` channel labels and its ``labels``.

    The image group is the shallowest one with ``multiscales``: BioImage Archive zips can nest it (S-BIAD1961 has
    ``experimentA_backup/<TMA>/<ROI>.zarr/``). Each ``labels`` image (https://ngff.openmicroscopy.org/0.4/#labels-md)
    is returned as its full-resolution ``(y, x)`` array.
    """
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            roots = [
                n.removesuffix(".zattrs").rstrip("/")
                for n in zf.namelist()
                if n.endswith(".zattrs") and "multiscales" in zf.read(n).decode()
            ]
        if not roots:
            raise ValueError(f"{path.name} has no OME-NGFF multiscales group.")
        root = min(roots, key=lambda n: n.count("/"))
        group = zarr.open_group(zarr.storage.ZipStore(path, mode="r"), path=root, mode="r")
    else:
        group = zarr.open_group(path, mode="r")
    image, attrs = _ngff_level0(group)
    names = [str(c.get("label", f"ch{i}")) for i, c in enumerate(attrs.get("omero", {}).get("channels", []))]
    names = names or [f"ch{i}" for i in range(image.shape[0])]
    label_names = group["labels"].attrs.get("labels", []) if "labels" in group else []
    labels = {str(n): _ngff_level0(group["labels"][n])[0].squeeze() for n in label_names}
    return image, names, labels


def _ngff_level0(group: zarr.Group) -> tuple[da.Array, dict[str, Any]]:
    """The full-resolution level of an OME-NGFF multiscales group without its t/z axes, and the group's attrs."""
    attrs: dict[str, Any] = dict(group.attrs.asdict())
    multiscales = attrs["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in multiscales["axes"]]
    image = da.from_zarr(group[multiscales["datasets"][0]["path"]])
    return image[tuple(0 if a in ("t", "z") else slice(None) for a in axes)], attrs


def _roi_name(path: Path) -> str:
    """The file name without its image extension (``.ome.tiff``, ``.tiff``, ``.zarr.zip``, ...), as an element name."""
    return sanitize_name(_ROI_SUFFIX.sub("", path.name))


def _panel_names(
    panel: Path, n_channels: int, name_column: str = "name"
) -> tuple[list[str], list[int] | None, list[str] | None]:
    """The channel names of a steinbock ``panel.csv``, its ``keep`` values and each channel's metal tag.

    steinbock's ``preprocess imc images`` writes every panel channel, so all rows name the channels. Only a TIFF with
    as many channels as ``keep`` 1 rows, and not as many as rows, is named by the ``keep`` 1 rows. ``keep`` and the
    metals are `None` when the panel has no such column (:func:`_panel_metal_column`).
    """
    df = pd.read_excel(panel) if panel.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(panel)
    if name_column not in df.columns:
        raise ValueError(
            f"{panel.name} has no {name_column!r} column (set panel_name_column); columns: {list(df.columns)}"
        )
    if "keep" in df.columns and len(df) != n_channels and int(df["keep"].astype(bool).sum()) == n_channels:
        logger.info(f"{panel.name}: the image has only the {n_channels} channels with keep 1; naming them by those.")
        df = df[df["keep"].astype(bool)]
    keep = df["keep"].astype(int).tolist() if "keep" in df.columns else None
    metal = _panel_metal_column(df)
    metals = [str(m) for m in df[metal]] if metal is not None else None
    return [str(n) for n in df[name_column]], keep, metals


_METAL_COLUMNS = ("metal", "metaltag", "metal_tag")
_ISOTOPE = re.compile(r"^(?:[A-Z][a-z]?\d{2,3}|\d{2,3}[A-Z][a-z]?)(?:Di)?$")


def _panel_metal_column(df: pd.DataFrame) -> str | None:
    """The panel column holding the metal tags: one named for it, else ``channel`` when every value is an isotope."""
    named = [c for c in df.columns if str(c).lower() in _METAL_COLUMNS]
    if named:
        return str(named[0])
    if "channel" in df.columns and len(df) and all(_ISOTOPE.match(str(v).strip()) for v in df["channel"]):
        return "channel"
    return None
