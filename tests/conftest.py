import pytest
from click.testing import CliRunner


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _cosmx_rasters_allowed(monkeypatch, request):
    """CosMx image/CellLabels reads are refused in production until the audit items are fixed; tests keep the
    raster code exercised, except tests marked ``cosmx_raster_guard``."""
    if "cosmx_raster_guard" not in request.keywords:
        from spatialdata_io.readers.cosmx import _reader

        monkeypatch.setattr(_reader, "ALLOW_UNVERIFIED_RASTERS", True)
