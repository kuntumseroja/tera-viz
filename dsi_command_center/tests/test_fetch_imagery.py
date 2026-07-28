import os

from dsi_command_center.core.models import Asset, Registry
from dsi_command_center.pipeline import fetch_imagery


def _asset(asset_id, lon=100.0, lat=0.0):
    return Asset(id=asset_id, name=asset_id, commodity="coal", asset_type="mine",
                 lon=lon, lat=lat, throughput_tpd=1000.0, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [lon - 0.01, lat - 0.01], [lon + 0.01, lat - 0.01],
                     [lon + 0.01, lat + 0.01], [lon - 0.01, lat + 0.01],
                     [lon - 0.01, lat - 0.01]]]})


def _registry(assets):
    return Registry(assets={a.id: a for a in assets}, corridors={}, hazards=[],
                    scenarios={}, economics={}, hash="test00000000")


def test_tile_paths_are_derived_from_the_asset_id(tmp_path):
    paths = fetch_imagery.tile_paths(str(tmp_path), "kideco_paser")
    assert paths["t0"].endswith("kideco_paser_t0_s2l2a.tif")
    assert paths["t1"].endswith("kideco_paser_t1_s2l2a.tif")
    assert paths["sar"].endswith("kideco_paser_t1_s1grd.tif")
    assert all(p.startswith(str(tmp_path)) for p in paths.values())


def test_existing_tiles_are_reported_without_any_download(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("fetch attempted despite skip_existing and a present file")

    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", explode)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", explode)

    paths = fetch_imagery.tile_paths(str(tmp_path), "site_a")
    for path in paths.values():
        with open(path, "wb") as f:
            f.write(b"complete-tile-bytes")

    result = fetch_imagery.fetch_all(_registry([_asset("site_a")]), str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")
    assert result["site_a"] == paths


def test_a_truncated_tile_is_retried_instead_of_trusted(tmp_path, monkeypatch):
    """A zero-byte tile left by a killed prior run must be re-fetched.

    An interrupted download leaves a truncated (often zero-byte) file on
    disk. Silently trusting it as "already fetched" would feed corrupt
    imagery into the analysis pipeline instead of retrying the download.
    """
    calls = []

    def fake_s2(lat, lon, date_range, output_path, max_cloud=15):
        calls.append(output_path)
        with open(output_path, "wb") as f:
            f.write(b"real-s2-bytes")
        return output_path

    def fake_sar(lat, lon, date_range, output_path):
        calls.append(output_path)
        with open(output_path, "wb") as f:
            f.write(b"real-sar-bytes")
        return output_path

    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", fake_s2)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", fake_sar)

    paths = fetch_imagery.tile_paths(str(tmp_path), "site_a")
    for path in paths.values():
        open(path, "wb").close()  # zero-byte stub, as a killed download would leave

    result = fetch_imagery.fetch_all(_registry([_asset("site_a")]), str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")

    assert set(calls) == set(paths.values())
    assert result["site_a"] == paths


def test_a_failed_download_records_none_instead_of_aborting_the_run(tmp_path, monkeypatch):
    """One unavailable scene must not cost the wall its other eleven sites."""
    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", lambda *a, **k: None)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", lambda *a, **k: None)

    registry = _registry([_asset("site_a"), _asset("site_b", lon=101.0)])
    result = fetch_imagery.fetch_all(registry, str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")

    assert set(result) == {"site_a", "site_b"}
    assert result["site_a"] == {"t0": None, "t1": None, "sar": None}


def test_a_successful_download_records_the_written_path(tmp_path, monkeypatch):
    def fake_s2(lat, lon, date_range, output_path, max_cloud=15):
        open(output_path, "wb").close()
        return output_path

    def fake_sar(lat, lon, date_range, output_path):
        open(output_path, "wb").close()
        return output_path

    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", fake_s2)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", fake_sar)

    result = fetch_imagery.fetch_all(_registry([_asset("site_a")]), str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")

    assert result["site_a"]["t0"].endswith("site_a_t0_s2l2a.tif")
    assert os.path.exists(result["site_a"]["t1"])


def test_default_date_ranges_are_bitemporal_and_ordered():
    t0_start = fetch_imagery.DATE_RANGE_T0.split("/")[0]
    t1_start = fetch_imagery.DATE_RANGE_T1.split("/")[0]
    assert t0_start < t1_start
