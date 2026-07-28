import os
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import rasterio

from geo_core import s2_ingest
from geo_core.s2_ingest import _widen_to_full_year, download_tile, search_sentinel2


def _item(item_id, cloud, dt=None):
    return SimpleNamespace(
        id=item_id, datetime=dt,
        properties={"eo:cloud_cover": cloud}, assets={})


class _FakeSearch:
    def __init__(self, items):
        self._items = items

    def items(self):
        return iter(self._items)


class _FakeClient:
    """Returns a fixed sequence of item lists, one per call to `search`, so a
    test can script exactly what each successive cloud/date-window attempt
    finds without needing a real STAC endpoint."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        response = self._responses.pop(0) if self._responses else []
        return _FakeSearch(response)


def test_widen_to_full_year_spans_the_calendar_year_of_a_short_window():
    assert _widen_to_full_year("2023-06-01/2023-12-31") == "2023-01-01/2023-12-31"


def test_widen_to_full_year_spans_multiple_years_when_the_window_already_does():
    assert _widen_to_full_year("2025-06-01/2026-06-30") == "2025-01-01/2026-12-31"


def test_widen_to_full_year_returns_none_when_already_a_full_year():
    """No point re-issuing an identical search -- a window that already IS a
    full calendar year has nothing left to widen to."""
    assert _widen_to_full_year("2023-01-01/2023-12-31") is None


def test_search_returns_the_first_attempt_without_any_fallback():
    """A site whose planned window already succeeds must never trigger
    either fallback -- only one search call is made."""
    client = _FakeClient([[_item("a", 5)]])
    best = search_sentinel2(client, 0.0, 100.0, "2023-06-01/2023-12-31", 15)
    assert best.id == "a"
    assert len(client.calls) == 1


def test_search_falls_back_to_thirty_percent_cloud_before_widening_the_window():
    client = _FakeClient([[], [_item("b", 25)]])
    best = search_sentinel2(client, 0.0, 100.0, "2023-06-01/2023-12-31", 15)
    assert best.id == "b"
    assert len(client.calls) == 2
    assert client.calls[1]["datetime"] == "2023-06-01/2023-12-31"
    assert client.calls[1]["query"] == {"eo:cloud_cover": {"lt": 30}}


def test_search_widens_the_date_window_only_after_both_cloud_attempts_find_nothing():
    """Reproduces the Kotawaringin case: nothing in the planned half-year at
    either cloud threshold, but a scene exists in the surrounding full year."""
    client = _FakeClient([[], [], [_item("c", 23)]])
    best = search_sentinel2(client, -2.65, 111.6667, "2023-06-01/2023-12-31", 15)
    assert best.id == "c"
    assert len(client.calls) == 3
    assert client.calls[2]["datetime"] == "2023-01-01/2023-12-31"
    assert client.calls[2]["query"] == {"eo:cloud_cover": {"lt": 30}}


def test_search_returns_none_when_even_the_widened_window_finds_nothing():
    client = _FakeClient([[], [], []])
    best = search_sentinel2(client, 0.0, 100.0, "2023-06-01/2023-12-31", 15)
    assert best is None
    assert len(client.calls) == 3


def test_search_picks_the_least_cloudy_item_among_whichever_attempt_succeeded():
    client = _FakeClient([[_item("cloudy", 40), _item("clear", 12)]])
    best = search_sentinel2(client, 0.0, 100.0, "2023-06-01/2023-12-31", 50)
    assert best.id == "clear"


def test_fetch_s2_tile_accepts_the_least_cloudy_candidate_when_it_covers_the_aoi(
        tmp_path, monkeypatch):
    """The common case: the first (least-cloudy) candidate already has full
    coverage, so no retry download is needed."""
    client = _FakeClient([[_item("only", 5)]])

    import sys
    import types
    fake_module = types.ModuleType("pystac_client")
    fake_module.Client = SimpleNamespace(open=lambda url: client)
    monkeypatch.setitem(sys.modules, "pystac_client", fake_module)

    calls = []

    def fake_download_tile(item, lat, lon, output_path):
        calls.append(item.id)
        open(output_path, "wb").close()
        return output_path

    monkeypatch.setattr(s2_ingest, "download_tile", fake_download_tile)
    monkeypatch.setattr(s2_ingest, "_observed_coverage", lambda path: 0.99)

    out = str(tmp_path / "out.tif")
    result = s2_ingest.fetch_s2_tile(0.0, 100.0, "2023-06-01/2023-12-31", out)

    assert result == out
    assert os.path.exists(out)
    assert calls == ["only"]


def test_fetch_s2_tile_skips_a_low_coverage_candidate_for_a_next_one(tmp_path, monkeypatch):
    """The Taboneo Anchorage case: the least-cloudy candidate exists but its
    granule cuts through the AOI, so the next candidate (fully covering) must
    be the one actually written to output_path."""
    client = _FakeClient([[_item("edge_miss", 5), _item("full_cover", 9)]])

    import sys
    import types
    fake_module = types.ModuleType("pystac_client")
    fake_module.Client = SimpleNamespace(open=lambda url: client)
    monkeypatch.setitem(sys.modules, "pystac_client", fake_module)

    calls = []
    coverage_by_item = {"edge_miss": 0.54, "full_cover": 1.0}

    def fake_download_tile(item, lat, lon, output_path):
        calls.append(item.id)
        with open(output_path, "wb") as f:
            f.write(item.id.encode())
        return output_path

    def fake_coverage(path):
        with open(path, "rb") as f:
            item_id = f.read().decode()
        return coverage_by_item[item_id]

    monkeypatch.setattr(s2_ingest, "download_tile", fake_download_tile)
    monkeypatch.setattr(s2_ingest, "_observed_coverage", fake_coverage)

    out = str(tmp_path / "out.tif")
    result = s2_ingest.fetch_s2_tile(0.0, 100.0, "2023-06-01/2023-12-31", out)

    assert result == out
    assert calls == ["edge_miss", "full_cover"]
    with open(out, "rb") as f:
        assert f.read().decode() == "full_cover"
    # No leftover candidate files.
    assert set(os.listdir(tmp_path)) == {"out.tif"}


def test_fetch_s2_tile_falls_back_to_the_best_coverage_seen_after_max_candidates(
        tmp_path, monkeypatch):
    """Every candidate tried misses MIN_OBSERVED_COVERAGE -- the build must
    still get the best one seen (not None, not the worst), so downstream
    nodata-exclusion has as much real data as possible to work with."""
    items = [_item(f"cand{i}", i) for i in range(s2_ingest.MAX_CANDIDATES_TRIED + 2)]
    client = _FakeClient([items])

    import sys
    import types
    fake_module = types.ModuleType("pystac_client")
    fake_module.Client = SimpleNamespace(open=lambda url: client)
    monkeypatch.setitem(sys.modules, "pystac_client", fake_module)

    calls = []
    # Coverage rises with each candidate tried, but never clears the bar.
    coverage_by_item = {f"cand{i}": 0.5 + i * 0.01
                        for i in range(len(items))}

    def fake_download_tile(item, lat, lon, output_path):
        calls.append(item.id)
        with open(output_path, "wb") as f:
            f.write(item.id.encode())
        return output_path

    def fake_coverage(path):
        with open(path, "rb") as f:
            item_id = f.read().decode()
        return coverage_by_item[item_id]

    monkeypatch.setattr(s2_ingest, "download_tile", fake_download_tile)
    monkeypatch.setattr(s2_ingest, "_observed_coverage", fake_coverage)

    out = str(tmp_path / "out.tif")
    result = s2_ingest.fetch_s2_tile(0.0, 100.0, "2023-06-01/2023-12-31", out)

    assert result == out
    # Only the first MAX_CANDIDATES_TRIED are attempted, never all of them.
    assert len(calls) == s2_ingest.MAX_CANDIDATES_TRIED
    # The best (last, highest-coverage) of those tried is what gets kept.
    with open(out, "rb") as f:
        assert f.read().decode() == f"cand{s2_ingest.MAX_CANDIDATES_TRIED - 1}"
    assert set(os.listdir(tmp_path)) == {"out.tif"}


def _fake_band_source():
    class FakeSrc:
        crs = None
        transform = rasterio.transform.from_bounds(0, 0, 1, 1, 1, 1)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self, band, window=None, out_shape=None, resampling=None,
                  boundless=None, fill_value=None):
            return np.zeros(out_shape, dtype=np.int16)

    return FakeSrc()


def test_download_tile_writes_the_scenes_acquisition_date_into_the_geotiff_tags(
        tmp_path, monkeypatch):
    """The date travels with the pixels (GeoTIFF tags), not a second file,
    per the fix for the wall's missing-acquisition-date gap."""
    fake_href = "mem://fake-band"
    output_path = str(tmp_path / "out.tif")

    original_rasterio_open = rasterio.open

    def fake_rasterio_open(path, *args, **kwargs):
        if path == fake_href:
            return _fake_band_source()
        return original_rasterio_open(path, *args, **kwargs)

    monkeypatch.setattr(s2_ingest.rasterio, "open", fake_rasterio_open)

    item = SimpleNamespace(
        assets={"blue": SimpleNamespace(href=fake_href)},
        datetime=datetime(2023, 8, 15, 3, 30, tzinfo=timezone.utc))

    result = download_tile(item, lat=0.0, lon=100.0, output_path=output_path)

    assert result == output_path
    with rasterio.open(output_path) as src:
        assert src.tags().get("acquisition_date") == "2023-08-15"


def test_download_tile_omits_the_tag_when_the_item_has_no_datetime(tmp_path, monkeypatch):
    """No datetime on the STAC item means no date to write -- the tag must be
    absent, not a fabricated or empty-string placeholder."""
    fake_href = "mem://fake-band-2"
    output_path = str(tmp_path / "out2.tif")

    original_rasterio_open = rasterio.open

    def fake_rasterio_open(path, *args, **kwargs):
        if path == fake_href:
            return _fake_band_source()
        return original_rasterio_open(path, *args, **kwargs)

    monkeypatch.setattr(s2_ingest.rasterio, "open", fake_rasterio_open)

    item = SimpleNamespace(assets={"blue": SimpleNamespace(href=fake_href)}, datetime=None)

    result = download_tile(item, lat=0.0, lon=100.0, output_path=output_path)

    assert result == output_path
    with rasterio.open(output_path) as src:
        assert "acquisition_date" not in src.tags()
