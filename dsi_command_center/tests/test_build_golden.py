import json
import os

import pytest

from dsi_command_center.core.registry import load_registry
from dsi_command_center.pipeline import build, build_scenes, synthetic

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_DIR = os.path.join(PACKAGE_ROOT, "registry")
COMMITTED_WALL_JSON = os.path.join(PACKAGE_ROOT, "wall", "data", "wall.json")
BUILT_AT = "2026-07-27T06:00:00+07:00"


def _run(tmp_path, **overrides):
    kwargs = dict(registry_dir=REGISTRY_DIR, data_dir=str(tmp_path / "data"),
                  out_dir=str(tmp_path / "out"), built_at=BUILT_AT, synthetic=True)
    kwargs.update(overrides)
    return build.run(**kwargs)


def test_synthetic_arrays_are_deterministic_for_a_given_site():
    first = synthetic.synthetic_site_arrays("kideco_paser")
    second = synthetic.synthetic_site_arrays("kideco_paser")
    assert (first["lulc_t1"] == second["lulc_t1"]).all()
    assert (first["s2_t0"] == second["s2_t0"]).all()


def test_synthetic_arrays_differ_between_sites():
    assert not (synthetic.synthetic_site_arrays("kideco_paser")["lulc_t1"]
                == synthetic.synthetic_site_arrays("adaro_tabalong")["lulc_t1"]).all()


def test_synthetic_build_writes_a_valid_wall_json(tmp_path):
    payload = _run(tmp_path)
    build_scenes.validate(payload)

    wall_json = tmp_path / "out" / "wall.json"
    assert wall_json.exists()
    with open(wall_json) as fh:
        assert json.load(fh) == payload


def test_synthetic_build_writes_tiles_for_every_site(tmp_path):
    _run(tmp_path)
    tiles = os.listdir(tmp_path / "out" / "tiles")
    registry = load_registry(REGISTRY_DIR)
    for asset_id in registry.assets:
        assert any(name.startswith(asset_id) for name in tiles), f"no tile for {asset_id}"


def test_every_tile_path_in_the_payload_resolves_to_a_real_file(tmp_path):
    """A null img renders a caveat; a dangling img renders a broken image."""
    payload = _run(tmp_path)
    for scene in payload["scenes"]:
        for tile in scene["tiles"]:
            if tile["img"] is not None:
                assert (tmp_path / "out" / tile["img"]).exists(), tile["img"]


def test_the_build_is_reproducible(tmp_path):
    """Same registry, same built_at, same synthetic seed -> byte-identical output."""
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_headline_total_is_positive_and_ordered(tmp_path):
    low, high = _run(tmp_path)["headline"]["total_var_usd"]
    assert 0 < low < high


def test_all_twelve_sites_reach_the_payload(tmp_path):
    payload = _run(tmp_path)
    site_ids = {tile["site_id"] for scene in payload["scenes"] for tile in scene["tiles"]}
    assert set(load_registry(REGISTRY_DIR).assets) == site_ids


def test_every_registry_scenario_ships_as_a_variant(tmp_path):
    payload = _run(tmp_path)
    registry = load_registry(REGISTRY_DIR)

    assert {v["scenario_id"] for v in payload["variants"]} == set(registry.scenarios)
    assert payload["active_scenario"] is None


def test_a_scenario_variant_raises_the_headline_above_baseline(tmp_path):
    """If activating a flood does not move the number, the wall shows nothing."""
    payload = _run(tmp_path)
    baseline_high = payload["headline"]["total_var_usd"][1]

    assert any(v["headline"]["total_var_usd"][1] > baseline_high
               for v in payload["variants"]), \
        "no scenario escalated the headline above baseline"


def test_every_scenario_variant_raises_the_headline_above_baseline(tmp_path):
    """A presenter can press any of the three scenario keys during a demo, so
    it is not enough for one of them to move the number -- barito_flood,
    riau_haze, and sulawesi_seismic must each individually escalate the
    headline above baseline. Before the baseline hazard bands were softened
    to 'medium', every corridor a scenario could reach already sat at the
    hazard layer's maximum band, so activating any scenario moved nothing."""
    payload = _run(tmp_path)
    baseline_high = payload["headline"]["total_var_usd"][1]
    by_id = {v["scenario_id"]: v for v in payload["variants"]}

    assert set(by_id) == {"barito_flood", "riau_haze", "sulawesi_seismic"}
    for scenario_id, variant in by_id.items():
        assert variant["headline"]["total_var_usd"][1] > baseline_high, (
            f"{scenario_id} did not escalate the headline above baseline")


def test_variant_scenes_reference_the_same_tiles_as_the_baseline(tmp_path):
    """Variants re-score; they must not re-render or drop imagery."""
    payload = _run(tmp_path)
    baseline_imgs = {t["img"] for s in payload["scenes"] for t in s["tiles"]}
    for variant in payload["variants"]:
        variant_imgs = {t["img"] for s in variant["scenes"] for t in s["tiles"]}
        assert variant_imgs == baseline_imgs


def test_rebuild_matches_the_committed_wall_json(tmp_path):
    """test_the_build_is_reproducible only proves two fresh builds agree with
    each other -- it never checks either one against wall/data/wall.json, the
    file the deployed wall actually serves. Change a weight, a component, or
    the synthetic seed and that test stays green while the shipped artifact
    silently stops matching the code that produced it. This test closes that
    gap by rebuilding with the committed build's own --built-at and diffing
    the result against the committed file."""
    rebuilt = _run(tmp_path)
    with open(COMMITTED_WALL_JSON) as fh:
        committed = json.load(fh)

    assert rebuilt == committed, (
        "the rebuilt payload no longer matches the committed "
        f"{COMMITTED_WALL_JSON}. If this change to the scorer, registry, or "
        "synthetic data is intentional, regenerate and commit the artifact:\n"
        "  venv/bin/python -m dsi_command_center.pipeline.build --synthetic "
        f'--built-at "{BUILT_AT}"'
    )


def test_cli_runs_end_to_end_in_synthetic_mode(tmp_path):
    exit_code = build.main([
        "--registry-dir", REGISTRY_DIR,
        "--data-dir", str(tmp_path / "data"),
        "--out-dir", str(tmp_path / "out"),
        "--built-at", BUILT_AT,
        "--synthetic",
    ])
    assert exit_code == 0
    assert (tmp_path / "out" / "wall.json").exists()
