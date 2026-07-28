import numpy as np
import pytest

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, LULC_CLASSES, class_shares, classes_present,
)


def test_classes_present_returns_only_ids_actually_in_the_array():
    lulc = np.array([[1, 1, 7], [8, 8, 8]])
    assert classes_present(lulc) == [1, 7, 8]


def test_classes_present_is_sorted():
    lulc = np.array([[8, 1], [5, 2]])
    assert classes_present(lulc) == sorted(classes_present(lulc))
    assert classes_present(lulc) == [1, 2, 5, 8]


def test_classes_present_drops_no_data_when_a_real_class_is_also_present():
    """0 (No Data) is a data-availability marker, not a land-cover type -- it
    would be noise in a legend that also lists real classes."""
    lulc = np.array([[0, 0], [2, 2]])
    assert classes_present(lulc) == [2]


def test_classes_present_keeps_no_data_when_it_is_the_only_class():
    """A scene that is entirely unclassified must not silently return an
    empty legend."""
    lulc = np.zeros((2, 2), dtype=np.int64)
    assert classes_present(lulc) == [0]


def test_classes_present_ignores_ids_outside_the_known_scheme():
    """A stray out-of-range value (e.g. a decode error) must not crash the
    legend or fabricate an unknown class row."""
    lulc = np.array([[1, 99], [2, -1]])
    assert classes_present(lulc) == [1, 2]


def test_classes_present_covers_every_known_class_id():
    lulc = np.array(sorted(LULC_CLASSES)).reshape(-1, 1)
    assert classes_present(lulc) == sorted(set(LULC_CLASSES) - {0})


def test_class_9_counts_toward_the_disturbance_proxy():
    """All twelve registry sites are equatorial lowland Indonesia, where
    TerraMind's class 9 ("Snow/Ice" in its own vocabulary) cannot be real
    snow. On the real classified rasters it falls on pit floors and spoil
    heaps, so it must count as disturbed footprint, not be excluded from it."""
    assert 9 in DISTURBANCE_CLASSES


def test_class_9_display_name_no_longer_says_snow():
    assert "snow" not in LULC_CLASSES[9].lower()
    assert "ice" not in LULC_CLASSES[9].lower()


def test_class_shares_sums_to_one_over_the_present_classes():
    lulc = np.array([[1, 1, 7], [8, 8, 8]])  # 2 water, 1 built, 3 bare of 6
    shares = class_shares(lulc)
    assert set(shares) == {1, 7, 8}
    assert shares[1] == pytest.approx(2 / 6)
    assert shares[7] == pytest.approx(1 / 6)
    assert shares[8] == pytest.approx(3 / 6)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_class_shares_excludes_no_data_from_the_denominator():
    """A No Data pixel must not dilute a real class's share -- the two
    class-2 pixels here are the entire classified scene, not half of a
    4-pixel one."""
    lulc = np.array([[0, 0], [2, 2]])
    shares = class_shares(lulc)
    assert set(shares) == {2}
    assert shares[2] == pytest.approx(1.0)


def test_class_shares_keeps_no_data_when_it_is_the_only_class():
    lulc = np.zeros((2, 2), dtype=np.int64)
    assert class_shares(lulc) == {0: 1.0}


def test_class_shares_matches_classes_present_keys():
    lulc = np.array([[1, 99], [2, -1]])  # stray out-of-scheme values too
    assert set(class_shares(lulc)) == set(classes_present(lulc))
