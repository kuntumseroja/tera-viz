import numpy as np

from dsi_command_center.core.lulc import LULC_CLASSES, classes_present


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
