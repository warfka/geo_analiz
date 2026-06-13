import numpy as np

from geo_analiz.features.indices import append_default_indices, classify_index_baseline


def test_append_default_indices_adds_five_channels():
    stack = np.ones((9, 4, 4), dtype=np.float32)
    out, names = append_default_indices(stack)
    assert out.shape == (14, 4, 4)
    assert names[-5:] == ["NDSI", "NDWI", "MNDWI", "RED_SWIR", "NIR_SWIR"]


def test_index_baseline_returns_class_map():
    stack = np.zeros((9, 4, 4), dtype=np.float32)
    stack[1] = 0.8
    stack[4] = 0.1
    classes = classify_index_baseline(stack)
    assert classes.shape == (4, 4)
    assert classes.dtype == np.uint8

