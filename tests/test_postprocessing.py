import numpy as np

from geo_analiz.postprocessing.islands import detect_new_islands


def test_detect_new_islands_keeps_late_land_surrounded_by_water():
    early = np.ones((16, 16), dtype=np.uint8)
    late = np.ones((16, 16), dtype=np.uint8)
    late[6:10, 6:10] = 2

    candidates = detect_new_islands(
        early,
        late,
        min_pixels=4,
        ring_radius=1,
        min_water_ring_fraction=0.8,
    )

    assert len(candidates) == 1
    assert candidates[0].pixel_count == 16


def test_detect_new_islands_rejects_existing_land():
    early = np.ones((16, 16), dtype=np.uint8)
    late = np.ones((16, 16), dtype=np.uint8)
    early[6:10, 6:10] = 2
    late[6:10, 6:10] = 2

    candidates = detect_new_islands(early, late, min_pixels=4)
    assert candidates == []

