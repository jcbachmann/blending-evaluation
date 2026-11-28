import pytest

from ..scenarios import PATTERNS, RADIUS, get_layer_end_times, get_pattern_volume, make_material_deposition


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_patterns(pattern):
    data = make_material_deposition(pattern).drops(1.0, 1.0)
    assert data["volume"].sum() == pytest.approx(get_pattern_volume(pattern))
    if pattern != "cone":
        assert len(get_layer_end_times(pattern)) == int(pattern.split("-")[1])


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_patterns_on_one_line(pattern):
    # The formula simulation needs every drop on one line along the bed
    assert (make_material_deposition(pattern).deposition.data["z"] == RADIUS).all()
