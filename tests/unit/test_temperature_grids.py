"""Fine, medium and coarse temperature grids, and carrying values between them."""

from __future__ import annotations

import numpy as np
import pytest

from rpfr_visualizer.io.temperature_grids import (
    ANCHOR_TEMPERATURES,
    check_level,
    expand_to_grid,
    grid_columns,
    grid_temperatures,
    is_subgrid,
)

#: The schema 2.6 grid: 10-500 K every 10 K, 525-1000 K every 25 K, and the
#: two chemistry temperatures.
V26 = tuple(
    [float(t) for t in range(10, 501, 10)]
    + [float(t) for t in range(525, 1001, 25)]
    + [273.15, 298.15]
)


def test_levels_on_the_v26_grid():
    assert len(V26) == 72
    fine, medium, coarse = (grid_temperatures(V26, lv) for lv in ("fine", "medium", "coarse"))
    assert fine == V26
    assert (len(medium), len(coarse)) == (29, 16)
    for level in (medium, coarse):
        assert {10.0, 1000.0, *ANCHOR_TEMPERATURES} <= set(level)
        assert is_subgrid(level, V26)


def test_coarse_spacing_is_even_in_ln_t():
    """Ratio spacing keeps the low end, where RPFR moves fastest, well sampled."""
    coarse = np.array(sorted(grid_temperatures(V26, "coarse")))
    ratios = np.log(coarse[1:] / coarse[:-1])
    plain = [r for t, r in zip(coarse[1:], ratios, strict=True) if t not in ANCHOR_TEMPERATURES]
    assert min(plain) >= 0.25 / 2 - 1e-9
    assert {10.0, 20.0, 30.0, 40.0} <= set(coarse)


def test_columns_keep_the_stored_order():
    """Indices into the file's own order, so they can index RPFR arrays directly."""
    cols = grid_columns(V26, "coarse")
    assert list(cols) == sorted(cols)
    assert tuple(V26[i] for i in cols) == grid_temperatures(V26, "coarse")


def test_an_unknown_level_is_refused():
    assert check_level(" Coarse ") == "coarse"
    with pytest.raises(ValueError, match="fine, medium, coarse"):
        check_level("extra-fine")


def test_expansion_is_exact_at_source_points_and_close_between():
    """A smooth curve in 1/T is recovered to within half a percent from 16 of 72 points.

    (Real RPFR does far better -- see the module docstring for the measured error.)
    """
    temps = np.array(V26)
    y = np.stack([3e6 / temps**2 + 4e3 / temps, 1e6 / temps**2])  # (2 sites, 72)
    cols = grid_columns(V26, "coarse")
    source = temps[cols]
    out = expand_to_grid(y[:, cols], source, temps)
    np.testing.assert_array_equal(out[:, cols], y[:, cols])
    rel = np.abs(out - y) / np.abs(y)
    assert rel.max() < 5e-3


def test_expansion_works_in_any_order_and_leaves_the_outside_blank():
    source = (300.0, 100.0, 200.0)
    values = np.array([[3.0, 1.0, 2.0]])
    out = expand_to_grid(values, source, (100.0, 150.0, 300.0, 50.0))
    assert out[0, 0] == 1.0 and out[0, 2] == 3.0
    assert 1.0 < out[0, 1] < 2.0
    assert np.isnan(out[0, 3])


def test_nan_rows_stay_nan():
    out = expand_to_grid(np.full((1, 3), np.nan), (100.0, 200.0, 300.0), (150.0,))
    assert np.isnan(out).all()
