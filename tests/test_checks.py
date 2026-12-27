import math

import pytest

from snc_tailbounds.utils import InvalidParameterError, check_bounds


class TestCheckBounds:
    def test_valid_bounds_unchanged(self):
        assert check_bounds((0.1, 10.), "theta") == (0.1, 10.)

    def test_reversed_bounds_are_sorted(self):
        assert check_bounds((10., 0.1), "theta") == (0.1, 10.)

    @pytest.mark.parametrize("bounds", [
        None, (0., 1.), (-1., 1.), (1., 1.), (1., math.inf), (math.nan, 1.), (1., math.nan),
    ])
    def test_invalid_bounds_raise(self, bounds):
        with pytest.raises(InvalidParameterError, match="theta"):
            check_bounds(bounds, "theta")
