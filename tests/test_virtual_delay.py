import math

import pytest

from snc_tailbounds.model import ConstantRateService, TokenBucketArrival
from snc_tailbounds.performance_analysis import (
    VirtualDelayResult,
    virtual_delay_bound_tb_arr_cr_serv,
    virtual_delay_violation_tb_arr_cr_serv,
)
from snc_tailbounds.utils.errors import InvalidParameterError

# r = 1, b = 2, C = 3  =>  C - r = 2, b / C = 2 / 3
_arrival = TokenBucketArrival(rate=1., burst=2.)
_service = ConstantRateService(rate=3.)


def _violation(D: float, theta: float) -> float:
    return math.exp(-theta * (3. * D - 2.)) / (theta * 2.)


def _bound(target_error: float, theta: float) -> float:
    return (2. - math.log(target_error * theta * 2.) / theta) / 3.


def _grid(bounds: tuple, n: int = 10_000) -> list[float]:
    return [bounds[0] + (bounds[1] - bounds[0]) * i / n for i in range(n + 1)]


class TestVirtualDelayViolationTbArrCrServ:
    def test_unconstrained_optimum(self):
        # D < b / C: theta* = 1 / (b - C * D) = 2, eps = e * (b - C * D) / (C - r) = e / 4
        result = virtual_delay_violation_tb_arr_cr_serv(0.5, _arrival, _service, (0.1, 10.))

        assert isinstance(result, VirtualDelayResult)
        assert result.result == pytest.approx(math.e / 4)
        assert result.optimal_parameters["theta"] == pytest.approx(2.)
        assert result.message == ""

    def test_optimum_clipped_to_upper_bound(self):
        # theta* = 2 lies above the interval: theta = 1, eps = exp(0.5) / 2
        result = virtual_delay_violation_tb_arr_cr_serv(0.5, _arrival, _service, (0.1, 1.))

        assert result.result == pytest.approx(math.exp(0.5) / 2)
        assert result.optimal_parameters == {"theta": 1.}

    def test_optimum_clipped_to_lower_bound(self):
        # theta* = 2 lies below the interval: theta = 3, eps = exp(1.5) / 6
        result = virtual_delay_violation_tb_arr_cr_serv(0.5, _arrival, _service, (3., 10.))

        assert result.result == pytest.approx(math.exp(1.5) / 6)
        assert result.optimal_parameters == {"theta": 3.}

    def test_bound_above_burst_delay_uses_upper_theta(self):
        # D > b / C: the error decreases in theta, so theta = upper bound; eps = exp(-10 * (6 - 2)) / 20
        result = virtual_delay_violation_tb_arr_cr_serv(2., _arrival, _service, (0.1, 10.))

        assert result.result == pytest.approx(math.exp(-40.) / 20., rel=1e-9, abs=0.)
        assert result.optimal_parameters == {"theta": 10.}

    @pytest.mark.parametrize("D", [0.5, 0.6, 1., 2.])
    def test_not_worse_than_grid_search(self, D: float):
        bounds = (0.1, 10.)
        result = virtual_delay_violation_tb_arr_cr_serv(D, _arrival, _service, bounds)

        assert result.result == pytest.approx(min(_violation(D, theta) for theta in _grid(bounds)), rel=1e-4, abs=0.)

    def test_trivial_result(self):
        # theta* = 1 / 2, eps = e * 2 / 2 = e > 1
        result = virtual_delay_violation_tb_arr_cr_serv(0., _arrival, _service, (0.1, 10.))

        assert result.result == 1.
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    def test_negative_bound_raises(self):
        with pytest.raises(InvalidParameterError, match="virtual delay"):
            virtual_delay_violation_tb_arr_cr_serv(-1., _arrival, _service, (0.1, 10.))

    def test_positive_latency_raises(self):
        with pytest.raises(NotImplementedError):
            virtual_delay_violation_tb_arr_cr_serv(1., _arrival, ConstantRateService(rate=3., latency=1), (0.1, 10.))

    def test_unstable_system_raises(self):
        with pytest.raises(InvalidParameterError):
            virtual_delay_violation_tb_arr_cr_serv(1., _arrival, ConstantRateService(rate=1.), (0.1, 10.))


class TestVirtualDelayBoundTbArrCrServ:
    def test_unconstrained_optimum(self):
        # theta* = e / (eps * (C - r)), D = (b - eps * (C - r) / e) / C
        result = virtual_delay_bound_tb_arr_cr_serv(0.1, _arrival, _service, (0.1, 1e10))

        assert isinstance(result, VirtualDelayResult)
        assert result.result == pytest.approx((2. - 0.2 / math.e) / 3.)
        assert result.optimal_parameters["theta"] == pytest.approx(math.e / 0.2)
        assert result.message == ""

    def test_optimum_clipped(self):
        # theta = 1: D = (b - ln(eps * (C - r))) / C
        result = virtual_delay_bound_tb_arr_cr_serv(0.1, _arrival, _service, (0.1, 1.))

        assert result.result == pytest.approx((2. - math.log(0.2)) / 3.)
        assert result.optimal_parameters == {"theta": 1.}

    @pytest.mark.parametrize("target_error", [1e-6, 0.1, 0.5])
    def test_not_worse_than_grid_search(self, target_error: float):
        bounds = (0.1, 20.)
        result = virtual_delay_bound_tb_arr_cr_serv(target_error, _arrival, _service, bounds)

        assert result.result == pytest.approx(min(_bound(target_error, theta) for theta in _grid(bounds)), rel=1e-4)

    @pytest.mark.parametrize("theta_bounds", [(0.1, 1.), (0.1, 10.), (3., 10.)])
    def test_consistent_with_violation(self, theta_bounds: tuple):
        target_error = 0.3

        bound = virtual_delay_bound_tb_arr_cr_serv(target_error, _arrival, _service, theta_bounds)
        violation = virtual_delay_violation_tb_arr_cr_serv(bound.result, _arrival, _service, theta_bounds)

        assert violation.result <= target_error + 1e-12

    def test_zero_error(self):
        result = virtual_delay_bound_tb_arr_cr_serv(0., _arrival, _service, (0.1, 10.))

        assert result.result == math.inf
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    @pytest.mark.parametrize("target_error", [1., 1.5])
    def test_trivial_result_error_at_least_one(self, target_error: float):
        result = virtual_delay_bound_tb_arr_cr_serv(target_error, _arrival, _service, (0.1, 10.))

        assert result.result == 0.
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    def test_negative_error_raises(self):
        with pytest.raises(InvalidParameterError):
            virtual_delay_bound_tb_arr_cr_serv(-0.1, _arrival, _service, (0.1, 10.))

    def test_positive_latency_raises(self):
        with pytest.raises(NotImplementedError):
            virtual_delay_bound_tb_arr_cr_serv(0.1, _arrival, ConstantRateService(rate=3., latency=1), (0.1, 10.))

    def test_unstable_system_raises(self):
        with pytest.raises(InvalidParameterError):
            virtual_delay_bound_tb_arr_cr_serv(0.1, _arrival, ConstantRateService(rate=1.), (0.1, 10.))
