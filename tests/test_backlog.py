import math

import pytest

from snc_tailbounds.model import ConstantRateService, TokenBucketArrival
from snc_tailbounds.performance_analysis import BacklogResult, backlog_bound_tb_arr_cr_serv, backlog_violation_tb_arr_cr_serv
from snc_tailbounds.utils.errors import InvalidParameterError

# r = 1, b = 2, C = 3  =>  C - r = 2
_arrival = TokenBucketArrival(rate=1., burst=2.)
_service = ConstantRateService(rate=3.)


def _violation(B: float, theta: float) -> float:
    return math.exp(-theta * (B - 2.)) / (theta * 2.)


def _bound(target_error: float, theta: float) -> float:
    return 2. - math.log(target_error * theta * 2.) / theta


def _grid(bounds: tuple, n: int = 10_000) -> list[float]:
    return [bounds[0] + (bounds[1] - bounds[0]) * i / n for i in range(n + 1)]


class TestBacklogViolationTbArrCrServ:
    def test_unconstrained_optimum(self):
        # B < b: theta* = 1 / (b - B) = 2, eps = e * (b - B) / (C - r) = e / 4
        result = backlog_violation_tb_arr_cr_serv(1.5, _arrival, _service, (0.1, 10.))

        assert isinstance(result, BacklogResult)
        assert result.result == pytest.approx(math.e / 4)
        assert result.optimal_parameters["theta"] == pytest.approx(2.)
        assert result.message == ""

    def test_optimum_clipped_to_upper_bound(self):
        # theta* = 2 lies above the interval: theta = 1, eps = exp(0.5) / 2
        result = backlog_violation_tb_arr_cr_serv(1.5, _arrival, _service, (0.1, 1.))

        assert result.result == pytest.approx(math.exp(0.5) / 2)
        assert result.optimal_parameters == {"theta": 1.}

    def test_optimum_clipped_to_lower_bound(self):
        # theta* = 2 lies below the interval: theta = 3, eps = exp(1.5) / 6
        result = backlog_violation_tb_arr_cr_serv(1.5, _arrival, _service, (3., 10.))

        assert result.result == pytest.approx(math.exp(1.5) / 6)
        assert result.optimal_parameters == {"theta": 3.}

    def test_bound_above_burst_uses_upper_theta(self):
        # B > b: the error decreases in theta, so theta = upper bound
        result = backlog_violation_tb_arr_cr_serv(5., _arrival, _service, (0.1, 10.))

        assert result.result == pytest.approx(math.exp(-30.) / 20., rel=1e-9, abs=0.)
        assert result.optimal_parameters == {"theta": 10.}

    def test_bound_equal_to_burst_uses_upper_theta(self):
        # B = b: eps = 1 / (theta * (C - r)) decreases in theta, so theta = upper bound
        result = backlog_violation_tb_arr_cr_serv(2., _arrival, _service, (0.1, 10.))

        assert result.result == pytest.approx(1. / 20.)
        assert result.optimal_parameters == {"theta": 10.}

    @pytest.mark.parametrize("B", [1.5, 1.8, 3., 6.])
    def test_not_worse_than_grid_search(self, B: float):
        bounds = (0.1, 10.)
        result = backlog_violation_tb_arr_cr_serv(B, _arrival, _service, bounds)

        assert result.result == pytest.approx(min(_violation(B, theta) for theta in _grid(bounds)), rel=1e-4, abs=0.)

    def test_trivial_result(self):
        # theta* = 1 / 2, eps = e * 2 / 2 = e > 1
        result = backlog_violation_tb_arr_cr_serv(0., _arrival, _service, (0.1, 10.))

        assert result.result == 1.
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    def test_negative_bound_raises(self):
        with pytest.raises(InvalidParameterError):
            backlog_violation_tb_arr_cr_serv(-1., _arrival, _service, (0.1, 10.))

    def test_positive_latency_raises(self):
        with pytest.raises(NotImplementedError):
            backlog_violation_tb_arr_cr_serv(1., _arrival, ConstantRateService(rate=3., latency=1), (0.1, 10.))

    def test_unstable_system_raises(self):
        with pytest.raises(InvalidParameterError):
            backlog_violation_tb_arr_cr_serv(1., _arrival, ConstantRateService(rate=1.), (0.1, 10.))


class TestBacklogBoundTbArrCrServ:
    def test_unconstrained_optimum(self):
        # theta* = e / (eps * (C - r)), B = b - eps * (C - r) / e
        target_error = 0.1

        result = backlog_bound_tb_arr_cr_serv(target_error, _arrival, _service, (0.1, 1e10))

        assert isinstance(result, BacklogResult)
        assert result.result == pytest.approx(2. - 0.2 / math.e)
        assert result.optimal_parameters["theta"] == pytest.approx(math.e / 0.2)
        assert result.message == ""

    def test_optimum_clipped(self):
        # theta = 1: B = b - ln(eps * (C - r))
        result = backlog_bound_tb_arr_cr_serv(0.1, _arrival, _service, (0.1, 1.))

        assert result.result == pytest.approx(2. - math.log(0.2))
        assert result.optimal_parameters == {"theta": 1.}

    @pytest.mark.parametrize("target_error", [1e-6, 0.1, 0.5])
    def test_not_worse_than_grid_search(self, target_error: float):
        bounds = (0.1, 20.)
        result = backlog_bound_tb_arr_cr_serv(target_error, _arrival, _service, bounds)

        assert result.result == pytest.approx(min(_bound(target_error, theta) for theta in _grid(bounds)), rel=1e-4)

    def test_negative_value_clamped_to_zero(self):
        # b = 0, eps * (C - r) = 1: theta* = e, B = -1 / e < 0
        result = backlog_bound_tb_arr_cr_serv(0.5, TokenBucketArrival(rate=1., burst=0.), _service, (0.1, 10.))

        assert result.result == 0.
        assert result.optimal_parameters["theta"] == pytest.approx(math.e)

    @pytest.mark.parametrize("theta_bounds", [(0.1, 1.), (0.1, 10.), (3., 10.)])
    def test_consistent_with_violation(self, theta_bounds: tuple):
        target_error = 0.3

        bound = backlog_bound_tb_arr_cr_serv(target_error, _arrival, _service, theta_bounds)
        violation = backlog_violation_tb_arr_cr_serv(bound.result, _arrival, _service, theta_bounds)

        assert violation.result <= target_error + 1e-12

    def test_zero_error(self):
        result = backlog_bound_tb_arr_cr_serv(0., _arrival, _service, (0.1, 10.))

        assert result.result == math.inf
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    @pytest.mark.parametrize("target_error", [1., 1.5])
    def test_trivial_result_error_at_least_one(self, target_error):
        result = backlog_bound_tb_arr_cr_serv(target_error, _arrival, _service, (0.1, 10.))

        assert result.result == 0.
        assert result.optimal_parameters == {"theta": None}
        assert result.message != ""

    def test_negative_error_raises(self):
        with pytest.raises(InvalidParameterError):
            backlog_bound_tb_arr_cr_serv(-0.1, _arrival, _service, (0.1, 10.))

    def test_positive_latency_raises(self):
        with pytest.raises(NotImplementedError):
            backlog_bound_tb_arr_cr_serv(0.1, _arrival, ConstantRateService(rate=3., latency=1), (0.1, 10.))

    def test_unstable_system_raises(self):
        with pytest.raises(InvalidParameterError):
            backlog_bound_tb_arr_cr_serv(0.1, _arrival, ConstantRateService(rate=1.), (0.1, 10.))
