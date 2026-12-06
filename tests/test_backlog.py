import pytest

from snc_tailbounds.model import ConstantRateService, TokenBucketArrival
from snc_tailbounds.performance_analysis import BacklogResult, backlog_bound_tb_arr_cr_serv, backlog_violation_tb_arr_cr_serv


class TestBacklogViolationTbArrCrServ:
    _arrival = TokenBucketArrival(rate=1., burst=2.)
    _service = ConstantRateService(rate=3., latency=2)
    _delta_bounds = (0.5, 1.)

    def test_non_trivial_result(self):
        # (delta + rate) * latency = (0.5 + 1) * 2 = 3 <= 10 - 2 = B - burst
        backlog_bound = 10.

        result = backlog_violation_tb_arr_cr_serv(backlog_bound, self._arrival, self._service, self._delta_bounds)

        assert isinstance(result, BacklogResult)
        assert result.result == 0.
        assert result.optimal_parameters == {"delta": 0.5}
        assert result.message == ""

    def test_non_trivial_result_at_boundary(self):
        # smallest bound that is never violated: burst + (rate + delta) * latency = 2 + 1.5 * 2 = 5
        backlog_bound = 5.

        result = backlog_violation_tb_arr_cr_serv(backlog_bound, self._arrival, self._service, self._delta_bounds)

        assert result.result == 0.
        assert result.optimal_parameters == {"delta": 0.5}

    def test_trivial_result_bound_smaller_than_burst(self):
        # target bound below the arrival burst: the probability is bounded only by 1
        backlog_bound = 1.

        result = backlog_violation_tb_arr_cr_serv(backlog_bound, self._arrival, self._service, self._delta_bounds)

        assert result.result == 1.
        assert result.optimal_parameters == {"delta": None}
        assert result.message != ""

    def test_trivial_result_bound_smaller_than_latency_backlog(self):
        # burst <= B, but the backlog accumulated during latency exceeds B: 2 + 1.5 * 2 = 5 > 4
        backlog_bound = 4.

        result = backlog_violation_tb_arr_cr_serv(backlog_bound, self._arrival, self._service, self._delta_bounds)

        assert result.result == 1.
        assert result.optimal_parameters == {"delta": None}
        assert result.message != ""


class TestBacklogBoundTbArrCrServ:
    _arrival = TokenBucketArrival(rate=1., burst=2.)
    _service = ConstantRateService(rate=3., latency=2)
    _delta_bounds = (0.5, 1.)

    def test_non_trivial_result(self):
        # burst + (rate + delta) * latency = 2 + (1 + 0.5) * 2
        target_error = 0.1

        result = backlog_bound_tb_arr_cr_serv(target_error, self._arrival, self._service, self._delta_bounds)

        assert isinstance(result, BacklogResult)
        assert result.result == pytest.approx(5.)
        assert result.optimal_parameters == {"delta": 0.5}
        assert result.message == ""

    def test_non_trivial_result_zero_error(self):
        target_error = 0.

        result = backlog_bound_tb_arr_cr_serv(target_error, self._arrival, self._service, self._delta_bounds)

        assert result.result == pytest.approx(5.)
        assert result.optimal_parameters == {"delta": 0.5}

    @pytest.mark.parametrize("target_error", [1., 1.5])
    def test_trivial_result_error_at_least_one(self, target_error):
        # a violation probability >= 1 holds for any bound, so the trivial bound 0 is returned
        result = backlog_bound_tb_arr_cr_serv(target_error, self._arrival, self._service, self._delta_bounds)

        assert result.result == 0.
        assert result.optimal_parameters == {"delta": None}
        assert result.message != ""
