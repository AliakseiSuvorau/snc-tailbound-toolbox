import math

from ..model.arrivals import TokenBucketArrival
from ..model.services import ConstantRateService
from ..utils.checks import check_bounds
from ..utils.errors import InvalidParameterError
from ..utils.helpers import check_tb_arr_cr_serv, clip_to_bounds
from .result import VirtualDelayResult


def virtual_delay_violation_tb_arr_cr_serv(D: float, arrival: TokenBucketArrival, service: ConstantRateService, theta_bounds: tuple) -> VirtualDelayResult:
    """
    Virtual delay violation probability for Token bucket arrival and zero-latency Constant rate service.

    Uses the MGF bound::

        P(d(t) > D) <= exp(-theta * (C * D - b)) / (theta * (C - r))

    and minimises it over theta in ``theta_bounds``

    :param D: desired virtual delay bound
    :param arrival: Token bucket arrival
    :param service: Constant rate service with zero latency
    :param theta_bounds: finite bounds for the Chernoff parameter theta
    :return: Minimal violation probability with argmin parameters
    """

    check_tb_arr_cr_serv(arrival, service)
    theta_bounds = check_bounds(theta_bounds, "theta")

    if D < 0:
        raise InvalidParameterError("virtual delay bound must be non-negative")

    # data served within D in excess of the burst: C * D - b
    excess = service.rate * D - arrival.burst
    theta = clip_to_bounds(1. / -excess, theta_bounds) if excess < 0 else theta_bounds[1]

    log_error = -theta * excess - math.log(theta * (service.rate - arrival.rate))
    if log_error >= 0:
        return VirtualDelayResult(
            result=1.,
            optimal_parameters={"theta": None},
            message="Given bound is always violated",
        )
    return VirtualDelayResult(
        result=math.exp(log_error),
        optimal_parameters={"theta": theta},
    )


def virtual_delay_bound_tb_arr_cr_serv(target_error: float, arrival: TokenBucketArrival, service: ConstantRateService, theta_bounds: tuple) -> VirtualDelayResult:
    """
    Virtual delay bound for Token bucket arrival and zero-latency Constant rate service.

    Inverts the MGF bound for the error ``eps``::

        D(theta) = (b - ln(eps * theta * (C - r)) / theta) / C

    and minimises it over theta in ``theta_bounds``.

    :param target_error: desired violation probability
    :param arrival: Token bucket arrival
    :param service: Constant rate service with zero latency
    :param theta_bounds: finite bounds for the Chernoff parameter theta
    :return: Minimal virtual delay bound with argmin parameters
    """

    check_tb_arr_cr_serv(arrival, service)
    theta_bounds = check_bounds(theta_bounds, "theta")

    if target_error < 0:
        raise InvalidParameterError("error must be non-negative")

    if target_error >= 1:
        return VirtualDelayResult(
            result=0.,
            optimal_parameters={"theta": None},
            message="Violation error is greater than or equal to 1: a trivial bound",
        )
    if target_error == 0:
        return VirtualDelayResult(
            result=math.inf,
            optimal_parameters={"theta": None},
            message="Zero violation error cannot be achieved",
        )

    theta = clip_to_bounds(math.e / (target_error * (service.rate - arrival.rate)), theta_bounds)

    return VirtualDelayResult(
        result=max(0., (arrival.burst - math.log(target_error * theta * (service.rate - arrival.rate)) / theta) / service.rate),
        optimal_parameters={"theta": theta},
    )
