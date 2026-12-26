import math
import warnings

from ..model.arrivals import TokenBucketArrival
from ..model.services import ConstantRateService
from ..utils.errors import InvalidParameterError
from .result import BacklogResult


def _check_interval_bounds(bounds: tuple, parameter_name: str, stability_condition_upper_bound: float | None = None):
    if bounds is None:
        raise InvalidParameterError(f"{parameter_name} bounds are not set")
    lower_bound, upper_bound = bounds

    if lower_bound <= 0 or upper_bound <= 0:
        raise InvalidParameterError(f"{parameter_name} bounds must be positive")
    if lower_bound == upper_bound:
        raise InvalidParameterError(f"{parameter_name} bounds must not be equal")
    if lower_bound > upper_bound:
        lower_bound, upper_bound = upper_bound, lower_bound
    if math.isinf(upper_bound):
        raise InvalidParameterError(f"{parameter_name} upper bound must be finite")

    if stability_condition_upper_bound is not None and upper_bound > stability_condition_upper_bound:
        warnings.warn(f"Upper bound for {parameter_name} ({upper_bound}) violates the stability condition; "
                      f"clamping it to {stability_condition_upper_bound}.")
        upper_bound = stability_condition_upper_bound
        if lower_bound > upper_bound:
            raise InvalidParameterError(f"{parameter_name} interval is empty under the stability condition")

    return lower_bound, upper_bound

def _check_tb_arr_cr_serv(arrival: TokenBucketArrival, service: ConstantRateService):
    if arrival.rho() >= service.rate:
        raise InvalidParameterError("stability condition does not hold: service rate must be greater than arrival rate")
    if service.latency != 0:
        raise NotImplementedError("token bucket MGF bound is only defined for a zero-latency constant rate service")


def _clip_to_bounds(value: float, bounds: tuple) -> float:
    lower_bound, upper_bound = bounds
    return min(max(value, lower_bound), upper_bound)


def backlog_violation_tb_arr_cr_serv(B: float, arrival: TokenBucketArrival, service: ConstantRateService, theta_bounds: tuple) -> BacklogResult:
    """
    Backlog violation probability for Token bucket arrival and zero-latency Constant rate service.

    Uses the MGF bound (see mathematical documentation, Section 2.1.1)::

        P(q(t) > B) <= exp(-theta * (B - b)) / (theta * (C - r))

    and minimises it over theta in ``theta_bounds``

    :param B: desired backlog bound
    :param arrival: Token bucket arrival
    :param service: Constant rate service with zero latency
    :param theta_bounds: finite bounds for the Chernoff parameter theta
    :return: Minimal violation probability with argmin parameters
    """

    _check_tb_arr_cr_serv(arrival, service)
    theta_bounds = _check_interval_bounds(theta_bounds, "theta")

    if B < 0:
        raise InvalidParameterError("backlog bound must be non-negative")

    excess = B - arrival.sigma()
    theta = _clip_to_bounds(1. / -excess, theta_bounds) if excess < 0 else theta_bounds[1]

    log_error = -theta * excess - math.log(theta * (service.rate - arrival.rho()))
    if log_error >= 0:
        return BacklogResult(
            result=1.,
            optimal_parameters={"theta": None},
            message="Given bound is always violated",
        )
    return BacklogResult(
        result=math.exp(log_error),
        optimal_parameters={"theta": theta},
    )


def backlog_bound_tb_arr_cr_serv(target_error: float, arrival: TokenBucketArrival, service: ConstantRateService, theta_bounds: tuple) -> BacklogResult:
    """
    Backlog bound for Token bucket arrival and zero-latency Constant rate service.

    Inverts the MGF bound (see mathematical documentation, Section 2.1.1) for the error ``eps``::

        B(theta) = b - ln(eps * theta * (C - r)) / theta

    and minimises it over theta in ``theta_bounds``.

    :param target_error: desired violation probability
    :param arrival: Token bucket arrival
    :param service: Constant rate service with zero latency
    :param theta_bounds: finite bounds for the Chernoff parameter theta
    :return: Minimal backlog bound with argmin parameters
    """

    _check_tb_arr_cr_serv(arrival, service)
    theta_bounds = _check_interval_bounds(theta_bounds, "theta")

    if target_error < 0:
        raise InvalidParameterError("error must be non-negative")

    if target_error >= 1:
        return BacklogResult(
            result=0.,
            optimal_parameters={"theta": None},
            message="Violation error is greater than or equal to 1: a trivial bound",
        )
    if target_error == 0:
        return BacklogResult(
            result=math.inf,
            optimal_parameters={"theta": None},
            message="Zero violation error cannot be achieved",
        )

    theta = _clip_to_bounds(math.e / (target_error * (service.rate - arrival.rho())), theta_bounds)

    return BacklogResult(
        result=max(0., arrival.sigma() - math.log(target_error * theta * (service.rate - arrival.rho())) / theta),
        optimal_parameters={"theta": theta},
    )
