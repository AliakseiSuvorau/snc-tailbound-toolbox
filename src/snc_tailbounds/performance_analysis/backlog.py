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

    if stability_condition_upper_bound is not None and upper_bound > stability_condition_upper_bound:
        warnings.warn(f"Upper bound for {parameter_name} ({upper_bound}) violates the stability condition; "
                      f"clamping it to {stability_condition_upper_bound}.")
        upper_bound = stability_condition_upper_bound
        if lower_bound > upper_bound:
            raise InvalidParameterError(f"{parameter_name} interval is empty under the stability condition")

    return lower_bound, upper_bound

def backlog_violation_tb_arr_cr_serv(B: float, arrival: TokenBucketArrival, service: ConstantRateService, delta_bounds: tuple) -> BacklogResult:
    """
    Backlog violation probability error for Token bucket arrival and Constant rate service.

    :param B: desired backlog bound
    :param arrival: Token bucket arrival
    :param service: Constant rate service
    :param delta_bounds: slack rate bounds
    :return: Minimal error with argmin parameters
    """

    if arrival.rate >= service.rate:
        raise(InvalidParameterError("stability condition does not hold: service rate is less than arrival rate"))
    delta_lower_bound, _ = _check_interval_bounds(delta_bounds, "delta", service.rate - arrival.rate)

    if B < 0:
        raise(InvalidParameterError("backlog bound must be non-negative"))

    if (delta_lower_bound + arrival.rate) * service.latency <= B - arrival.burst:
        return BacklogResult(
            result=0.,
            optimal_parameters={"delta": delta_lower_bound}
        )
    return BacklogResult(
        result=1.,
        optimal_parameters={"delta": None},
        message="Given bound is always violated",
    )

def backlog_bound_tb_arr_cr_serv(target_error: float, arrival: TokenBucketArrival, service: ConstantRateService, delta_bounds: tuple) -> BacklogResult:
    """
    Backlog bound for Token bucket arrival and Constant rate service.

    :param target_error: desired error value
    :param arrival: Token bucket arrival
    :param service: Constant rate service
    :param delta_bounds: slack rate bounds
    :return: Minimal backlog bound with argmin parameters
    """

    if arrival.rate >= service.rate:
        raise(InvalidParameterError("stability condition does not hold: service rate is less than arrival rate"))
    delta_lower_bound, _ = _check_interval_bounds(delta_bounds, "delta", service.rate - arrival.rate)

    if target_error < 0:
        raise InvalidParameterError(f"error must be non-negative")

    if target_error >= 1:
        return BacklogResult(
            result=0.,
            optimal_parameters={"delta": None},
            message="Violation error is greater than or equal to 1: a trivial bound",
        )
    return BacklogResult(
        result=arrival.burst + (arrival.rate + delta_lower_bound) * service.latency,
        optimal_parameters={"delta": delta_lower_bound},
    )
