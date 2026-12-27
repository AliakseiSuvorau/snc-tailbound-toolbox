import math

from .errors import InvalidParameterError


def check_bounds(bounds: tuple, parameter_name: str) -> tuple:
    """
    Validates the search interval of an optimisation parameter.

    :param bounds: pair of finite, positive and distinct interval ends (in any order)
    :param parameter_name: name of the parameter for error messages
    :return: interval ends in ascending order
    """

    if bounds is None:
        raise InvalidParameterError(f"{parameter_name} bounds are not set")
    lower_bound, upper_bound = bounds

    if math.isnan(lower_bound) or math.isnan(upper_bound):
        raise InvalidParameterError(f"{parameter_name} bounds must not be NaN")
    if lower_bound <= 0 or upper_bound <= 0:
        raise InvalidParameterError(f"{parameter_name} bounds must be positive")
    if lower_bound == upper_bound:
        raise InvalidParameterError(f"{parameter_name} bounds must not be equal")
    if lower_bound > upper_bound:
        lower_bound, upper_bound = upper_bound, lower_bound
    if math.isinf(upper_bound):
        raise InvalidParameterError(f"{parameter_name} upper bound must be finite")

    return lower_bound, upper_bound
