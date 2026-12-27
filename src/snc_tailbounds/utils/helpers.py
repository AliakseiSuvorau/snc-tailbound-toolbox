from ..model.arrivals import TokenBucketArrival
from ..model.services import ConstantRateService
from .errors import InvalidParameterError


def check_tb_arr_cr_serv(arrival: TokenBucketArrival, service: ConstantRateService):
    if arrival.rate >= service.rate:
        raise InvalidParameterError("stability condition does not hold: service rate must be greater than arrival rate")
    if service.latency != 0:
        raise NotImplementedError("token bucket MGF bound is only defined for a zero-latency constant rate service")


def clip_to_bounds(value: float, bounds: tuple) -> float:
    lower_bound, upper_bound = bounds
    return min(max(value, lower_bound), upper_bound)
