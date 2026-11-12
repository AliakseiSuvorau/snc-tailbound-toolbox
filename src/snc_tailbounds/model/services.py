from abc import ABC, abstractmethod

from ..utils.errors import InvalidParameterError


class Service(ABC):
    @abstractmethod
    def curve(self, t: int, sigma: float, **_) -> float:
        """curve must be implemented in subclass"""
        pass

    @abstractmethod
    def err(self, sigma: float, **_) -> float:
        """err must be implemented in subclass"""
        pass


class ConstantRateService(Service):
    """
    Service with stochastic curve `beta = rate * [t - latency]^+` and envelope `P(D(t) < A * [beta - sigma]^+(t)) < err(sigma)`.
    """

    rate: float
    latency: int

    def __init__(self, rate: float, latency: int=0):
        if rate < 0 or latency < 0:
            raise InvalidParameterError("rate and latency values must be non-negative")

        self.rate = rate
        self.latency = latency

    def curve(self, t: int, sigma: float, **_) -> float:
        return self.rate * max(0., t - self.latency)

    def err(self, sigma: float, **_) -> float:
        return 0. if sigma >= 0 else 1.
