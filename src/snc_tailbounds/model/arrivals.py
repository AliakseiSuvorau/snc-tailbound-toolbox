import math
from abc import ABC, abstractmethod
from warnings import warn

from ..utils.errors import InvalidParameterError


class Arrival(ABC):
    @abstractmethod
    def curve(self, t: int, **_) -> float:
        # curve must be implemented in subclass
        pass

    @abstractmethod
    def err(self, sigma: float, **_) -> float:
        # err must be implemented in subclass
        pass


class SigmaRhoBoundedArrival(Arrival):
    @abstractmethod
    def rate(self, theta: float | None) -> float:
        # rate must be implemented in subclass
        pass

    @abstractmethod
    def burst(self, theta: float | None) -> float:
        # burst must be implemented in subclass
        pass

    def curve(self, t: int, theta: float | None  = None, **_) -> float:
        return self.rate(theta) * t + self.burst(theta) if t > 0 else 0.

    def err(self, sigma: float, **_) -> float:
        return 0.


class TokenBucketArrival(SigmaRhoBoundedArrival):
    """
    Token Bucket arrival process.
    """

    rate: float
    burst: float

    def __init__(self, rate: float, burst: float):
        if rate < 0 or burst < 0:
            raise InvalidParameterError("rate and burst values must be non-negative")

        self.rate = rate
        self.burst = burst

    def rate(self, theta: float | None = None) -> float:
        return self.rate

    def burst(self, theta: float | None = None) -> float:
        return self.burst


class DiscreteMMOOArrival(SigmaRhoBoundedArrival):
    """
    Discrete Markov-Modulated On-Off arrival process with exponentially-bounded burstiness.
    Starts at the steady state of the distribution.
    """

    stay_on: float
    stay_off: float
    peak_rate: float

    def __init__(self, stay_on: float, stay_off: float, peak_rate: float):
        if stay_on < 0 or stay_off < 0 or stay_on > 1 or stay_off > 1:
            raise InvalidParameterError("probabilities `stay_on` and `stay_off` must lie in [0,1]")
        if stay_on == 0 or stay_off == 0 or stay_on == 1 or stay_off == 1:
            warn("for absorbing-OFF and -ON MMOO process better use `TokenBucketArrival")
        self.stay_on = stay_on
        self.stay_off = stay_off

        if peak_rate < 0:
            raise InvalidParameterError("arrival rate must be non-negative")
        if peak_rate == 0:
            warn("for zero-rate process better use `TokenBucketArrival`")
        self.peak_rate = peak_rate

    @staticmethod
    def _check_theta(theta: float | None) -> float:
        if theta is None:
            raise InvalidParameterError("DiscreteMMOOArrival requires parameter `theta`")
        if theta <= 0:
            raise InvalidParameterError("theta must be strictly positive")
        return theta

    def curve(self, t: int, theta: float | None = None, **_) -> float:
        return self.rate(theta) * t + self.burst(theta) if t > 0. else 0.

    def err(self, sigma: float, *, theta: float | None = None, **_) -> float:
        theta = self._check_theta(theta)
        return math.exp(-theta * sigma)

    def _spectral_radius(self, theta: float) -> float:
        off_on = self.stay_off + self.stay_on * math.exp(theta * self.peak_rate)

        inner_sqrt = 1 - 4 * (self.stay_off + self.stay_on - 1) * math.exp(theta * self.peak_rate) / off_on ** 2
        sqrt_part = math.sqrt(max(0., inner_sqrt))

        return 0.5 * off_on * (1 + sqrt_part)

    def rate(self, theta: float| None) -> float:
        theta = self._check_theta(theta)
        spectral_rad = self._spectral_radius(theta)

        rho = math.log(spectral_rad) / theta

        if rho < 0:
            raise InvalidParameterError("arrival rate must be non-negative")

        return rho

    def burst(self, theta: float | None) -> float:
        theta = self._check_theta(theta)
        spectral_rad = self._spectral_radius(theta)

        eigen_vec = [1 - self.stay_off, spectral_rad - self.stay_off]

        if eigen_vec[0] * eigen_vec[1] > 0:
            if eigen_vec[0] > 0:
                factor = max(eigen_vec) / min(eigen_vec)
            else:
                factor = min(eigen_vec) / max(eigen_vec)
        else:
            raise InvalidParameterError(f"Markov chain is not ergodic: check transition probabilities.")

        return math.log(math.exp(theta * self.peak_rate) * factor / spectral_rad) / theta
