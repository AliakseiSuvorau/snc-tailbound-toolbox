from abc import ABC
from dataclasses import dataclass


@dataclass
class Result(ABC):
    pass

@dataclass
class BacklogResult(Result):
    result: float
    optimal_parameters: dict
    message: str = str()

@dataclass
class VirtualDelayResult(Result):
    result: float
    optimal_parameters: dict
    message: str = str()
