from enum import IntEnum
from typing import Protocol

import numpy as np


class Action(IntEnum):
    STOP = 0
    CONTINUE = 1


class Policy(Protocol):
    """Interface to implement in a trained agent's evaluation mode."""

    def select_action(self, state: np.ndarray) -> Action:
        ...
