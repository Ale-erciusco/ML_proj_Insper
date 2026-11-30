"""Fixed strategies. All act only on what they observe of the opponent."""
import random


class Strategy:
    name = "Strategy"

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else random.Random()

    def reset(self):
        pass

    def act(self, my_hist, opp_obs_hist):
        raise NotImplementedError


class AllC(Strategy):
    name = "AllC"

    def act(self, my_hist, opp_obs_hist):
        return "C"


class AllD(Strategy):
    name = "AllD"

    def act(self, my_hist, opp_obs_hist):
        return "D"


class RandomStrategy(Strategy):
    name = "Random"

    def __init__(self, rng=None, p=0.5):
        super().__init__(rng)
        self.p = p

    def act(self, my_hist, opp_obs_hist):
        return "C" if self.rng.random() < self.p else "D"


class TitForTat(Strategy):
    name = "TitForTat"

    def act(self, my_hist, opp_obs_hist):
        return opp_obs_hist[-1] if opp_obs_hist else "C"


class GrimTrigger(Strategy):
    name = "GrimTrigger"

    def act(self, my_hist, opp_obs_hist):
        return "D" if "D" in opp_obs_hist else "C"


class Pavlov(Strategy):
    """Win-stay, lose-shift: repeat after CC or DC, switch after CD or DD."""
    name = "Pavlov"

    def act(self, my_hist, opp_obs_hist):
        if not my_hist:
            return "C"
        if opp_obs_hist[-1] == "C":
            return my_hist[-1]
        return "D" if my_hist[-1] == "C" else "C"


class TitForTwoTats(Strategy):
    name = "TitForTwoTats"

    def act(self, my_hist, opp_obs_hist):
        return "D" if opp_obs_hist[-2:] == ["D", "D"] else "C"


class GenerousTFT(Strategy):
    """Tit-for-Tat that forgives an observed D with probability `generosity`."""
    name = "GenerousTFT"

    def __init__(self, rng=None, generosity=0.1):
        super().__init__(rng)
        self.generosity = generosity

    def act(self, my_hist, opp_obs_hist):
        if not opp_obs_hist or opp_obs_hist[-1] == "C":
            return "C"
        return "C" if self.rng.random() < self.generosity else "D"


class SuspiciousTFT(Strategy):
    name = "SuspiciousTFT"

    def act(self, my_hist, opp_obs_hist):
        return opp_obs_hist[-1] if opp_obs_hist else "D"


class MemoryOne(Strategy):
    """Deterministic memory-1 policy: dict over {start, CC, CD, DC, DD} -> move."""

    def __init__(self, policy: dict, name="MemoryOne", rng=None):
        super().__init__(rng)
        self.policy = dict(policy)
        self.name = name

    def act(self, my_hist, opp_obs_hist):
        if not my_hist:
            return self.policy["start"]
        return self.policy[my_hist[-1] + opp_obs_hist[-1]]


TRAINING = ["AllC", "AllD", "Random", "TitForTat", "GrimTrigger", "Pavlov", "TitForTwoTats"]
HELD_OUT = ["GenerousTFT", "SuspiciousTFT"]
ALL_STRATEGIES = TRAINING + HELD_OUT

_CLASSES = {c.name: c for c in (AllC, AllD, RandomStrategy, TitForTat, GrimTrigger, Pavlov,
                                TitForTwoTats, GenerousTFT, SuspiciousTFT)}


def make_strategy(name: str, rng=None) -> Strategy:
    return _CLASSES[name](rng)
