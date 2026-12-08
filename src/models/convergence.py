# NSGA-II that records hypervolume while it runs, used to check convergence.
# rhodium's optimize() looks this class up by name from this module.

from platypus import NSGAII, Hypervolume, nondominated

# all three objectives are error rates, so [0, 1] is the same box for every run
hypervolume = Hypervolume(minimum=[0, 0, 0], maximum=[1, 1, 1])
history = []
EVERY = 2000


def record(algorithm):
    history.append((algorithm.nfe, hypervolume.calculate(nondominated(algorithm.result))))


def record_every(algorithm):
    last_nfe = history[-1][0] if history else 0
    if algorithm.nfe - last_nfe >= EVERY:
        record(algorithm)


class TrackedNSGAII(NSGAII):
    def run(self, condition, callback=None):
        super().run(condition, callback=record_every)
        # always keep the final point
        if not history or history[-1][0] != self.nfe:
            record(self)
