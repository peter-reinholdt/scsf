"""Replay the real ENPT2 controller on a known population of leaf energies."""
from threading import RLock
from types import SimpleNamespace
import numpy as np
from scsf.enpt2_prefix import ENPT2Session, _strata


class PopulationSession(ENPT2Session):
    """Exercise the actual controller, replacing only physical leaf evaluation.

    `conditional_variance` holds the exact finite-population variance of the
    current (finally the stopping) design, for comparison with the reported covariance.
    """
    def __init__(self, deterministic, fine, seed):
        self._population = np.asarray(fine)
        self._deterministic = np.asarray(deterministic)
        self._fine = self._deterministic.copy()
        self._baseline = self._deterministic.sum(axis=0)
        self._energies = np.zeros(self._deterministic.shape[1])
        self._known = np.zeros(len(deterministic), dtype=bool)
        self._strata = _strata(deterministic)
        a, b = np.random.SeedSequence(seed).spawn(2)
        self._pilot_rng, self._rng = np.random.default_rng(a), np.random.default_rng(b)
        self._minimum = np.full(len(self._energies), np.inf)
        self._positive = self._contributing = np.zeros(len(self._energies), dtype=np.uint64)
        self._op = SimpleNamespace(_growth_lock=RLock())
        self.seed = seed
        self.eps_variational = self.eps2_deterministic = self.eps2_deterministic_ratio = None
        self._epoch, self._pending, self._estimating = 0, None, False
        self._history, self.stats, self._closed = [], {}, True
        self.conditional_variance = np.zeros(len(self._energies))

    def _check(self):
        pass

    def _evaluate_pending(self):
        pending = self._pending
        populations, selected = self._sample()
        # Exact finite-population variance of the current design, per root.
        self.conditional_variance.fill(0.)
        for population, chosen in zip(populations, selected):
            N, n = len(population), len(chosen)
            if 1 < n < N:
                delta = self._population[population]-self._deterministic[population]
                self.conditional_variance += N*(N-n)/n*delta.var(axis=0, ddof=1)
        done = set(pending['done'])
        for chosen in selected:
            new = [i for i in chosen.tolist() if i not in done]
            self._fine[new] = self._population[new]
            pending['done'].extend(new)
