"""Extrapolation of screened deterministic ENPT2 to zero screening threshold.

A deterministic pass at eps2 also yields E2(eps_j) on a coarser geometric grid
(multi-level sums). Below a threshold the dropped coupling magnitudes behave
like the tail of a log-normal distribution: the step between neighbouring
levels shrinks faster than geometrically, roughly as exp(quadratic in ln eps).
The tail beyond the finest level is extrapolated from that model, fitted to
the trailing steps that decrease monotonically with a common sign. Steps that
change sign (cross terms in the squared numerators) end the fit window; the
estimate then falls back to the finest level.
"""
from dataclasses import dataclass
import numpy as np

DEFAULT_LEVELS = 12
DEFAULT_PER_DECADE = 4   # thresholds eps2*10**(j/4): every fourth level a decade
_WINDOW = 5          # most trailing steps in a fit
_MINIMUM_FIT = 4     # fewest steps for the quadratic model
_TAIL_TERMS = 64
_TAIL_FRACTION = 0.5  # uncertainty floor relative to the applied tail
_UNSETTLED = 3       # trailing steps whose largest magnitude bounds an unsettled tail


def screening_grid(eps2, levels=DEFAULT_LEVELS, per_decade=DEFAULT_PER_DECADE):
    """Descending thresholds eps2*10**(j/per_decade) for j = levels-1, ..., 1, 0."""
    eps2 = float(eps2)
    levels = int(levels)
    if not np.isfinite(eps2) or eps2 <= 0:
        raise ValueError('a screening grid needs a positive eps2')
    if not 2 <= levels <= 16:
        raise ValueError('a screening grid has 2 to 16 levels')
    if int(per_decade) != per_decade or per_decade < 1:
        raise ValueError('the screening grid needs a positive whole number of levels per decade')
    grid = eps2*10.**(np.arange(levels-1, -1, -1)/int(per_decade))
    grid[-1] = eps2
    return grid


@dataclass(frozen=True)
class Extrapolation:
    corrections: np.ndarray      # eps2 -> 0 estimate per root
    uncertainties: np.ndarray    # model-based uncertainty estimate per root (not a bound)
    finest: np.ndarray           # E2 at the finest level per root
    methods: tuple               # 'lognormal', 'geometric-bound' or 'none' per root
    windows: tuple               # number of trailing steps used per root


def _window(steps):
    """Trailing steps with the sign of the last one and strictly shrinking magnitude."""
    if not len(steps) or steps[-1] == 0:
        return 0
    n = 1
    while (n < min(_WINDOW, len(steps)) and np.sign(steps[-n-1]) == np.sign(steps[-1])
           and abs(steps[-n-1]) > abs(steps[-n])):
        n += 1
    return n


def _tails(x, steps):
    """(lognormal tail or None, geometric tail or None) after the finest level.

    x is ln(threshold) at the end of each step; the grid continues with the
    mean spacing of the window.
    """
    n = _window(steps)
    if n < 2:
        return None, None, n
    last, previous = steps[-1], steps[-2]
    ratio = last/previous
    geometric = last*ratio/(1-ratio) if 0 < ratio < 1 else None
    if n < _MINIMUM_FIT:
        return None, geometric, n
    xs, ys = x[-n:], np.log(np.abs(steps[-n:]))
    coefficients = np.polyfit(xs, ys, 2)
    dx = float(np.mean(np.diff(xs)))       # negative: thresholds decrease
    tail, current = 0., ys[-1]
    for j in range(1, _TAIL_TERMS+1):
        value = np.polyval(coefficients, xs[-1]+j*dx)
        if value >= current:               # the model stops decaying: no tail model
            return None, geometric, n
        current = value
        term = np.exp(value)
        tail += term
        if term < 1e-6*abs(last):
            break
    return np.sign(last)*tail, geometric, n


def _estimate(x, energies):
    steps = np.diff(energies)
    lognormal, geometric, n = _tails(x[1:], steps)
    if lognormal is not None:
        return energies[-1]+lognormal, lognormal, geometric, 'lognormal', n
    return energies[-1], None, geometric, 'none', n


def extrapolate(thresholds, energies):
    """Extrapolate E2(eps) per root to eps -> 0.

    thresholds: descending screening grid; energies: (levels, roots) or (levels,).
    The uncertainty is an empirical estimate, not a bound: the largest of half
    the applied tail, the last step and the change of the estimate over the
    last two added levels. Without a
    usable log-normal window the estimate is the finest level and the uncertainty is the larger of the geometric tail (if any) and
    the largest of the last three steps: the tail has not settled, e.g. just
    after a sign change of the steps.
    """
    thresholds = np.asarray(thresholds, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if energies.ndim == 1:
        energies = energies[:, None]
    if thresholds.ndim != 1 or len(thresholds) < 2 or energies.shape[0] != len(thresholds):
        raise ValueError('expected one energy row per screening level')
    if np.any(np.diff(thresholds) >= 0) or thresholds[-1] <= 0:
        raise ValueError('screening thresholds must be positive and decreasing')
    x = np.log(thresholds)
    corrections, uncertainties, methods, windows = [], [], [], []
    for r in range(energies.shape[1]):
        e = energies[:, r]
        value, lognormal, geometric, method, n = _estimate(x, e)
        last = abs(e[-1]-e[-2])
        if method == 'lognormal':
            changes = [abs(value-earlier[0]) for drop in (1, 2) if len(e)-drop >= _MINIMUM_FIT+1
                       for earlier in [_estimate(x[:-drop], e[:-drop])] if earlier[3] == 'lognormal']
            # Never below the last step: a tail can still turn over (e.g. once
            # cross terms in the squared numerators take over) after the fit window.
            uncertainty = max([_TAIL_FRACTION*abs(lognormal), last]+changes)
        else:
            recent = float(np.max(np.abs(np.diff(e)[-_UNSETTLED:])))
            uncertainty = max(recent, abs(geometric) if geometric is not None else 0.)
            if geometric is not None:
                method = 'geometric-bound'
        corrections.append(value)
        uncertainties.append(uncertainty)
        methods.append(method)
        windows.append(n)
    return Extrapolation(np.array(corrections), np.array(uncertainties), energies[-1].copy(),
                         tuple(methods), tuple(windows))
