"""Deterministic ENPT2 over occupation-prefix leaves, extrapolated to eps2 -> 0.

One native pass visits every external CSF connected to the variational space.
Couplings are screened for whole (source, move) pairs by the bound
|H_ai c_i| < eps2; the pass sums E2 at eps2 and, in the same pass, on a coarser
grid of thresholds (see enpt2_extrapolation), from which the eps2 -> 0 limit
is extrapolated. Exclusive occupation-prefix leaves partition the external
space for parallel work and per-leaf accounting; eps2 = 0 is exact PT2.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .csf import _integer
from .enpt2_progress import ProgressPrinter
from .enpt2_extrapolation import extrapolate

EPS2_RATIO = 0.01   # default eps2 as a fraction of the HCI selection threshold
# Leaves partition the external space for accounting; parallel balance comes
# from execution tasks split below them. 1024-32768 leaves timed alike on
# benzene and ozone/aug-cc-pVTZ (2026-12-03); 2048 keeps planning cheap.
_LEAF_LIMIT = 2048


@dataclass(frozen=True)
class ENPT2Result:
    variational_energies: np.ndarray
    corrections: np.ndarray            # PT2 at eps2 (exact when eps2 == 0)
    corrected_energies: np.ndarray
    eps2: float
    exact: bool
    minimum_abs_denominators: np.ndarray
    positive_denominator_counts: np.ndarray
    contributing_terms: np.ndarray
    stats: dict
    external_csfs_per_leaf: np.ndarray
    prefix_paths: tuple = ()
    # Multi-level pass: E2 per screening level (levels, roots), descending
    # thresholds ending at eps2, and its eps2 -> 0 extrapolation per root.
    screening_levels: np.ndarray | None = None
    level_corrections: np.ndarray | None = None
    extrapolated_corrections: np.ndarray | None = None
    extrapolation_uncertainties: np.ndarray | None = None
    extrapolation_methods: tuple | None = None

    @property
    def extrapolated_energies(self):
        """Variational energies plus the extrapolated PT2, or None without a grid."""
        if self.extrapolated_corrections is None:
            return None
        return self.variational_energies+self.extrapolated_corrections


@dataclass(frozen=True)
class PrefixPass:
    """Raw output of one native pass (per leaf), before it becomes a result."""
    paths: tuple
    leaf_corrections: np.ndarray       # (leaves, roots) at eps2
    corrections: np.ndarray
    minimum_abs_denominators: np.ndarray
    positive_denominator_counts: np.ndarray
    contributing_terms: np.ndarray
    stats: dict
    external_csfs_per_leaf: np.ndarray
    levels: np.ndarray                 # empty without a screening grid
    level_energies: np.ndarray         # (leaves, roots, levels)


def prefix_pass(op, energies, coefficients, eps2, *, canonical=False, levels=None, progress=False,
                denominator_tol=1e-10, _paths=None, _leaf_limit=None):
    """Run the screened pass; the native context is released before returning.

    progress=True prints status and a heartbeat; a callable receives event
    dictionaries on the calculation thread.
    """
    if progress is True:
        printer = ProgressPrinter(lambda: native.prefix_enpt2_progress())
        callback = printer
    elif progress is False or progress is None:
        printer = callback = None
    elif callable(progress):
        printer, callback = None, progress
    else:
        raise TypeError('progress must be a boolean or callable')
    if np.iscomplexobj(energies) or np.iscomplexobj(coefficients):
        raise TypeError('ENPT2 requires real energies and coefficients')
    energies = np.atleast_1d(np.array(energies, dtype=float))
    coefficients = np.array(coefficients, dtype=float, order='C')
    if coefficients.ndim == 1:
        coefficients = coefficients[:, None]
    eps2 = float(eps2)
    if not 0 <= eps2 < np.inf:
        raise ValueError('eps2 must be finite and nonnegative')
    leaf_limit = _LEAF_LIMIT if _leaf_limit is None else _integer(_leaf_limit, 'leaf limit')
    if not 1 <= leaf_limit <= 32768:
        raise ValueError('leaf limit must be between 1 and 32768')
    started = perf_counter()

    def notify(phase, **details):
        if callback is not None:
            callback(dict(phase=phase, elapsed_seconds=perf_counter()-started, eps2=eps2, **details))

    with op._growth_lock:
        if op._settings != op._config():
            raise ValueError('rebuild the operator to change structured settings')
        if energies.ndim != 1 or not energies.size or coefficients.shape != (op.shape[0], energies.size):
            raise ValueError('expected one energy per coefficient column and one row per CSF')
        if not canonical:
            coefficients = np.ascontiguousarray(op.to_native_order(coefficients))
        native = op._state[1]
        native.enable_prefix_enpt2_progress(callback is not None)
        if printer is not None:
            printer.start()
        try:
            notify('preparing')
            try:
                codes, leaf_corrections, summary = native.prefix_enpt2(
                    energies, coefficients, op.ecore, denominator_tol, eps2, [] if _paths is None else _paths,
                    leaf_limit, [] if levels is None else [float(x) for x in levels])
                corrections, minimum, positive, contributing, stats = summary
                grid, level_energies = native.prefix_enpt2_levels()
                csfs = np.asarray(native.prefix_enpt2_leaf_csfs(), dtype=np.int64)
            finally:
                # Also after an interrupt that arrives once preparation committed.
                native.close_prefix_enpt2()
            stats = dict(stats, preparation_seconds=perf_counter()-started, eps2=eps2,
                         external_csfs=int(csfs.sum()), frontier_leaf_limit=leaf_limit)
            result = PrefixPass(tuple(codes), np.asarray(leaf_corrections), np.asarray(corrections),
                                np.asarray(minimum), np.asarray(positive), np.asarray(contributing), stats, csfs,
                                np.asarray(grid, dtype=float), np.asarray(level_energies))
            extrapolated = {}
            if len(result.levels):
                x = extrapolate(result.levels, result.level_energies.sum(axis=0).T)
                extrapolated = dict(extrapolated_corrections=x.corrections.tolist(),
                                    extrapolation_uncertainties=x.uncertainties.tolist(),
                                    screening_levels=len(result.levels))
            notify('prepared', corrections=result.corrections.tolist(), leaf_population=len(result.paths),
                   external_csfs=stats['external_csfs'], pass_seconds=stats.get('prefix_evaluation_ns', 0)/1e9,
                   **extrapolated)
        finally:
            if printer is not None:
                printer.stop()
    return result


def screened_enpt2(op, energies, coefficients, eps2, *, levels=None, eps_variational=None, **options):
    """ENPT2Result of one pass at eps2 with its optional screening grid and extrapolation."""
    run = prefix_pass(op, energies, coefficients, eps2, levels=levels, **options)
    energies = np.atleast_1d(np.array(energies, dtype=float))
    stats = dict(run.stats, eps_variational=eps_variational,
                 eps2_ratio=None if not eps_variational else run.stats['eps2']/eps_variational)
    grid = {}
    if len(run.levels):
        values = run.level_energies.sum(axis=0).T
        x = extrapolate(run.levels, values)
        grid = dict(screening_levels=run.levels.copy(), level_corrections=values,
                    extrapolated_corrections=x.corrections, extrapolation_uncertainties=x.uncertainties,
                    extrapolation_methods=x.methods)
        stats['extrapolation'] = dict(methods=list(x.methods), windows=list(x.windows),
                                      screening_levels=run.levels.tolist())
    eps2 = run.stats['eps2']
    return ENPT2Result(energies, run.corrections.copy(), energies+run.corrections, eps2, eps2 == 0,
                       run.minimum_abs_denominators, run.positive_denominator_counts, run.contributing_terms,
                       stats, run.external_csfs_per_leaf, run.paths, **grid)
