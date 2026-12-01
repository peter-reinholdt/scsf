"""Stratified external-prefix ENPT2 with exact contributions cached by epoch."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .csf import _integer
from .enpt2_progress import ProgressPrinter

_EPS2_DETERMINISTIC_RATIO = 0.01
# Tight relative targets start one ladder step finer. On ozone/aug-cc-pVTZ at
# 0.002 a single first pass at 0.01/3 beat the 0.01 start plus refinement by
# 15-19%; on benzene/cc-pVDZ, where 0.01 is optimal, it cost about 6 s (36%).
_TIGHT_RELATIVE_TARGET = 2e-3
_TIGHT_START_RATIO = _EPS2_DETERMINISTIC_RATIO/3


def start_ratio(relative_error=None, absolute_error=None):
    """Initial eps2_deterministic/eps_variational for a precision request.

    Absolute targets keep the default: PT2's size, and hence how tight the
    request is, is unknown before the first pass.
    """
    mode, target = _target(relative_error, absolute_error)
    tight = mode == 'relative' and 0 < target <= _TIGHT_RELATIVE_TARGET
    return _TIGHT_START_RATIO if tight else _EPS2_DETERMINISTIC_RATIO
_STRATA = 8
# Calibrated 2026-12-01 with count-then-split and the adaptive cutoff: 8192
# leaves beat 2048 on benzene (-14%) and ozone/aug-cc-pVTZ (-6%, 3 seeds);
# 32768 had per-leaf overheads that the cutoff cost model does not capture.
# Checkpoints without a recorded limit were produced with the old 2048 default.
_LEAF_LIMIT = 8192


@dataclass(frozen=True)
class ENPT2Result:
    variational_energies: np.ndarray
    corrections: np.ndarray
    corrected_energies: np.ndarray
    baseline_corrections: np.ndarray
    standard_errors: np.ndarray
    covariance: np.ndarray
    precision_status: str
    deterministically_complete: bool
    evaluated_minimum_abs_denominators: np.ndarray
    evaluated_positive_denominator_counts: np.ndarray
    evaluated_contributing_terms: np.ndarray
    stats: dict
    estimator_design: str = 'adaptive-cached-stratified-prefix-v3'
    external_csfs_per_leaf: np.ndarray | None = None
    deterministic_external_csfs_per_leaf: np.ndarray | None = None
    prefix_paths: tuple = ()


    @property
    def relative_standard_errors(self):
        if self.deterministically_complete:
            return np.zeros_like(self.standard_errors)
        return np.divide(self.standard_errors, abs(self.corrections),
            out=np.full_like(self.standard_errors, np.inf), where=self.corrections != 0)


def _target(relative_error, absolute_error):
    """Resolve the precision request to ('relative'|'absolute', value)."""
    if relative_error is not None and absolute_error is not None:
        raise ValueError('give relative_error or absolute_error, not both')
    mode, value = (('absolute', absolute_error) if absolute_error is not None
                   else ('relative', 2e-3 if relative_error is None else relative_error))
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'{mode}_error must be finite and nonnegative')
    return mode, value


def _strata(deterministic, *, _bins=_STRATA):
    score = np.max(np.abs(deterministic), axis=1)
    order = np.argsort(-score, kind='stable')
    positive = score[order] > 0
    if not positive.any():
        return [order]
    selected = order[positive]
    # Scaling avoids overflow without changing the cumulative-magnitude bins.
    w = score[selected]/score[selected[0]]
    bins = np.minimum(_bins-1, np.floor(_bins*(np.cumsum(w)-w/2)/w.sum()).astype(int))
    result = [selected[bins == j] for j in np.unique(bins)]
    if (~positive).any():
        result.append(order[~positive])
    return result


def _design(strata, known, budget, rng):
    residual = [s[~known[s]] for s in strata]
    sizes = np.array([len(s) for s in residual])
    budget = min(budget, int(sizes.sum()))
    counts = np.minimum(sizes, 2)
    if counts.sum() > budget:
        # A very small request cannot estimate each stratum's variance. Use one
        # uniform residual population, rather than silently omit tail support.
        residual = [np.flatnonzero(~known)]
        sizes = np.array([len(residual[0])])
        counts = np.minimum(sizes, 2)
    while counts.sum() < budget:
        room = sizes-counts
        weight = np.where(room > 0, sizes, 0)
        raw = (budget-counts.sum())*weight/weight.sum()
        extra = np.minimum(room, np.floor(raw).astype(int))
        if not extra.sum():
            extra[np.argmax(np.where(room > 0, raw-np.floor(raw), -1))] = 1
        counts += extra
    selected = [rng.choice(s, n, replace=False) if n else np.empty(0, dtype=int)
                for s, n in zip(residual, counts)]
    return residual, selected


def _reduce(deterministic, fine, known, design):
    correction = deterministic.sum(axis=0)+(fine[known]-deterministic[known]).sum(axis=0)
    covariance = np.zeros((deterministic.shape[1],)*2)
    for population, selected in zip(*design):
        N, n = len(population), len(selected)
        if n:
            delta = fine[selected]-deterministic[selected]
            correction += N*delta.mean(axis=0)
            if n < N:
                centered = delta-delta.mean(axis=0)
                covariance += N*(N-n)/(n*(n-1))*(centered.T@centered)
    return correction, covariance


class ENPT2Session:
    """Zero-cutoff ENPT2 with a frozen adaptive occupation-prefix population.

    A bounded pilot chooses a fresh terminal sample (or a census) before seeing
    its outcomes. The relative-error request is an estimated one-sigma target,
    not an actual-error guarantee. A missed target is returned explicitly.
    Complete physical leaf energies are cached. Successive results share this
    cache and must not be averaged as independent measurements.
    eps2_deterministic is 0.01 times eps_variational. The selection threshold
    comes from the last HCI selection or an explicit eps_variational argument.
    Integrals must remain unchanged until close().
    """
    def __init__(self, op, energies, coefficients, *, seed=0, checkpoint=None,
                 canonical=False, eps_variational=None, progress=False, _eps2_deterministic=None, _paths=None,
                 _eps2_ratio=None,
                 _leaf_limit=None):
        self._closed = True
        self._op = op
        if progress is True:
            self._progress = ProgressPrinter(lambda: self._native.prefix_enpt2_progress())
        elif progress is False or progress is None:
            self._progress = None
        elif callable(progress):
            self._progress = progress
        else:
            raise TypeError('progress must be a boolean or callable')
        self._progress_started = perf_counter()
        if np.iscomplexobj(energies) or np.iscomplexobj(coefficients):
            raise TypeError('ENPT2 requires real energies and coefficients')
        self.seed = _integer(seed, 'seed')
        self.denominator_tol = 1e-10
        if not 0 <= self.seed < 2**64:
            raise ValueError('invalid seed')
        self._energies = np.atleast_1d(np.array(energies, dtype=float, copy=True))
        coefficients = np.array(coefficients, dtype=float, order='C', copy=True)
        if coefficients.ndim == 1:
            coefficients = coefficients[:, None]
        saved = None
        if checkpoint is not None:
            with np.load(checkpoint, allow_pickle=False) as data:
                saved = {k: data[k].copy() for k in data.files}
            metadata = json.loads(str(saved['metadata']))
            legacy_checkpoint = metadata.get('schema') == 'adaptive-cached-stratified-prefix-v2'
            if metadata.get('schema') not in ('adaptive-cached-stratified-prefix-v2', 'adaptive-cached-stratified-prefix-v3'):
                raise ValueError('incompatible ENPT2 checkpoint schema')
            _paths = saved['paths'].tolist()
            if _leaf_limit is None:
                _leaf_limit=metadata['stats'].get('frontier_leaf_limit',max(2048,len(_paths)))
        leaf_limit=_LEAF_LIMIT if _leaf_limit is None else _integer(_leaf_limit,'leaf limit')
        if not 1 <= leaf_limit <= 32768:
            raise ValueError('leaf limit must be between 1 and 32768')
        started = perf_counter()
        with op._growth_lock:
            if op._settings != op._config():
                raise ValueError('rebuild the operator to change structured settings')
            if self._energies.ndim != 1 or not self._energies.size or coefficients.shape != (op.shape[0], self._energies.size):
                raise ValueError('expected one energy per coefficient column and one row per CSF')
            selection_eps = (getattr(op, '_variational_eps', None)
                             if eps_variational is None else eps_variational)
            if selection_eps is not None:
                selection_eps = float(selection_eps)
                if not 0 <= selection_eps < np.inf:
                    raise ValueError('eps_variational must be finite and nonnegative')
            if saved is not None:
                if legacy_checkpoint:
                    self.eps2_deterministic = metadata['eps_coarse']
                    self.eps_variational = selection_eps
                    self.eps2_deterministic_ratio = (self.eps2_deterministic/selection_eps
                                                     if selection_eps is not None and selection_eps > 0 else None)
                else:
                    self.eps_variational = metadata['eps_variational']
                    self.eps2_deterministic = metadata['eps2_deterministic']
                    self.eps2_deterministic_ratio = metadata['eps2_deterministic_ratio']
                if selection_eps is not None and selection_eps != self.eps_variational:
                    raise ValueError('ENPT2 checkpoint variational threshold mismatch')
                if _eps2_deterministic is not None and float(_eps2_deterministic) != self.eps2_deterministic:
                    raise ValueError('ENPT2 checkpoint deterministic threshold mismatch')
            else:
                self.eps_variational = selection_eps
                ratio = _EPS2_DETERMINISTIC_RATIO if _eps2_ratio is None else float(_eps2_ratio)
                if not 0 < ratio < np.inf:
                    raise ValueError('invalid deterministic threshold ratio')
                self.eps2_deterministic_ratio = ratio if _eps2_deterministic is None else None
                if _eps2_deterministic is None:
                    if selection_eps is None:
                        raise ValueError('eps_variational is required when the operator has no HCI threshold metadata')
                    self.eps2_deterministic = ratio*selection_eps
                else:
                    # Private exact-census/calibration entry; public stochastic
                    # requests always derive their threshold from variational eps.
                    self.eps2_deterministic = float(_eps2_deterministic)
            if not 0 <= self.eps2_deterministic < np.inf:
                raise ValueError('eps2_deterministic must be finite and nonnegative')
            if self.eps_variational is not None and not 0 <= self.eps_variational < np.inf:
                raise ValueError('invalid checkpoint variational threshold')
            if self.eps2_deterministic_ratio is not None:
                ratio = self.eps2_deterministic_ratio
                if (not 0 <= ratio < np.inf or self.eps_variational is None or
                    not np.isclose(self.eps2_deterministic, ratio*self.eps_variational,
                                   rtol=8*np.finfo(float).eps, atol=0.)):
                    raise ValueError('inconsistent deterministic/variational threshold ratio')
            if not canonical:
                coefficients = np.ascontiguousarray(op.to_native_order(coefficients))
            self._native = op._state[1]
            already_live = bool(op.product_info.get('enpt2_session_bytes', 0))
            try:
                if not already_live:
                    self._native.enable_prefix_enpt2_progress(self._progress is not None)
                    self._begin_reporting()
                    self._notify('preparing')
                codes, deterministic, baseline = self._native.prepare_prefix_enpt2(
                    self._energies, coefficients, op.ecore, self.denominator_tol, self.eps2_deterministic,
                    [] if _paths is None else _paths,leaf_limit)
            except BaseException:
                # An interrupt can arrive after native preparation committed but
                # before Python receives its tuple. Release only our own context;
                # a failed second preparation must not close an existing session.
                if not already_live:
                    self._end_reporting()
                    self._native.close_prefix_enpt2()
                raise
            self._closed = False
        try:
            self._paths = tuple(codes)
            self._codes = np.arange(len(codes), dtype=np.uint64)
            self._deterministic = np.asarray(deterministic)
            self._baseline, self._minimum, self._positive, self._contributing, stats = baseline
            self.stats = dict(stats, preparation_seconds=perf_counter()-started)
            self._native_snapshot = dict(stats)
            self._strata = _strata(self._deterministic)
            self._known = np.full(len(codes), self.eps2_deterministic == 0, dtype=bool)
            self._fine = self._deterministic.copy()
            d_csfs, f_csfs = self._native.prefix_enpt2_csfs()
            self._deterministic_csfs = np.asarray(d_csfs, dtype=np.int64)
            self._fine_csfs = np.asarray(f_csfs, dtype=np.int64)
            self._fine_csfs[~self._known] = -1
            self._fine_seconds, self._fine_timed_csfs, self._fine_work = 0., 0, 0
            self._pass_seconds = self.stats.get('prefix_evaluation_ns', 0)/1e9
            self._pass_work = sum(self.stats.get(k, 0) for k in self._work_counters)
            self._deterministic_positive = self._positive.copy()
            self._deterministic_contributing = self._contributing.copy()
            self._coefficients = coefficients
            pilot_seed, production_seed = np.random.SeedSequence(self.seed).spawn(2)
            self._pilot_rng = np.random.default_rng(pilot_seed)
            self._rng = np.random.default_rng(production_seed)
            self._pending = None
            self._history = []
            self._epoch = 0
            self._estimating = False
            for array in (self._energies, self._coefficients, self._codes, self._deterministic, self._baseline):
                array.flags.writeable = False
            self._identity = self._fingerprint()
            self.stats['preparation_seconds'] = perf_counter()-started
            if saved is not None:
                if legacy_checkpoint:
                    if metadata['identity'] != self._fingerprint(_legacy=True):
                        raise ValueError('ENPT2 checkpoint context mismatch')
                    metadata.update(schema='adaptive-cached-stratified-prefix-v3', identity=self._identity,
                        eps2_deterministic=metadata.pop('eps_coarse'), eps_variational=self.eps_variational,
                        eps2_deterministic_ratio=self.eps2_deterministic_ratio)
                    saved['deterministic'] = saved.pop('coarse')
                    previous_stats = metadata['stats']
                    if 'eps_coarse' in previous_stats:
                        previous_stats['eps2_deterministic'] = previous_stats.pop('eps_coarse')
                    previous_stats.update(eps_variational=self.eps_variational,
                        eps2_deterministic_ratio=self.eps2_deterministic_ratio,
                        checkpoint_upgraded_from='adaptive-cached-stratified-prefix-v2')
                    saved['metadata'] = np.array(json.dumps(metadata))
                self._restore(saved)
            self._notify('prepared', deterministic_corrections=self._baseline.tolist(),
                         pass_seconds=self._pass_seconds)
            self._end_reporting()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if hasattr(self, '_closed') and not self._closed:
            self.close()

    def _check(self):
        if self._closed:
            raise RuntimeError('ENPT2 prefix session is closed')
        if self._op._state[1] is not self._native or self._op._settings != self._op._config():
            raise ValueError('ENPT2 prefix basis or settings changed')

    def close(self):
        self._end_reporting()
        if not self._closed:
            with self._op._growth_lock:
                self._native.close_prefix_enpt2()
                self._closed = True

    def _begin_reporting(self):
        self._progress_started = perf_counter()
        if isinstance(getattr(self, '_progress', None), ProgressPrinter):
            self._progress.start()

    def _end_reporting(self):
        if isinstance(getattr(self, '_progress', None), ProgressPrinter):
            self._progress.stop()

    def _count_summary(self):
        if not hasattr(self, '_fine_csfs'):
            return {}
        counted = self._fine_csfs >= 0
        values = self._fine_csfs[counted]
        distribution = (dict(min=int(values.min()), median=float(np.median(values)),
                             max=int(values.max()), mean=float(values.mean()))
                        if len(values) else None)
        return dict(fine_external_csfs=sum(map(int, values)),
            deterministic_external_csfs=sum(map(int, self._deterministic_csfs)),
            fine_external_csfs_per_leaf_summary=distribution,
            counted_fine_leaves=int(counted.sum()),
            unknown_fine_leaf_counts=int((~counted).sum()),
            external_csfs_scope='unique visited single/double-connected candidate CSFs; zero amplitudes included')

    def _notify(self, phase, **details):
        callback = getattr(self, '_progress', None)
        if callback is None:
            return
        event = dict(phase=phase, elapsed_seconds=perf_counter()-self._progress_started,
                     eps2_deterministic=self.eps2_deterministic, **self._count_summary())
        if hasattr(self, '_known'):
            mask = self._known.copy()
            pending = self._pending
            if pending is not None:
                mask[pending['done']] = True
                event.update(selected_total=sum(map(len, pending['selected'])),
                             selected_completed=len(pending['done']))
            event.update(leaf_population=len(mask), completed_fine_leaves=int(mask.sum()),
                         completed_fine_corrections=self._fine[mask].sum(axis=0).tolist())
        event.update(details)
        callback(event)

    @property
    def external_csfs_per_leaf(self):
        """Exact visited counts for evaluated fine leaves; -1 means unknown."""
        return self._fine_csfs.copy()

    def _estimate_fixed(self, *, sample_batches=64):
        """Publish one fixed-budget estimate, then promote its complete prefixes.

        Zero observed variance does not prove completion. Cache exhaustion or a
        complete residual census does. Cache state and RNG roll back on failure.
        There is no averaging of correlated estimates from successive calls.
        """
        budget = _integer(sample_batches, 'sample_batches')
        if not 2 <= budget <= np.iinfo(np.intp).max:
            raise ValueError('sample_batches must be at least two and fit the native index')
        with self._op._growth_lock:
            self._check()
            if self._estimating:
                raise RuntimeError('an ENPT2 estimate is already running')
            if self._pending is not None:
                raise RuntimeError('finish the pending precision plan before a fixed test design')
            self._estimating = True
            state = deepcopy(self._rng.bit_generator.state)
            try:
                design = _design(self._strata, self._known, budget, self._rng)
                ids = np.sort(np.concatenate(design[1]))
                fine = self._fine.copy()
                minimum, positive, contributing = self._minimum, self._positive, self._contributing
                stats = dict(self.stats)
                if len(ids):
                    tick = perf_counter()
                    values, (_, m, p, c, native_stats) = self._native.prefix_enpt2_evaluate(ids)
                    self._fine_seconds += perf_counter()-tick
                    fine[ids] = values
                    minimum = np.minimum(minimum, m)
                    positive = positive+p
                    contributing = contributing+c
                    stats.update(native_stats)
                correction, covariance = _reduce(self._deterministic, fine, self._known, design)
                if not np.isfinite(correction).all() or not np.isfinite(covariance).all():
                    raise FloatingPointError('nonfinite ENPT2 prefix statistics')
                known = self._known.copy()
                known[ids] = True
                complete = bool(known.all())
                if complete:
                    correction = fine.sum(axis=0)
                    covariance.fill(0.)
                status = ('complete' if complete else 'unresolved_zero_variance'
                          if np.any(np.diag(covariance) <= 0) else 'estimated')
                stats.update(seed=self.seed, epoch_id=self._epoch+1, sample_batches=len(ids),
                             cached_prefixes=int(known.sum()), residual_prefixes=int((~known).sum()),
                             eps2_deterministic=self.eps2_deterministic,
                             eps_variational=self.eps_variational,
                             eps2_deterministic_ratio=self.eps2_deterministic_ratio, eps=0.,
                             diagnostics_scope='deterministic pass and published fine prefix evaluations')
                result = ENPT2Result(self._energies.copy(), correction, self._energies+correction,
                    self._baseline.copy(), np.sqrt(np.maximum(0., np.diag(covariance))), covariance,
                    status, complete, minimum.copy(), positive.copy(), contributing.copy(), stats)
                self._known, self._fine = known, fine
                if len(ids):
                    _, counts = self._native.prefix_enpt2_csfs()
                    self._fine_csfs[ids] = np.asarray(counts, dtype=np.int64)[ids]
                    self._fine_timed_csfs += int(self._fine_csfs[ids].sum())
                self._minimum, self._positive, self._contributing = minimum, positive, contributing
                self.stats = stats
                self._epoch += 1
                return result
            except BaseException:
                self._rng.bit_generator.state = state
                raise
            finally:
                self._estimating = False

    _pilot_size = 8
    _pilot_divisor = 64
    _pilot_cap = 32
    _sd_margin = 2.
    _census_fraction = .8
    _near_zero_sigmas = 3.

    def _pilot_counts(self, populations):
        """Pilot leaves per stratum: at least _pilot_size, growing as N_h/64 up to 32.

        Large frontiers make strata large; eight leaves then misjudge the
        stratum variance. Offline (benzene, 8,192 leaves) the scaled pilot raised
        true-SE target attainment from 90-95% to 100% at unchanged modelled cost:
        pilot leaves are exact and also serve the final estimate.
        """
        divisor, cap = getattr(self, '_pilot_divisor', 64), getattr(self, '_pilot_cap', 32)
        return [min(len(p), max(self._pilot_size, min(cap, -(-len(p)//divisor)))) for p in populations]

    def _start_plan(self, target, mode='relative'):
        populations = [s[~self._known[s]] for s in self._strata]
        sizes = self._pilot_counts(populations)
        if target == 0 or not any(len(p) > n for p, n in zip(populations, sizes)):
            selected, stage = populations, 'terminal'
        else:
            selected = [self._pilot_rng.choice(p, n, replace=False) for p, n in zip(populations, sizes)]
            stage = 'pilot'
        self._pending = dict(stage=stage, target=target, target_mode=mode,
            populations=[p.tolist() for p in populations], selected=[p.tolist() for p in selected],
            done=[], planning={})

    def _plan(self, selected, sizes, residual, prediction=None):
        """Population-proportional terminal counts from pilot residuals.

        residual[s] is fine minus deterministic for the pilot leaves of each
        stratum. A supplied prediction (of the total correction) is kept, so
        candidate deterministic cutoffs are planned against the same target.
        """
        means, variances = [], []
        for s in selected:
            d = residual[s]
            means.append(d.mean(axis=0) if len(s) else np.zeros(len(self._energies)))
            variances.append(d.var(axis=0, ddof=1) if len(s) > 1 else np.zeros(len(self._energies)))
        means, variances = np.asarray(means), np.asarray(variances)
        pilot_variance = np.sum(sizes[:, None]**2*variances/np.maximum(1, [len(s) for s in selected])[:, None], axis=0)
        # Unresolved zero pilot variance does not certify a zero tail: census
        # that stratum. A sign-uncertain/near-zero total uses a full census.
        forced = (sizes <= 2) | np.any(variances <= 0, axis=1)
        relative = self._pending.get('target_mode', 'relative') == 'relative'
        # A relative target is ill-defined for a sign-uncertain total; an
        # absolute target in hartree does not need that census.
        if relative and np.any(abs(prediction) <= self._near_zero_sigmas*np.sqrt(pilot_variance)):
            forced[:] = True
        counts = np.where(forced, sizes, np.minimum(sizes, 2))
        # Keep the tested population-proportional allocation, with a monotone
        # integer schedule. Pilot variances only choose the overall budget.
        target2 = ((self._pending['target']*abs(prediction))**2 if relative
                   else np.full_like(prediction, self._pending['target']**2))
        def predicted_variance():
            return np.sum((sizes*(sizes-counts)/np.maximum(counts, 1))[:, None]*variances, axis=0)
        while np.any(self._sd_margin**2*predicted_variance() > target2) and np.any(counts < sizes):
            h = np.argmax(np.where(counts < sizes, sizes/(counts+1), -1))
            counts[h] += 1
        # Choose exact completion before the terminal draw if little work would
        # be saved. This is a planning decision, never an observed-SE fallback.
        if counts.sum() >= self._census_fraction*sizes.sum():
            counts = sizes.copy()
        return counts, np.sqrt(predicted_variance()), means

    _adaptive_cutoff = True
    _work_counters = ('generation_worker_ns', 'sort_worker_ns', 'contraction_worker_ns', 'count_worker_ns')
    _cutoff_step = 3.
    _cutoff_levels = 4
    _cutoff_gain = .9

    def _fine_cost_model(self, pilot, weight):
        """Predicted fine CSFs of every leaf from its deterministic CSF count.

        A stratum-weighted ratio estimator: fine CSFs per deterministic CSF of
        the pilot, weighted by N_h/n_h, times each leaf's known deterministic
        count. Leaves without deterministic CSFs take the pilot mean of such
        leaves (usually zero). Offline on ozone/aug-cc-pVTZ it is unbiased with
        about 13% spread; a log-scale power law was 50% high.
        """
        d = self._deterministic_csfs.astype(float)
        f, dp, w = self._fine_csfs[pilot].astype(float), d[pilot], weight[pilot]
        zero = f[dp == 0]
        zero_cost = zero.mean() if len(zero) else 0.
        denominator = float(np.dot(w, dp))
        if denominator <= 0:
            return np.full(len(d), f.mean() if len(f) else 0.)
        return np.where(d > 0, float(np.dot(w, f))/denominator*d, zero_cost)

    def _sampling_seconds(self, populations, counts):
        """Predicted fine time of a terminal allocation over its populations.

        Native worker time per fine CSF comes from the pilot. It is converted
        to wall time with the parallel efficiency of the complete deterministic
        pass: small pilot batches run far less efficiently than terminal ones.
        """
        if self._fine_work > 0 and self._pass_work > 0:
            rate = self._fine_work/max(1, self._fine_timed_csfs)*self._pass_seconds/self._pass_work
        else:
            rate = self._fine_seconds/max(1, self._fine_timed_csfs)
        cost = [self._predicted_fine[p].mean() if len(p) else 0. for p in populations]
        return rate*float(np.dot(counts, cost))

    def _choose_cutoff(self, selected, populations, sizes, counts, prediction):
        """Refine the deterministic cutoff when pilot probes predict a net gain.

        Candidate cutoffs eps/3, eps/9, ... are evaluated on the pilot leaves
        only. A candidate pass costs the measured pass time, scaled by the
        stratum-weighted pilot ratio of screened CSFs and by the measured
        growth of native work per screened CSF. Its pilot residuals plan the
        terminal allocation under the unchanged strata and target; per-leaf
        fine costs are predicted from deterministic CSF counts. The current
        pass is already paid for.
        """
        if self._fine_seconds <= 0 or self._pass_seconds <= 0:
            return False  # no timing information from this process to plan with
        pilot = np.sort(np.concatenate(selected))
        weight = np.zeros(len(self._paths))
        for stratum, chosen in zip(self._strata, selected):
            if len(chosen):
                weight[chosen] = len(stratum)/len(chosen)
        self._predicted_fine = self._fine_cost_model(pilot, weight)
        current = self.eps2_deterministic
        best = dict(eps=current, total=self._sampling_seconds(populations, counts), pass_seconds=0.)
        candidates = [dict(eps=current, sampling_seconds=best['total'], pass_seconds=0.)]
        eps, previous = current, self._pass_seconds
        if 2*previous >= best['total']:
            self.stats['cutoff_candidates'] = candidates
            self._notify('cutoff_choice', candidates=candidates, chosen=current, probe_seconds=0.)
            return False  # even an optimistic finer pass cannot pay for itself
        probe_seconds = 0.
        self._notify('cutoff_probing', pilot_leaves=len(pilot))
        def probe(cutoff):
            nonlocal probe_seconds
            before = dict(self._native_snapshot)
            tick = perf_counter()
            values, csfs, native_stats = self._native.prefix_enpt2_screened(pilot, cutoff)
            probe_seconds += perf_counter()-tick
            work = sum(native_stats.get(key, 0)-before.get(key, 0) for key in self._work_counters)
            self._record_native(native_stats)
            return np.asarray(values), np.asarray(csfs, dtype=float), work
        _, base_csfs, base_work = probe(current)
        base_rate = base_work/max(base_csfs.sum(), 1.)
        base_weighted = float(np.dot(weight[pilot], base_csfs))
        for _ in range(self._cutoff_levels):
            eps /= self._cutoff_step
            if 2*previous >= best['total']:
                break  # even an optimistic next pass cannot pay for itself
            values, csfs, work = probe(eps)
            # Stratum-weighted ratio of screened CSFs (about 8-11% spread
            # offline, versus 20% for an expansion estimate), times the
            # measured growth of native work per screened CSF.
            growth = (work/max(csfs.sum(), 1.))/base_rate if base_rate > 0 else 1.
            seconds = (self._pass_seconds*growth*float(np.dot(weight[pilot], csfs))/base_weighted
                       if base_weighted > 0 else self._pass_seconds*work/max(base_work, 1))
            residual = np.zeros_like(self._fine)
            residual[pilot] = self._fine[pilot]-values
            trial, _, _ = self._plan(selected, sizes, residual, prediction)
            sampling = self._sampling_seconds(populations, trial)
            candidates.append(dict(eps=eps, sampling_seconds=sampling, pass_seconds=seconds))
            if seconds+sampling < self._cutoff_gain*best['total']:
                best = dict(eps=eps, total=seconds+sampling, pass_seconds=seconds)
            # Keep probing while an optimistic finer pass could still pay: a
            # plan that is census-bound at several cutoffs need not improve at
            # the first step even when a finer one wins.
            previous = seconds
        self.stats['cutoff_probe_seconds'] = self.stats.get('cutoff_probe_seconds', 0.)+probe_seconds
        self.stats['cutoff_candidates'] = candidates
        self._notify('cutoff_choice', candidates=candidates, chosen=best['eps'], probe_seconds=probe_seconds)
        if best['eps'] != current:
            self._notify('rebaselining', eps2_deterministic=best['eps'])
            self._rebaseline(best['eps'])
        return best['eps'] != current

    def _rebaseline(self, eps):
        tick = perf_counter()
        profile, (baseline, minimum, positive, contributing, native_stats) = self._native.prefix_enpt2_rebaseline(eps)
        self._record_native(native_stats)
        seconds = perf_counter()-tick
        # Replace the deterministic diagnostics; fine-leaf diagnostics remain.
        self._minimum = np.minimum(self._minimum, minimum)
        self._positive = self._positive-self._deterministic_positive+positive
        self._contributing = self._contributing-self._deterministic_contributing+contributing
        self._deterministic_positive, self._deterministic_contributing = positive, contributing
        self._deterministic = np.asarray(profile)
        self._baseline = np.asarray(baseline)
        self._deterministic.flags.writeable = self._baseline.flags.writeable = False
        self._fine[~self._known] = self._deterministic[~self._known]
        d_csfs, _ = self._native.prefix_enpt2_csfs()
        self._deterministic_csfs = np.asarray(d_csfs, dtype=np.int64)
        self.stats.setdefault('eps2_deterministic_initial', self.eps2_deterministic)
        self.stats['cutoff_refinements'] = self.stats.get('cutoff_refinements', 0)+1
        self.stats['rebaseline_seconds'] = self.stats.get('rebaseline_seconds', 0.)+seconds
        self.eps2_deterministic = eps
        if self.eps2_deterministic_ratio is not None:
            self.eps2_deterministic_ratio = eps/self.eps_variational
        self.stats.update(eps2_deterministic=eps, eps2_deterministic_ratio=self.eps2_deterministic_ratio)
        self._pass_seconds = seconds
        self._identity = self._fingerprint()
        self._notify('rebaselined', eps2_deterministic=eps, deterministic_corrections=self._baseline.tolist(),
                     pass_seconds=seconds)

    def _finish_pilot(self):
        pending = self._pending
        selected = [np.asarray(p, dtype=np.intp) for p in pending['selected']]
        # Promote complete pilot blocks before defining the terminal population.
        known = self._known.copy()
        for s in selected:
            known[s] = True
        populations = [s[~known[s]] for s in self._strata]
        sizes = np.array([len(s) for s in populations])
        residual = self._fine-self._deterministic
        means = [residual[s].mean(axis=0) if len(s) else np.zeros(len(self._energies)) for s in selected]
        prediction = (self._deterministic.sum(axis=0)+residual[known].sum(axis=0)+sizes@np.asarray(means))
        counts, standard_errors, _ = self._plan(selected, sizes, residual, prediction)
        refined = False
        if (self._adaptive_cutoff and pending['target'] > 0 and self.eps2_deterministic_ratio is not None
                and (self.eps2_deterministic or 0) > 0):
            self._known = known  # pilot leaves are exact at every cutoff
            refined = self._choose_cutoff(selected, populations, sizes, counts, prediction)
        if refined:
            residual = self._fine-self._deterministic
            counts, standard_errors, _ = self._plan(selected, sizes, residual, prediction)
        selected = [self._rng.choice(p, n, replace=False) for p, n in zip(populations, counts)]
        planning = dict(pilot_prefixes=sum(len(s) for s in pending['selected']),
                        predicted_correction=prediction.tolist(),
                        predicted_standard_errors=standard_errors.tolist(),
                        terminal_counts=counts.tolist(), terminal_populations=sizes.tolist(),
                        eps2_deterministic=self.eps2_deterministic)
        if 'cutoff_candidates' in self.stats:
            planning['cutoff_candidates'] = self.stats['cutoff_candidates']
        self._known = known
        self._pending = dict(stage='terminal', target=pending['target'],
            target_mode=pending.get('target_mode', 'relative'),
            populations=[p.tolist() for p in populations], selected=[p.tolist() for p in selected],
            done=[], planning=planning)

    def _evaluate_pending(self):
        pending = self._pending
        ids = np.sort(np.concatenate([np.asarray(s, dtype=np.intp) for s in pending['selected']]))
        remaining = ids[~np.isin(ids, pending['done'])]
        # Evaluate the planned sample in a seeded random order, so completed
        # leaves are a random subset of every stratum's sample and partial
        # estimates are meaningful. The order has its own generator: neither
        # the sampling RNG nor any final value depends on it.
        order = np.random.default_rng([self.seed, self._epoch, len(ids), 0x5c5f]).permutation(len(ids))
        position = np.empty(len(ids), dtype=np.intp)
        position[order] = np.arange(len(ids))
        remaining = remaining[np.argsort(position[np.searchsorted(ids, remaining)], kind='stable')]
        # Each native call is an atomic completed-block barrier. Pending work
        # stays outside the starting deterministic cache until the plan commits.
        # About eight barriers per stage give regular partial estimates.
        active = int(self.stats.get('active_workers', 1))
        chunk = max(32, min(16*active, max(4*active, -(-len(remaining)//8))))
        for first in range(0, len(remaining), chunk):
            batch = np.sort(remaining[first:first+chunk])
            tick = perf_counter()
            before = dict(self._native_snapshot)
            values, (_, m, p, c, native_stats) = self._native.prefix_enpt2_evaluate(batch)
            self._fine_seconds += perf_counter()-tick
            self._fine_work += sum(native_stats.get(k, 0)-before.get(k, 0) for k in self._work_counters)
            self._fine[batch] = values
            _, counts = self._native.prefix_enpt2_csfs()
            self._fine_csfs[batch] = np.asarray(counts, dtype=np.int64)[batch]
            self._fine_timed_csfs += int(self._fine_csfs[batch].sum())
            pending['done'].extend(batch.tolist())
            self._minimum = np.minimum(self._minimum, m)
            self._positive = self._positive+p
            self._contributing = self._contributing+c
            self._record_native(native_stats)
            if getattr(self, '_progress', None) is not None:
                partial = self._partial_estimate()
                self._notify(pending['stage']+'_progress', **({} if partial is None else dict(
                    partial_corrections=partial[0].tolist(), partial_standard_errors=partial[1].tolist())))

    def _partial_estimate(self):
        """Stratified estimate from the completed part of the pending sample.

        Completed leaves are a random subset of each stratum's planned sample,
        hence themselves a simple random sample. Reported only once every
        stratum with planned draws has at least min(2, planned) completed.
        """
        pending = self._pending
        done = np.zeros(len(self._known), dtype=bool)
        done[pending['done']] = True
        selected = []
        for chosen in pending['selected']:
            chosen = np.asarray(chosen, dtype=np.intp)
            finished = chosen[done[chosen]] if len(chosen) else chosen
            if len(finished) < min(2, len(chosen)):
                return None
            selected.append(finished)
        populations = [np.asarray(p, dtype=np.intp) for p in pending['populations']]
        correction, covariance = _reduce(self._deterministic, self._fine, self._known, (populations, selected))
        if all(len(f) == len(p) for f, p in zip(selected, populations)):
            covariance = np.zeros_like(covariance)
        return correction, np.sqrt(np.maximum(0., np.diag(covariance)))

    def _record_native(self, native_stats):
        counters = ('prefix_evaluation_ns', 'prefix_evaluations', 'execution_tasks', 'transfer_visits',
                    'connection_records', 'prefix_source_checks', 'census_source_checks', 'execution_planning_ns', 'external_ranks', 'block_contractions',
                    'batch_splits', 'count_passes', 'count_visits', 'count_worker_ns', 'generation_worker_ns', 'sort_worker_ns',
                    'diagonal_prepare_worker_ns', 'diagonal_apply_worker_ns',
                    'external_occupations', 'diagonals', 'hash_collision_groups', 'contraction_worker_ns')
        for key in counters:
            self.stats[key] = self.stats.get(key, 0)+native_stats.get(key, 0)-self._native_snapshot.get(key, 0)
        if 'largest_execution_records' in native_stats:
            self.stats['largest_execution_records'] = max(self.stats.get('largest_execution_records',0),
                                                         native_stats['largest_execution_records'])
        self._native_snapshot = dict(native_stats)

    def screened_result(self):
        """Return the deterministic screened pass alone, without sampling.

        Couplings whose bound is below eps2_deterministic are dropped, so a
        positive cutoff gives a biased correction with no statistical error
        (precision_status 'screened'); a zero cutoff is exact ('complete').
        """
        with self._op._growth_lock:
            self._check()
            exact = self.eps2_deterministic == 0
            roots = len(self._energies)
            stats = dict(self.stats, seed=self.seed, relative_error=None,
                eps2_deterministic=self.eps2_deterministic, eps_variational=self.eps_variational,
                eps2_deterministic_ratio=self.eps2_deterministic_ratio, eps=self.eps2_deterministic,
                cached_prefixes=int(self._known.sum()), residual_prefixes=int((~self._known).sum()),
                terminal_sample_prefixes=0,
                diagnostics_scope='deterministic screened pass only',
                **self._count_summary())
            return ENPT2Result(self._energies.copy(), self._baseline.copy(), self._energies+self._baseline,
                self._baseline.copy(), np.zeros(roots), np.zeros((roots, roots)),
                'complete' if exact else 'screened', exact,
                self._minimum.copy(), self._positive.copy(), self._contributing.copy(), stats,
                estimator_design='deterministic-screened-prefix',
                external_csfs_per_leaf=self._fine_csfs.copy(),
                deterministic_external_csfs_per_leaf=self._deterministic_csfs.copy(),
                prefix_paths=self._paths)

    def estimate(self, *, relative_error=None, absolute_error=None):
        """Return one fixed terminal estimate and its measured precision status.

        With relative_error (default 0.002) every root must satisfy
        sigma/abs(PT2) <= relative_error; with absolute_error (hartree) every
        root must satisfy sigma <= absolute_error. Give at most one; zero
        requests a complete zero-cutoff census. Interrupted calls retain the
        selected experiment; call again with the same target to resume, or
        save_checkpoint() and restore it with prepare_enpt2(checkpoint=...).
        """
        mode, target = _target(relative_error, absolute_error)
        with self._op._growth_lock:
            self._check()
            if self._estimating:
                raise RuntimeError('an ENPT2 estimate is already running')
            if self._pending is not None and (self._pending['target'] != target or
                    self._pending.get('target_mode', 'relative') != mode):
                raise ValueError('resume the unfinished ENPT2 plan with its original precision target')
            self._estimating = True
            try:
                self._begin_reporting()
                if self._pending is None:
                    self._start_plan(target, mode)
                request = {mode+'_error': target}
                self._notify(self._pending['stage']+'_start', **request)
                self._evaluate_pending()
                if self._pending['stage'] == 'pilot':
                    if getattr(self, '_progress', None) is not None:
                        pilot_design = tuple([np.asarray(s, dtype=np.intp) for s in self._pending[key]]
                                             for key in ('populations', 'selected'))
                        pilot_value, pilot_cov = _reduce(self._deterministic, self._fine, self._known, pilot_design)
                        self._notify('pilot_complete', corrections=pilot_value.tolist(),
                            standard_errors=np.sqrt(np.maximum(0., np.diag(pilot_cov))).tolist(), diagnostics_only=True)
                    self._finish_pilot()
                    self._notify('terminal_plan', planning=self._pending['planning'], **request)
                    self._evaluate_pending()
                pending = self._pending
                design = tuple([np.asarray(s, dtype=np.intp) for s in pending[key]]
                               for key in ('populations', 'selected'))
                correction, covariance = _reduce(self._deterministic, self._fine, self._known, design)
                known = self._known.copy()
                for s in design[1]:
                    known[s] = True
                complete = bool(known.all())
                if complete:
                    correction = self._fine.sum(axis=0)
                    covariance.fill(0.)
                if not np.isfinite(correction).all() or not np.isfinite(covariance).all():
                    raise FloatingPointError('nonfinite ENPT2 prefix statistics')
                se = np.sqrt(np.maximum(0., np.diag(covariance)))
                ratios = np.divide(se, abs(correction), out=np.full_like(se, np.inf), where=correction != 0)
                if complete:
                    ratios.fill(0.)
                met = np.all(ratios <= target) if mode == 'relative' else np.all(se <= target)
                status = ('complete' if complete else 'unresolved_zero_variance' if np.any(se == 0)
                          else 'target_met' if met else 'precision_miss')
                stats = dict(self.stats, seed=self.seed, epoch_id=self._epoch+1,
                    relative_error=target if mode == 'relative' else None,
                    absolute_error=target if mode == 'absolute' else None,
                    relative_standard_errors=ratios.tolist(),
                    cached_prefixes=int(known.sum()), residual_prefixes=int((~known).sum()),
                    terminal_sample_prefixes=sum(len(s) for s in design[1]),
                    eps2_deterministic=self.eps2_deterministic,
                    eps_variational=self.eps_variational,
                    eps2_deterministic_ratio=self.eps2_deterministic_ratio, eps=0., planning=pending['planning'],
                    diagnostics_scope='deterministic pass and completed fine prefix evaluations',
                    **self._count_summary())
                result = ENPT2Result(self._energies.copy(), correction, self._energies+correction,
                    self._baseline.copy(), se, covariance, status, complete,
                    self._minimum.copy(), self._positive.copy(), self._contributing.copy(), stats,
                    external_csfs_per_leaf=self._fine_csfs.copy() if hasattr(self, '_fine_csfs') else None,
                    deterministic_external_csfs_per_leaf=self._deterministic_csfs.copy() if hasattr(self, '_deterministic_csfs') else None,
                    prefix_paths=self._paths if hasattr(self, '_paths') else ())
                self._notify('complete', corrections=correction.tolist(), standard_errors=se.tolist(),
                             precision_status=status, relative_standard_errors=ratios.tolist(),
                             baseline_corrections=self._baseline.tolist(), **request)
                self._known, self.stats = known, stats
                if complete and self._history and self._history[-1]['status'] == 'complete':
                    previous = self._history[-1]
                    previous['cached_repeats'] = previous.get('cached_repeats', 0)+1
                    previous['last_target'] = target
                else:
                    self._history.append(dict(target=target, target_mode=mode, status=status,
                                              planning=pending['planning']))
                self._epoch += 1
                self._pending = None
                return result
            finally:
                self._estimating = False
                self._end_reporting()

    def _fingerprint(self, *, _legacy=False):
        digest = hashlib.sha256(b'adaptive-cached-stratified-prefix-v2' if _legacy
                                else b'adaptive-cached-stratified-prefix-v3')
        context = dict(self._op.basis_context)
        context.pop('generation', None)  # construction history is not physical identity
        digest.update(json.dumps(context, sort_keys=True).encode())
        for label in self._op.labels(native=True):
            digest.update(label.encode()+b'\0')
        for value in (self._energies, self._coefficients, *self._op._integrals):
            array = np.asarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            if array.flags.c_contiguous:
                digest.update(memoryview(array).cast('B'))
            else:
                for block in np.nditer(array, flags=['external_loop', 'buffered', 'zerosize_ok'],
                        op_flags=['readonly'], order='C', buffersize=8192):
                    digest.update(block.tobytes())
        numerical = (self._op.ecore, self.denominator_tol, self.eps2_deterministic)
        if not _legacy:
            numerical += (self.eps_variational, self.eps2_deterministic_ratio)
        digest.update(str(numerical).encode())
        return digest.hexdigest()

    def save_checkpoint(self, path):
        """Atomically save a complete-block barrier, including unfinished plans."""
        with self._op._growth_lock:
            self._check()
            if self._estimating:
                raise RuntimeError('checkpoint requires a complete-block barrier')
            if self._fingerprint() != self._identity:
                raise ValueError('ENPT2 inputs changed during the live session')
            metadata = dict(schema='adaptive-cached-stratified-prefix-v3', identity=self._identity,
                seed=self.seed, epoch=self._epoch, eps2_deterministic=self.eps2_deterministic,
                eps_variational=self.eps_variational, eps2_deterministic_ratio=self.eps2_deterministic_ratio,
                pilot_rng=self._pilot_rng.bit_generator.state, production_rng=self._rng.bit_generator.state,
                pending=self._pending, history=self._history, stats=self.stats,
                strata=[s.tolist() for s in self._strata],
                policy=dict(pilot_size=self._pilot_size, pilot_divisor=self._pilot_divisor, pilot_cap=self._pilot_cap,
                    sd_margin=self._sd_margin,
                    census_fraction=self._census_fraction, near_zero_sigmas=self._near_zero_sigmas))
            path, temporary = Path(path), None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as output:
                    temporary = output.name
                    np.savez(output, metadata=json.dumps(metadata), paths=np.asarray(self._paths),
                        deterministic=self._deterministic, baseline=self._baseline, known=self._known, fine=self._fine,
                        fine_external_csfs=self._fine_csfs,
                        minimum=self._minimum, positive=self._positive, contributing=self._contributing)
                os.replace(temporary, path)
            finally:
                if temporary is not None and os.path.exists(temporary):
                    os.unlink(temporary)

    def _restore(self, saved):
        metadata = json.loads(str(saved['metadata']))
        if (metadata['identity'] != self._identity or saved['deterministic'].shape != self._deterministic.shape or
            saved['deterministic'].dtype != self._deterministic.dtype or
            not np.allclose(saved['deterministic'], self._deterministic, rtol=1e-12, atol=1e-13)):
            raise ValueError('ENPT2 checkpoint context mismatch')
        B, R = self._deterministic.shape
        strata = metadata['strata']
        covered = [i for s in strata for i in s]
        if sorted(covered) != list(range(B)) or any(not s for s in strata):
            raise ValueError('invalid ENPT2 checkpoint strata')
        if saved['baseline'].shape != (R,) or not np.isfinite(saved['baseline']).all():
            raise ValueError('invalid ENPT2 checkpoint baseline')
        for name, shape, dtype in [('known', (B,), bool), ('fine', (B, R), float),
            ('minimum', (R,), float), ('positive', (R,), self._positive.dtype),
            ('contributing', (R,), self._contributing.dtype)]:
            a = saved[name]
            if a.shape != shape or a.dtype != np.dtype(dtype):
                raise ValueError('invalid ENPT2 checkpoint array shape or dtype')
        if (not np.isfinite(saved['fine']).all() or np.isnan(saved['minimum']).any() or
            np.any(saved['minimum'] < 0)):
            raise ValueError('invalid ENPT2 checkpoint energies or diagnostics')
        policy = metadata['policy']
        pilot_size = _integer(policy['pilot_size'], 'checkpoint pilot_size')
        if (pilot_size < 2 or not np.isfinite([policy['sd_margin'], policy['census_fraction'],
                policy['near_zero_sigmas']]).all() or policy['sd_margin'] <= 0 or
                not 0 < policy['census_fraction'] <= 1 or policy['near_zero_sigmas'] < 0):
            raise ValueError('invalid ENPT2 checkpoint planning policy')
        if not 0 <= _integer(metadata['seed'], 'checkpoint seed') < 2**64 or _integer(metadata['epoch'], 'checkpoint epoch') < 0:
            raise ValueError('invalid ENPT2 checkpoint seed or epoch')
        pending = metadata['pending']
        if pending is not None:
            target = pending['target']
            if (pending['stage'] not in ('pilot', 'terminal') or not np.isfinite(target) or target < 0 or
                    pending.get('target_mode', 'relative') not in ('relative', 'absolute')):
                raise ValueError('invalid ENPT2 checkpoint plan')
            groups = pending['populations']
            if len(groups) != len(pending['selected']):
                raise ValueError('invalid ENPT2 checkpoint allocation')
            population = [i for group in groups for i in group]
            chosen = [i for group in pending['selected'] for i in group]
            if (len(set(population)) != len(population) or sorted(population) != np.flatnonzero(~saved['known']).tolist()
                or len(set(chosen)) != len(chosen) or len(set(pending['done'])) != len(pending['done'])
                or not set(pending['done']) <= set(chosen)):
                raise ValueError('invalid ENPT2 checkpoint sampling support')
            for population, chosen in zip(groups, pending['selected']):
                if not set(chosen) <= set(population) or (pending['stage'] == 'terminal' and len(chosen) < min(2, len(population))):
                    raise ValueError('invalid ENPT2 checkpoint stratum')
        pilot_rng, rng = np.random.default_rng(), np.random.default_rng()
        pilot_rng.bit_generator.state = metadata['pilot_rng']
        rng.bit_generator.state = metadata['production_rng']
        if 'fine_external_csfs' in saved:
            counts = saved['fine_external_csfs']
            if counts.shape != (B,) or counts.dtype != np.dtype(np.int64) or np.any(counts < -1):
                raise ValueError('invalid ENPT2 checkpoint CSF counts')
            self._fine_csfs = counts.copy()
        elif self.eps2_deterministic != 0:
            self._fine_csfs.fill(-1)
        rebuilt_minimum, rebuilt_positive, rebuilt_contributing = self._minimum, self._positive, self._contributing
        for name in ('known', 'fine', 'minimum', 'positive', 'contributing'):
            setattr(self, '_'+name, saved[name].copy())
        self._minimum = np.minimum(self._minimum, rebuilt_minimum)
        self._positive = self._positive+rebuilt_positive
        self._contributing = self._contributing+rebuilt_contributing
        self._deterministic, self._baseline = saved['deterministic'].copy(), saved['baseline'].copy()
        self._deterministic.flags.writeable = self._baseline.flags.writeable = False
        self._strata = [np.asarray(s, dtype=np.intp) for s in strata]
        self._pilot_rng, self._rng, self._pending = pilot_rng, rng, pending
        self._epoch, self._history, self.seed = metadata['epoch'], metadata['history'], metadata['seed']
        self._pilot_size, self._sd_margin = pilot_size, policy['sd_margin']
        # Checkpoints from before the scaled pilot planned with a fixed size.
        self._pilot_divisor = _integer(policy.get('pilot_divisor', 2**62), 'checkpoint pilot_divisor')
        self._pilot_cap = _integer(policy.get('pilot_cap', pilot_size), 'checkpoint pilot_cap')
        self._census_fraction, self._near_zero_sigmas = policy['census_fraction'], policy['near_zero_sigmas']
        # Rebuilding currently repeats the deterministic pass. Account for that work
        # and its diagnostics; checkpoint restoration is not free preparation.
        fresh = dict(self.stats)
        resources = {k: v for k, v in fresh.items() if 'bytes' in k or k in ('active_workers', 'rank_tile_rows')}
        self.stats = dict(metadata['stats'], **resources)
        for key in ('prefix_evaluation_ns', 'prefix_evaluations', 'execution_tasks', 'transfer_visits',
                    'connection_records', 'prefix_source_checks', 'census_source_checks', 'execution_planning_ns', 'external_ranks', 'block_contractions',
                    'batch_splits', 'count_passes', 'count_visits', 'count_worker_ns', 'generation_worker_ns', 'sort_worker_ns',
                    'diagonal_prepare_worker_ns', 'diagonal_apply_worker_ns',
                    'external_occupations', 'diagonals', 'hash_collision_groups',
                    'contraction_worker_ns', 'frontier_planning_ns'):
            self.stats[key] = self.stats.get(key, 0)+fresh.get(key, 0)
        self.stats['largest_execution_records'] = max(self.stats.get('largest_execution_records',0),
                                                     fresh.get('largest_execution_records',0))
        self.stats['checkpoint_rebuild_seconds'] = fresh['preparation_seconds']
        self.stats['preparation_seconds'] = self.stats.get('preparation_seconds', 0.)+fresh['preparation_seconds']
