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


def start_ratio(relative_error=None, absolute_error=None):
    """eps2_deterministic/eps_variational for a precision request.

    Tighter relative targets screen one or two ladder steps finer: 0.01 for
    tau >= 0.005, 0.01/3 for 0.001 <= tau < 0.005, 0.01/9 below. Offline, this
    matched or beat probing the cutoff after a pilot on ozone/aug-cc-pVTZ and
    benzene/cc-pVDZ at all three tested targets. Absolute targets, whose
    tightness relative to PT2 is unknown before the pass, use 0.01/3.
    """
    mode, target = _target(relative_error, absolute_error)
    if mode == 'absolute':
        return _EPS2_DETERMINISTIC_RATIO/3
    if target == 0 or target >= 5e-3:
        return _EPS2_DETERMINISTIC_RATIO
    return _EPS2_DETERMINISTIC_RATIO/(3 if target >= 1e-3 else 9)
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

    A screened deterministic pass covers every leaf. Sequential stratified
    sampling then evaluates leaves exactly, in a fixed random order within
    each stratum and in rounds that grow by half, until the margin-scaled
    standard error meets the target or every leaf is exact. The target is an
    estimated one-sigma bound, not an actual-error guarantee. Complete leaf
    energies are cached; successive results share this cache and must not be
    averaged as independent measurements. eps2_deterministic is a ratio of
    eps_variational (0.01 by default; see start_ratio). The selection
    threshold comes from the last HCI selection or an explicit
    eps_variational argument. Integrals must remain unchanged until close().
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
            self._coefficients = coefficients
            _, production_seed = np.random.SeedSequence(self.seed).spawn(2)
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
                         pass_seconds=self.stats.get('prefix_evaluation_ns', 0)/1e9)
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
                event.update(selected_total=int(sum(pending['counts'])), selected_completed=len(pending['done']),
                             sampling_population=int(sum(map(len, pending['populations']))),
                             sampling_round=int(pending['rounds'])+1)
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
                    values, (_, m, p, c, native_stats) = self._native.prefix_enpt2_evaluate(ids)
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
                self._minimum, self._positive, self._contributing = minimum, positive, contributing
                self.stats = stats
                self._epoch += 1
                return result
            except BaseException:
                self._rng.bit_generator.state = state
                raise
            finally:
                self._estimating = False

    # Sequential stratified sampling. The first round has today's pilot size
    # per stratum; each later round raises the total by _growth, shared in
    # proportion to stratum size. Sampling stops at the first round where
    # _sd_margin*sigma meets the target for every root. Offline, a margin of
    # 1.5 met the true target in every tested case; 1.0 did not.
    _pilot_size = 8
    _pilot_divisor = 64
    _pilot_cap = 32
    _sd_margin = 1.5
    _growth = 1.5

    def _pilot_counts(self, populations):
        """First-round leaves per stratum: max(8, min(32, ceil(N_h/64))), capped by N_h."""
        divisor, cap = self._pilot_divisor, self._pilot_cap
        return [min(len(p), max(self._pilot_size, min(cap, -(-len(p)//divisor)))) for p in populations]

    def _start_plan(self, target, mode='relative'):
        # One random order per stratum, fixed for the whole plan; the sample is
        # always a prefix of it, so samples of successive rounds are nested.
        populations = [self._rng.permutation(s[~self._known[s]]) for s in self._strata]
        counts = [len(p) for p in populations] if target == 0 else self._pilot_counts(populations)
        self._pending = dict(stage='sequential', target=target, target_mode=mode, rounds=0,
            populations=[p.tolist() for p in populations], counts=[int(n) for n in counts], done=[])

    def _sample(self):
        pending = self._pending
        populations = [np.asarray(p, dtype=np.intp) for p in pending['populations']]
        return populations, [p[:n] for p, n in zip(populations, pending['counts'])]

    def _unresolved(self, populations, selected):
        """Strata whose sampled residuals show no spread are not trusted to be exact."""
        unresolved = []
        for h, (population, chosen) in enumerate(zip(populations, selected)):
            if len(chosen) < len(population):
                residual = self._fine[chosen]-self._deterministic[chosen]
                if len(chosen) < 2 or np.all(np.ptp(residual, axis=0) == 0):
                    unresolved.append(h)
        return unresolved

    def _grow(self, unresolved, everywhere=True):
        """Next round: raise the total by _growth in proportion to stratum size and
        double the spread-free strata; if only those block the stop, finish them."""
        pending = self._pending
        sizes = np.array([len(p) for p in pending['populations']])
        counts = np.array(pending['counts'])
        total = sizes.sum()
        grown = counts.copy()
        if everywhere:
            goal = min(total, int(np.ceil(self._growth*counts.sum())))
            grown = np.minimum(sizes, np.maximum(counts, np.ceil(goal*sizes/total).astype(int)))
        for h in unresolved:
            # Once the error criterion holds, a stratum whose every sampled
            # residual is identical is finished outright rather than doubled
            # round by round; such leaves are cheap and rarely change the estimate.
            grown[h] = sizes[h] if not everywhere else min(sizes[h], max(grown[h], 2*counts[h]))
        pending['counts'] = [int(n) for n in grown]
        pending['rounds'] += 1

    def _evaluate_pending(self):
        """Evaluate the leaves of the current round not yet evaluated, in native batches."""
        pending = self._pending
        done = set(pending['done'])
        _, selected = self._sample()
        ids = np.sort(np.asarray([i for chosen in selected for i in chosen.tolist() if i not in done], dtype=np.intp))
        # Each native call is an atomic completed-block barrier. Pending work
        # stays outside the starting deterministic cache until the plan commits.
        chunk = max(32, 16*int(self.stats.get('active_workers', 1)))
        for first in range(0, len(ids), chunk):
            batch = ids[first:first+chunk]
            values, (_, m, p, c, native_stats) = self._native.prefix_enpt2_evaluate(batch)
            self._fine[batch] = values
            _, counts = self._native.prefix_enpt2_csfs()
            self._fine_csfs[batch] = np.asarray(counts, dtype=np.int64)[batch]
            pending['done'].extend(batch.tolist())
            self._minimum = np.minimum(self._minimum, m)
            self._positive = self._positive+p
            self._contributing = self._contributing+c
            self._record_native(native_stats)
            self._notify('sampling_progress')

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
        """Sample leaves sequentially until the precision target is met.

        With relative_error (default 0.002) every root must satisfy
        margin*sigma <= relative_error*abs(PT2); with absolute_error (hartree),
        margin*sigma <= absolute_error, where margin is 1.5. Give at most one;
        zero requests a complete zero-cutoff census. precision_status is
        'target_met', or 'complete' when every leaf ended up exact. Interrupted
        calls keep their progress; call again with the same target to resume,
        or save_checkpoint() and restore it with prepare_enpt2(checkpoint=...).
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
                self._notify('sampling_start', strata=len(self._strata), sd_margin=self._sd_margin, **request)
                while True:
                    self._evaluate_pending()
                    populations, selected = self._sample()
                    correction, covariance = _reduce(self._deterministic, self._fine, self._known,
                                                     (populations, selected))
                    if not np.isfinite(correction).all() or not np.isfinite(covariance).all():
                        raise FloatingPointError('nonfinite ENPT2 prefix statistics')
                    se = np.sqrt(np.maximum(0., np.diag(covariance)))
                    exhausted = all(len(c) == len(p) for c, p in zip(selected, populations))
                    goal = target*abs(correction) if mode == 'relative' else np.full_like(se, target)
                    unresolved = [] if exhausted else self._unresolved(populations, selected)
                    within = target > 0 and bool(np.all(self._sd_margin*se <= goal))
                    met = within and not unresolved
                    self._notify('round', partial_corrections=correction.tolist(),
                                 partial_standard_errors=([0.]*len(se) if exhausted else se.tolist()),
                                 stop=bool(met or exhausted), **request)
                    if met or exhausted:
                        break
                    # Spread-free strata alone grow without enlarging the rest.
                    self._grow(unresolved, everywhere=not within)
                pending = self._pending
                known = self._known.copy()
                for chosen in selected:
                    known[chosen] = True
                complete = bool(known.all())
                if complete:
                    correction = self._fine.sum(axis=0)
                    covariance.fill(0.)
                se = np.sqrt(np.maximum(0., np.diag(covariance)))
                ratios = np.divide(se, abs(correction), out=np.full_like(se, np.inf), where=correction != 0)
                if complete:
                    ratios.fill(0.)
                status = 'complete' if complete else 'target_met'
                sampling = dict(rounds=int(pending['rounds'])+1, sd_margin=self._sd_margin, growth=self._growth,
                                sampled_leaves=[int(len(c)) for c in selected],
                                stratum_sizes=[int(len(p)) for p in populations])
                stats = dict(self.stats, seed=self.seed, epoch_id=self._epoch+1,
                    relative_error=target if mode == 'relative' else None,
                    absolute_error=target if mode == 'absolute' else None,
                    relative_standard_errors=ratios.tolist(),
                    cached_prefixes=int(known.sum()), residual_prefixes=int((~known).sum()),
                    terminal_sample_prefixes=sum(len(c) for c in selected),
                    eps2_deterministic=self.eps2_deterministic,
                    eps_variational=self.eps_variational,
                    eps2_deterministic_ratio=self.eps2_deterministic_ratio, eps=0., sampling=sampling,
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
                             baseline_corrections=self._baseline.tolist(), rounds=sampling['rounds'], **request)
                self._known, self.stats = known, stats
                if complete and self._history and self._history[-1]['status'] == 'complete':
                    previous = self._history[-1]
                    previous['cached_repeats'] = previous.get('cached_repeats', 0)+1
                    previous['last_target'] = target
                else:
                    self._history.append(dict(target=target, target_mode=mode, status=status, sampling=sampling))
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
                production_rng=self._rng.bit_generator.state,
                pending=self._pending, history=self._history, stats=self.stats,
                strata=[s.tolist() for s in self._strata],
                policy=dict(design='sequential', pilot_size=self._pilot_size, pilot_divisor=self._pilot_divisor,
                    pilot_cap=self._pilot_cap, sd_margin=self._sd_margin, growth=self._growth))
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
        if not 0 <= _integer(metadata['seed'], 'checkpoint seed') < 2**64 or _integer(metadata['epoch'], 'checkpoint epoch') < 0:
            raise ValueError('invalid ENPT2 checkpoint seed or epoch')
        pending = metadata['pending']
        sequential = policy.get('design') == 'sequential'
        if pending is not None and not sequential:
            # An unfinished pilot/terminal plan from the earlier planner: its
            # exact leaves are kept (they are in 'known'); sampling restarts.
            pending = None
            metadata['stats']['checkpoint_discarded_plan'] = True
        if sequential:
            pilot_size = _integer(policy['pilot_size'], 'checkpoint pilot_size')
            margin, growth = policy['sd_margin'], policy['growth']
            if pilot_size < 2 or not np.isfinite([margin, growth]).all() or margin <= 0 or growth <= 1:
                raise ValueError('invalid ENPT2 checkpoint sampling policy')
        if pending is not None:
            target = pending['target']
            if (pending.get('stage') != 'sequential' or not np.isfinite(target) or target < 0 or
                    pending.get('target_mode', 'relative') not in ('relative', 'absolute')):
                raise ValueError('invalid ENPT2 checkpoint plan')
            groups, counts = pending['populations'], pending['counts']
            population = [i for group in groups for i in group]
            sampled = {i for group, n in zip(groups, counts) for i in group[:n]}
            if (len(groups) != len(counts) or any(not 0 <= n <= len(g) for g, n in zip(groups, counts))
                    or len(set(population)) != len(population)
                    or sorted(population) != np.flatnonzero(~saved['known']).tolist()
                    or len(set(pending['done'])) != len(pending['done']) or not set(pending['done']) <= sampled):
                raise ValueError('invalid ENPT2 checkpoint sampling support')
        rng = np.random.default_rng()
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
        self._rng, self._pending = rng, pending
        self._epoch, self._history, self.seed = metadata['epoch'], metadata['history'], metadata['seed']
        if sequential:
            self._pilot_size, self._sd_margin, self._growth = pilot_size, margin, growth
            self._pilot_divisor = _integer(policy['pilot_divisor'], 'checkpoint pilot_divisor')
            self._pilot_cap = _integer(policy['pilot_cap'], 'checkpoint pilot_cap')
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
