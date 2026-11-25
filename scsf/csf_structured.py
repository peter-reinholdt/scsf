"""Exact structured CSF products with explicit operator-link factorizations."""
from dataclasses import dataclass
import os
from threading import RLock
from time import perf_counter
import numpy as np
from .csf import csf_wfn, _integer, _limit
from .config import get_num_threads
from .integrals import BlockPackedHamiltonian, Hamiltonian, PackedHamiltonian
from .rdm import BlockRDM2


@dataclass(frozen=True)
class ENPT2Result:
    """State-specific energy corrections and denominator diagnostics in hartree."""

    variational_energies: np.ndarray
    corrections: np.ndarray
    corrected_energies: np.ndarray
    minimum_abs_denominators: np.ndarray
    positive_denominator_counts: np.ndarray
    contributing_csfs: np.ndarray
    eps: float
    denominator_tol: float
    stats: dict


@dataclass(frozen=True)
class SemistochasticENPT2Result:
    """Fine-cutoff energy estimates and their sampling uncertainty in hartree."""

    variational_energies: np.ndarray
    corrections: np.ndarray
    corrected_energies: np.ndarray
    coarse_corrections: np.ndarray
    standard_errors: np.ndarray
    covariance: np.ndarray
    evaluated_minimum_abs_denominators: np.ndarray
    sampled_prefixes: np.ndarray
    batch_differences: np.ndarray
    batch_population: int
    prefix_depth: int
    seed: int
    eps: float
    eps_coarse: float
    denominator_tol: float
    stats: dict
    comb_estimates: np.ndarray | None = None


class csf_structured_op:
    """Exact electronic Hamiltonian products in an arbitrary selected CSF space.

    The available kernels are N−2, CIH, N−1 and particle–hole. The
    operator stores selected occupation blocks and applies the electronic
    Hamiltonian without assembling its off-diagonal matrix. Dense and eightfold-packed
    integrals use the same interface.

    The shared memory budget covers native kernel metadata, coefficients,
    caches, HCI transfer tables and product arrays. N−2 supports private
    outputs and owner gather.
    """
    kernels = ('nminus2', 'cih', 'nminus1', 'particle-hole')

    def __init__(self, ham, wfn, *, strategy='nminus2', nthreads=None, max_mem=None,
                 worker_cpus=None, pair_accumulation=None, cih_slot_sweep=False,
                 incremental_removals=True, ordered_hci=True):
        if not isinstance(wfn, csf_wfn):
            raise TypeError('csf_structured_op requires csf_wfn')
        if strategy not in self.kernels:
            raise ValueError('unknown Hamiltonian kernel')
        if cih_slot_sweep and strategy != 'cih':
            raise ValueError('cih_slot_sweep requires the CIH kernel')
        self.cih_slot_sweep = bool(cih_slot_sweep)
        self.incremental_removals = bool(incremental_removals)
        if pair_accumulation is None:
            pair_accumulation = 'private' if strategy == 'nminus2' else 'gather'
        if pair_accumulation not in ('gather', 'private') or (pair_accumulation == 'private' and strategy != 'nminus2'):
            raise ValueError("pair_accumulation must be 'gather', or 'private' for nminus2")
        compact = isinstance(ham, PackedHamiltonian)
        if not compact and not isinstance(ham, Hamiltonian):
            raise TypeError('expected dense or packed Hamiltonian integrals')
        if ham.nbasis != wfn.nbasis:
            raise ValueError('Hamiltonian and CSF orbital counts must match')
        if wfn.symmetry is not None and wfn.symmetry != ham.symmetry:
            raise ValueError('wavefunction and Hamiltonian orbital irreps must match')
        self.nthreads = get_num_threads() if nthreads is None else _integer(nthreads, 'nthreads')
        if not 1 <= self.nthreads <= 256:
            raise ValueError('nthreads must be between 1 and 256')
        self.worker_cpus = tuple(_integer(v, 'worker CPU') for v in (() if worker_cpus is None else worker_cpus))
        if self.worker_cpus and (len(self.worker_cpus) != self.nthreads or
                len(set(self.worker_cpus)) != self.nthreads or not hasattr(os, 'sched_getaffinity') or
                not set(self.worker_cpus) <= os.sched_getaffinity(0)):
            raise ValueError('worker_cpus must contain one distinct allowed CPU per worker')
        self.max_mem = _limit(max_mem, 'max_mem')
        if self.max_mem < 0:
            raise ValueError('max_mem must be nonnegative')
        self.strategy, self._ham = strategy, ham
        self.pair_accumulation = pair_accumulation
        self.ordered_hci = bool(ordered_hci)
        self.ecore = ham.ecore
        self._symmetry = ham.symmetry
        self._target_irrep = wfn.target_irrep
        self._integrals = (ham.one_mo, ham.packed_eri if compact else ham.two_mo)
        self._growth_lock = RLock()
        self._rdm_cache = None
        self._sector = (wfn.nbasis, wfn.nelec, wfn.two_s)
        self._settings = self._config()
        start = perf_counter()
        self._state = self._construct(wfn._occupation_basis(self.symmetry))
        self.setup_seconds = perf_counter()-start
        self.last_product_stats = {}

    def _config(self):
        return (self.strategy, self.nthreads, self.max_mem, self.worker_cpus,
                self.pair_accumulation, self.cih_slot_sweep, self.incremental_removals, self.ordered_hci)

    def _construct(self, basis, previous=None):
        from . import _csf
        def construct():
            return _csf._StructuredHamiltonian(*self._integrals, basis, self.kernels.index(self.strategy), self.nthreads,
                self.max_mem, self.worker_cpus, self.pair_accumulation == 'private', None,
                previous, self.incremental_removals, self.cih_slot_sweep,
                isinstance(self._ham, BlockPackedHamiltonian), self.ordered_hci)
        try:
            try:
                native = construct()
            except _csf.BudgetError:
                if previous is None or not previous.release_optional_hci_tables():
                    raise
                native = construct()
        except _csf.BudgetError as exc:
            raise _csf.BudgetError(f'{self.strategy} setup with max-mem={self.max_mem} bytes: {exc}') from None
        return basis, native, basis.public_rows

    @property
    def shape(self):
        size = len(self._state[0])
        return size, size

    dtype = np.dtype(float)
    symmetry = property(lambda self: self._symmetry)
    target_irrep = property(lambda self: self._target_irrep)

    @property
    def basis_context(self):
        context = dict(nbasis=self._sector[0], nelec=self._sector[1], two_s=self._sector[2],
                       phase_convention='cg-real-alpha-beta-v1', generation=self._state[0].info['generation'])
        if self.symmetry is not None:
            context.update(symmetry=self.symmetry._encode(), target_irrep=self.target_irrep)
        return context

    @property
    def product_info(self):
        return dict(strategy=self.strategy, nthreads=self.nthreads, worker_cpus=self.worker_cpus,
                    pair_accumulation=self.pair_accumulation, **self._state[1].info)

    def labels(self, *, native=False):
        """Iterate basis labels on demand in public or native row order."""
        basis = self._state[0]
        lookup = basis.native_label if native else basis.public_label
        return (lookup(row) for row in range(len(basis)))

    def native_labels(self, rows):
        """Get labels for specific native rows without enumerating the space."""
        lookup = self._state[0].native_label
        return tuple(lookup(int(row)) for row in rows)

    def with_basis(self, wfn, *, concurrent=False):
        """Construct an independent operator on related CSFs."""
        max_mem = self.max_mem
        if concurrent:
            self._state[1].release_product_workspace()
            max_mem -= self.product_info['tracked_memory_bytes']
        return type(self)(self._ham, wfn, strategy=self.strategy, nthreads=self.nthreads,
            worker_cpus=self.worker_cpus, max_mem=max_mem, pair_accumulation=self.pair_accumulation,
            cih_slot_sweep=self.cih_slot_sweep, incremental_removals=self.incremental_removals,
            ordered_hci=self.ordered_hci)

    def to_native_order(self, values):
        """Convert a public-order vector or column block to native order."""
        basis, _, rows = self._state
        values = np.asarray(values)
        if values.ndim not in (1, 2) or len(values) != len(basis):
            raise ValueError('expected one public row per CSF')
        if not rows.size:
            return values
        reordered = np.empty_like(values)
        reordered[rows] = values
        return reordered

    def diagonal(self):
        _, native, rows = self._state
        diagonal = native.diagonal()
        return diagonal[rows] if rows.size else diagonal

    def native_diagonal(self):
        return self._state[1].diagonal()

    def _matmat(self, x, *, canonical):
        if self._settings != self._config():
            raise ValueError('rebuild the operator to change structured settings')
        if np.iscomplexobj(x):
            raise TypeError('structured products require real coefficients')
        x = np.asarray(x, dtype=float, order='C')
        basis, native, rows = self._state
        size = len(basis)
        if x.ndim != 2 or x.shape[0] != size or not np.all(np.isfinite(x)):
            raise ValueError('trial block must be finite with shape (basis, columns)')
        permuted = not canonical and rows.size
        if permuted:
            reordered = np.empty_like(x)
            reordered[rows] = x
            x = reordered
        result, stats = native.apply(x)
        self.last_product_stats = dict(stats)
        return result[rows] if permuted else result

    def matmat(self, x):
        return self._matmat(x, canonical=False)

    def native_matmat(self, x):
        return self._matmat(x, canonical=True)

    def _enpt2(self, energies, coefficients, eps, denominator_tol, screening, *, canonical, sampling=None):
        if np.iscomplexobj(coefficients) or np.iscomplexobj(energies):
            raise TypeError('ENPT2 requires real energies and coefficients')
        if screening not in ('strict', 'block'):
            raise ValueError("ENPT2 screening must be 'strict' or 'block'")
        energies = np.asarray(energies, dtype=float, order='C')
        coefficients = np.asarray(coefficients, dtype=float, order='C')
        if energies.ndim == 0:
            energies = energies.reshape(1)
        if coefficients.ndim == 1:
            coefficients = coefficients[:, None]
        eps, denominator_tol = float(eps), float(denominator_tol)
        with self._growth_lock:
            if self._settings != self._config():
                raise ValueError('rebuild the operator to change structured settings')
            basis, native, rows = self._state
            if (energies.ndim != 1 or not energies.size or
                    coefficients.shape != (len(basis), energies.size)):
                raise ValueError('expected one energy per coefficient column and one row per CSF')
            if not canonical and rows.size:
                permuted = np.empty_like(coefficients)
                permuted[rows] = coefficients
                coefficients = permuted
            if sampling is None:
                corrections, minimum, positive, counts, stats = native.enpt2(
                    energies, coefficients, self.ecore, eps, denominator_tol, screening == 'block')
            else:
                eps_coarse, samples, depth, seed, comb_replicates = sampling
                coarse, evaluated, minimum, prefixes, differences, stats, *comb = native.semistochastic_enpt2(
                    energies, coefficients, self.ecore, eps_coarse, eps, denominator_tol,
                    screening == 'block', samples, depth, seed, comb_replicates)
        if sampling is None:
            return ENPT2Result(energies.copy(), corrections, energies+corrections, minimum,
                               positive, counts, eps, denominator_tol, dict(stats))
        population, draws = int(stats.get('batch_population', 0)), len(prefixes)
        estimates = comb[0] if comb else None
        if estimates is not None and len(estimates):
            mean = estimates.mean(axis=0)
            centered = estimates-mean
            corrections = coarse+mean
            covariance = (centered.T @ centered)/(len(estimates)*(len(estimates)-1))
        elif draws == population:
            corrections = evaluated
            covariance = np.zeros((energies.size, energies.size))
        else:
            mean = differences.mean(axis=0)
            centered = differences-mean
            corrections = coarse+population*mean
            # Sample-mean covariance for uniform sampling without replacement,
            # including the finite-population correction and total scaling.
            covariance = (population*(population-draws)/(draws*(draws-1)))*(centered.T @ centered)
        if not np.all(np.isfinite(corrections)) or not np.all(np.isfinite(covariance)):
            raise ValueError('nonfinite semistochastic ENPT2 estimate')
        return SemistochasticENPT2Result(
            energies.copy(), corrections, energies+corrections, coarse, np.sqrt(covariance.diagonal()),
            covariance, minimum, prefixes, differences, population, depth, seed, eps, eps_coarse,
            denominator_tol, dict(stats), estimates)

    def enpt2(self, energies, coefficients, *, eps=0., denominator_tol=1e-10, screening='block'):
        """Compute deterministic ENPT2 from normalized Ritz vectors in public CSF order.

        Pass total variational energies including ecore. Coefficients can be a
        vector or a block with one root per column. The independent heat-bath
        cutoff admits occupation pairs and includes all their signed
        contributions by default. With strict screening it applies to each
        signed CSF-pair contribution.
        A contributing denominator within denominator_tol raises ValueError.
        A root with no contributing external CSFs has an infinite minimum.
        """
        return self._enpt2(energies, coefficients, eps, denominator_tol, screening, canonical=False)

    def native_enpt2(self, energies, coefficients, *, eps=0., denominator_tol=1e-10, screening='block'):
        """Compute ENPT2 with coefficient rows in native occupation-block order."""
        return self._enpt2(energies, coefficients, eps, denominator_tol, screening, canonical=True)

    def _semistochastic_enpt2(self, energies, coefficients, eps, eps_coarse, sample_batches,
                            prefix_depth, seed, denominator_tol, screening, comb_replicates, *, canonical):
        eps, eps_coarse = float(eps), float(eps_coarse)
        if not (0 <= eps <= eps_coarse < np.inf):
            raise ValueError('require finite ENPT2 cutoffs with 0 <= eps <= eps_coarse')
        samples = _integer(sample_batches, 'sample_batches')
        if not 2 <= samples <= _limit(None, 'sample_batches'):
            raise ValueError('sample_batches must be at least two and fit the native index type')
        orbitals = self._sector[0]
        depth = min(6, orbitals) if prefix_depth is None else _integer(prefix_depth, 'prefix_depth')
        if not 0 <= depth <= min(13, orbitals):
            raise ValueError('prefix_depth must be between zero and min(13, nbasis)')
        seed = _integer(seed, 'seed')
        if not 0 <= seed < 2**64:
            raise ValueError('seed must fit an unsigned 64-bit integer')
        replicas = 0 if comb_replicates is None else _integer(comb_replicates, 'comb_replicates')
        if comb_replicates is not None and not 2 <= replicas <= samples:
            raise ValueError('comb_replicates must be between two and sample_batches')
        return self._enpt2(energies, coefficients, eps, denominator_tol, screening,
                           canonical=canonical, sampling=(eps_coarse, samples, depth, seed, replicas))

    def semistochastic_enpt2(self, energies, coefficients, *, eps, eps_coarse, sample_batches=64,
                           prefix_depth=None, seed=0, denominator_tol=1e-10, screening='block', comb_replicates=None):
        """Estimate fine-cutoff ENPT2 using coefficients in public CSF order.

        Sample occupation prefixes without replacement and add the estimated
        fine-minus-coarse total to the exact coarse correction. The same
        prefixes are used for all roots. A complete sample or equal cutoffs
        give the deterministic result with zero sampling uncertainty.
        Set comb_replicates to use independent weighted combs with exact
        pilot prefixes. sample_batches then budgets requests before caching.
        """
        return self._semistochastic_enpt2(energies, coefficients, eps, eps_coarse, sample_batches,
                                         prefix_depth, seed, denominator_tol, screening, comb_replicates,
                                         canonical=False)

    def native_semistochastic_enpt2(self, energies, coefficients, *, eps, eps_coarse, sample_batches=64,
                                  prefix_depth=None, seed=0, denominator_tol=1e-10, screening='block',
                                  comb_replicates=None):
        """Estimate ENPT2 with coefficient rows in native occupation-block order."""
        return self._semistochastic_enpt2(energies, coefficients, eps, eps_coarse, sample_batches,
                                         prefix_depth, seed, denominator_tol, screening, comb_replicates,
                                         canonical=True)

    def select_hci(self, weights, eps, *, selection_unit='csf', stop_growth_fraction=0.):
        """Grow with strict HCI using absolute native-row weights.

        Return the old-to-new row map and statistics. An empty map represents
        an unchanged prefix. Publish after the new operator is ready.
        Skip growth when the proposed CSF count is at most this fraction of
        the current dimension. The statistics distinguish proposed and added CSFs.
        """
        if np.iscomplexobj(weights):
            raise TypeError('HCI weights must be real')
        weights = np.asarray(weights, dtype=float, order='C')
        if not 0. <= stop_growth_fraction <= 1.:
            raise ValueError('stop_growth_fraction must be in [0, 1]')
        with self._growth_lock:
            if self._settings != self._config():
                raise ValueError('rebuild the operator to change structured settings')
            if selection_unit not in ('csf', 'configuration'):
                raise ValueError('selection_unit must be csf or configuration')
            old = self._state[1]
            complete = selection_unit == 'configuration'
            if complete:
                info = old.info
                if info['configurations'] != info['complete_configurations']:
                    raise ValueError('configuration selection requires a complete starting space')
            basis, remap, stats = old.select_hci(weights, eps, complete, stop_growth_fraction)
            if basis is not None:
                start = perf_counter()
                replacement = self._construct(basis, previous=old)
                constructed = perf_counter()
                replacement[1].reuse_diagonal(old, remap)
                ready = perf_counter()
                stats['replacement_ns'] = round((constructed-start)*1e9)
                stats['diagonal_reuse_ns'] = round((ready-constructed)*1e9)
                self._state = replacement
                self._rdm_cache = None
                self.setup_seconds = perf_counter()-start
                self.last_product_stats = {}
        return remap, dict(stats)

    @staticmethod
    def _rdm_vector(coefficients):
        if np.iscomplexobj(coefficients):
            raise TypeError('density matrix coefficients must be real')
        return np.asarray(coefficients, dtype=float, order='C')

    def _rdm_budgets(self, output, links, workspace):
        budgets = (output, self.max_mem if links is None else links,
                   self.max_mem if workspace is None else workspace)
        budgets = tuple(_integer(value, 'density matrix budget') for value in budgets)
        if min(budgets) < 0:
            raise ValueError('density matrix budgets must be nonnegative')
        return budgets

    def native_rdm1(self, coefficients):
        """Return the spin-free 1-RDM of a real native-row coefficient vector."""
        return self._state[1].rdm1(self._rdm_vector(coefficients))

    def native_transition_rdm1(self, bra, ket):
        """Return spin-free <bra|E_pq|ket> for real vectors in native row order."""
        return self._state[1].transition_rdm1(self._rdm_vector(bra), self._rdm_vector(ket))

    def native_rdm2(self, coefficients, *, max_output_bytes=256*1024**2,
                    max_link_bytes=None, max_workspace_bytes=None, layout='dense'):
        """Return the spin-free 2-RDM in physicist order for a real native-row vector."""
        x = self._rdm_vector(coefficients)
        return self.native_transition_rdm2(x, x, max_output_bytes=max_output_bytes,
                                           max_link_bytes=max_link_bytes,
                                           max_workspace_bytes=max_workspace_bytes, layout=layout)

    def native_transition_rdm2(self, bra, ket, *, max_output_bytes=256*1024**2,
                               max_link_bytes=None, max_workspace_bytes=None, layout='dense'):
        """Return <bra|a†_p a†_r a_s a_q|ket>, spin-summed and indexed [p,r,q,s].

        Both coefficient vectors must be real and use the operator's native row order.
        """
        budgets = self._rdm_budgets(max_output_bytes, max_link_bytes, max_workspace_bytes)
        bra, ket = self._rdm_vector(bra), self._rdm_vector(ket)
        native = self._state[1]
        if layout == 'dense':
            return native.transition_rdm2(bra, ket, *budgets)
        if layout == 'blocks':
            _, two, stats = native.block_rdms(bra, ket, False, *budgets)
            return self._block_rdm(two, stats)
        raise ValueError("density layout must be 'dense' or 'blocks'")

    def _block_rdm(self, values, stats):
        return BlockRDM2(self._sector[0], self.symmetry, values, stats['transfer_irreps'])

    def native_density_energy(self, coefficients, ket=None, *, include_ecore=False,
                              max_link_bytes=None, max_workspace_bytes=None, return_stats=False):
        """Contract a real state or transition density with the Hamiltonian."""
        bra = self._rdm_vector(coefficients)
        ket = bra if ket is None else self._rdm_vector(ket)
        _, links, workspace = self._rdm_budgets(0, max_link_bytes, max_workspace_bytes)
        energy, stats = self._state[1].density_energy(bra, ket, links, workspace)
        if include_ecore:
            energy += self.ecore * np.dot(bra, ket)
        return (energy, dict(stats)) if return_stats else energy

    def native_rdms(self, coefficients, *, max_output_bytes=256*1024**2,
                    max_link_bytes=None, max_workspace_bytes=None, cache=False, layout='dense'):
        """Return spin-free 1- and 2-RDMs of a real native-row vector and memory counters.

        The 2-RDM uses the same physicist order as the Hamiltonian, so its
        two-electron energy contribution is `0.5 * np.sum(two * two_rdm)`.
        Both density matrices scale with the squared norm of the input.
        With `cache=True` the last request for the current space is retained.
        Returned arrays can be modified independently of the cache.
        """
        if layout not in ('dense', 'blocks'):
            raise ValueError("density layout must be 'dense' or 'blocks'")
        x = self._rdm_vector(coefficients)
        budgets = self._rdm_budgets(max_output_bytes, max_link_bytes, max_workspace_bytes)
        def build(native):
            return (native.rdms(x, *budgets) if layout == 'dense'
                    else native.block_rdms(x, x, True, *budgets))

        def result(one, two, stats):
            return one, self._block_rdm(two, stats) if layout == 'blocks' else two, stats

        if not cache:
            return result(*build(self._state[1]))
        with self._growth_lock:
            native = self._state[1]
            entry = self._rdm_cache
            limits = (budgets, layout)
            if entry is not None:
                prior, previous_limits, saved, one, two, stats = entry
                if prior is native and previous_limits == limits and np.array_equal(x, saved):
                    return result(one.copy(), two.copy(), dict(stats, cache_hit=1))
            one, two, stats = build(native)
            self._rdm_cache = native, limits, x.copy(), one.copy(), two.copy(), stats.copy()
            return result(one, two, dict(stats, cache_hit=0))

    def matvec(self, x):
        if np.iscomplexobj(x):
            raise TypeError('structured products require real coefficients')
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.size != self.shape[0]:
            raise ValueError('trial vector must have shape (basis,)')
        return self.matmat(x[:, None])[:, 0]

    __call__ = matvec

    def update(self, ham, wfn):
        if not isinstance(wfn, csf_wfn):
            raise TypeError('csf_structured_op requires csf_wfn')
        if self._settings != self._config():
            raise ValueError('rebuild the operator to change structured settings')
        if (ham is not self._ham or (wfn.nbasis, wfn.nelec, wfn.two_s) != self._sector
                or wfn.target_irrep != self.target_irrep
                or (wfn.symmetry is not None and wfn.symmetry != self.symmetry)):
            raise ValueError('updated operator must retain Hamiltonian and CSF sector')
        with self._growth_lock:
            size = self.shape[0]
            if len(wfn) < size or any(label != wfn[i] for i, label in enumerate(self.labels())):
                raise ValueError('updates must append to the original CSF order')
            if len(wfn) == size:
                return
            start = perf_counter()
            self._state = self._construct(wfn._occupation_basis(self.symmetry), previous=self._state[1])
            self._rdm_cache = None
            self.setup_seconds = perf_counter()-start
            self.last_product_stats = {}

    def append_selected_labels(self, wfn, old_size):
        """Bring the public label container up to date after native selection."""
        basis = self._state[0]
        if (len(wfn) != old_size or old_size > len(basis) or (wfn.nbasis, wfn.nelec, wfn.two_s) != self._sector
                or wfn.target_irrep != self.target_irrep
                or (wfn.symmetry is not None and wfn.symmetry != self.symmetry)):
            raise ValueError('label container does not match the previous occupation space')
        wfn._append_native([basis.public_label(row) for row in range(old_size, len(basis))])
        wfn._occupation_snapshot = basis
        wfn._occupation_symmetry = self.symmetry
