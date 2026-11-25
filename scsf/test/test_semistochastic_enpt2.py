"""Coupled prefix estimates for deterministic fine-cutoff ENPT2."""

import numpy as np
import pytest

import scsf
from scsf.drivers import csf_driver
from .reference.oracle import random_hamiltonian
from .test_point_group import basis, spatial_integrals


@pytest.mark.parametrize('screening', ['block', 'strict'])
@pytest.mark.parametrize('comb_replicates', [None, 4])
def test_complete_prefix_population_matches_both_deterministic_cutoffs(screening, comb_replicates):
    ham = scsf.PackedHamiltonian.from_dense(random_hamiltonian(5, seed=42))
    labels = ['uudd0', '22000', 'uu0dd', 'udud0', '0u2d0', '2u0d0']
    op = scsf.csf_structured_op(ham, basis(5, 4, 0, labels), nthreads=2)
    vectors, _ = np.linalg.qr(np.random.default_rng(18).normal(size=(len(labels), 2)))
    energies = [-25., -28.]
    fine = op.enpt2(energies, vectors, eps=0., screening=screening)
    coarse = op.enpt2(energies, vectors, eps=.2, screening=screening)
    result = op.semistochastic_enpt2(energies, vectors, eps=0., eps_coarse=.2,
                                      sample_batches=40, prefix_depth=3, screening=screening,
                                      comb_replicates=comb_replicates)
    assert isinstance(result, scsf.SemistochasticENPT2Result)
    assert 2 < result.batch_population == len(result.sampled_prefixes)
    np.testing.assert_allclose(result.coarse_corrections, coarse.corrections, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.corrections, fine.corrections, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.batch_differences.sum(axis=0),
                               fine.corrections-coarse.corrections, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.evaluated_minimum_abs_denominators,
                               fine.minimum_abs_denominators, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(result.covariance, np.zeros((2, 2)))
    np.testing.assert_array_equal(result.standard_errors, [0., 0.])


def test_estimator_and_covariance_over_every_two_prefix_sample():
    ham = random_hamiltonian(3, seed=37)
    labels = ['200', '0ud', '020']
    op = scsf.csf_structured_op(ham, basis(3, 2, 0, labels), nthreads=1)
    energies = [-17., -20.]
    vectors, _ = np.linalg.qr(np.random.default_rng(23).normal(size=(3, 2)))
    options = dict(eps=.01, eps_coarse=.5, prefix_depth=1, screening='strict')
    exact = op.semistochastic_enpt2(energies, vectors, sample_batches=3, **options)
    samples = {}
    for seed in range(64):
        result = op.semistochastic_enpt2(energies, vectors, sample_batches=2, seed=seed, **options)
        selected = result.sampled_prefixes
        assert result.batch_population == 3 and len(selected) == 2 and selected[0] < selected[1]
        np.testing.assert_array_equal(result.batch_differences, exact.batch_differences[selected])
        changes = result.batch_differences
        np.testing.assert_allclose(result.corrections, result.coarse_corrections+1.5*changes.sum(axis=0))
        np.testing.assert_allclose(result.standard_errors**2, result.covariance.diagonal(), atol=1e-16)
        samples[tuple(selected)] = result
        if len(samples) == 3:
            break
    assert len(samples) == 3
    estimates = np.array([result.corrections for result in samples.values()])
    expected = op.enpt2(energies, vectors, eps=options['eps'], screening=options['screening'])
    np.testing.assert_allclose(estimates.mean(axis=0), expected.corrections, atol=1e-13, rtol=0)
    covariance = np.mean([result.covariance for result in samples.values()], axis=0)
    assert abs(covariance[0, 1]) > 1e-10
    np.testing.assert_allclose(covariance, np.cov(estimates, rowvar=False, bias=True), atol=1e-15, rtol=0)


def test_full_sample_in_point_group_block_storage():
    symmetry = scsf.PointGroup('C2', [0, 1, 1, 0, 0])
    dense, _ = spatial_integrals(symmetry)
    ham = scsf.BlockPackedHamiltonian.from_dense(dense, symmetry=symmetry)
    labels = ['uu0dd', '22000', 'u2d00', '0u2d0', 'ud020', '0u0d2']
    wfn = basis(5, 4, 0, labels, symmetry=symmetry)
    op = scsf.csf_structured_op(ham, wfn, nthreads=2)
    v = np.full(len(labels), 1./np.sqrt(len(labels)))
    result = op.semistochastic_enpt2(-25., v, eps=.002, eps_coarse=.08,
                                      prefix_depth=3, sample_batches=27)
    fine = op.enpt2(-25., v, eps=.002)
    assert result.batch_population == len(result.sampled_prefixes)
    np.testing.assert_allclose(result.corrections, fine.corrections, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(result.standard_errors, [0.])


def test_seed_and_native_order_reproduce_the_same_sample_with_multiple_workers():
    ham = random_hamiltonian(6, seed=76)
    labels = list(basis(6, 4, 0))[::2][::-1]
    wfn = basis(6, 4, 0, labels)
    serial = scsf.csf_structured_op(ham, wfn, nthreads=1)
    parallel = scsf.csf_structured_op(ham, wfn, nthreads=4)
    v = np.random.default_rng(31).normal(size=len(labels))
    v /= np.linalg.norm(v)
    options = dict(eps=.001, eps_coarse=.1, prefix_depth=3, sample_batches=8, seed=1234)
    first = serial.semistochastic_enpt2(-20., v, **options)
    repeated = parallel.native_semistochastic_enpt2(-20., parallel.to_native_order(v), **options)
    assert len(first.sampled_prefixes) < first.batch_population
    assert first.stats['active_workers'] == 1 < repeated.stats['active_workers']
    np.testing.assert_array_equal(repeated.sampled_prefixes, first.sampled_prefixes)
    np.testing.assert_allclose(repeated.batch_differences, first.batch_differences, atol=1e-14, rtol=0)
    np.testing.assert_allclose(repeated.corrections, first.corrections, atol=1e-14, rtol=0)
    np.testing.assert_allclose(repeated.standard_errors, first.standard_errors, atol=1e-14, rtol=0)
    different = serial.semistochastic_enpt2(-20., v, **dict(options, seed=1235))
    assert not np.array_equal(first.sampled_prefixes, different.sampled_prefixes)


def test_parallel_fine_subtasks_do_not_change_the_sampling_units():
    labels = [label+'0' for label in basis(7, 6, 0)]
    wfn = basis(8, 6, 0, labels)
    one = np.zeros((8, 8))
    one[7, 7] = 1.
    one[0, 7] = one[7, 0] = .125
    ham = scsf.Hamiltonian(0., one, np.zeros((8,)*4))
    v = np.random.default_rng(49).normal(size=len(wfn))
    v /= np.linalg.norm(v)
    serial = scsf.csf_structured_op(ham, wfn, nthreads=1)
    budget = 16*1024**2
    parallel = scsf.csf_structured_op(ham, wfn, nthreads=8, max_mem=budget)
    options = dict(eps=.001, eps_coarse=.05, sample_batches=2, prefix_depth=1, seed=41)
    first = serial.semistochastic_enpt2(0., v, **options)
    result = parallel.semistochastic_enpt2(0., v, **options)
    assert result.batch_population == first.batch_population == 3
    assert result.stats['fine_tasks'] > first.stats['fine_tasks'] == 2
    assert result.stats['peak_tracked_memory_bytes'] <= budget
    assert result.stats['sampled_connection_records'] == first.stats['sampled_connection_records'] > 0
    np.testing.assert_array_equal(result.sampled_prefixes, first.sampled_prefixes)
    np.testing.assert_allclose(result.batch_differences, first.batch_differences, atol=1e-14, rtol=0)
    np.testing.assert_allclose(result.covariance, first.covariance, atol=1e-15, rtol=0)


def test_equal_cutoffs_and_guard_use_complete_signed_amplitudes():
    one = np.array([[0., 0., .125], [0., 0., .125], [.125, .125, 0.]])
    ham = scsf.Hamiltonian(0., one, np.zeros((3,)*4))
    op = scsf.csf_structured_op(ham, basis(3, 1, 1, ['u00', '0u0']), nthreads=1)
    equal = op.semistochastic_enpt2(0., [1., 0.], eps=1., eps_coarse=1.)
    np.testing.assert_array_equal(equal.corrections, op.enpt2(0., [1., 0.], eps=1.).corrections)
    assert len(equal.sampled_prefixes) == 0 and equal.standard_errors[0] == 0.
    options = dict(eps=0., eps_coarse=1., sample_batches=2, prefix_depth=0)
    cancelled = op.semistochastic_enpt2(0., np.array([1., -1.])/np.sqrt(2.), **options)
    assert cancelled.batch_population == 1 and cancelled.corrections[0] == 0.
    with pytest.raises(ValueError, match='denominator within tolerance.*00u'):
        op.semistochastic_enpt2(0., [1., 0.], **options)


@pytest.mark.parametrize('comb_replicates', [None, 2])
def test_sampled_enpt2_stays_within_native_budget(comb_replicates):
    ham = random_hamiltonian(5, seed=26)
    labels = list(basis(5, 4, 0))[1::3]
    wfn = basis(5, 4, 0, labels)
    v = np.full(len(labels), 1./np.sqrt(len(labels)))
    options = dict(eps=0., eps_coarse=.3, sample_batches=4, prefix_depth=2, seed=4,
                   comb_replicates=comb_replicates)
    op = scsf.csf_structured_op(ham, wfn, nthreads=2, ordered_hci=False)
    first = op.semistochastic_enpt2(-30., v, **options)
    budget = first.stats['minimum_tracked_memory_bytes']
    tiny = scsf.csf_structured_op(ham, wfn, nthreads=2, ordered_hci=False, max_mem=budget)
    result = tiny.semistochastic_enpt2(-30., v, **options)
    assert result.stats['peak_tracked_memory_bytes'] <= budget
    assert result.stats['batch_splits'] > 0
    np.testing.assert_array_equal(result.sampled_prefixes, first.sampled_prefixes)
    np.testing.assert_allclose(result.corrections, first.corrections, atol=1e-12, rtol=0)


@pytest.mark.parametrize('comb', [False, True])
def test_semistochastic_driver_reports_uncertainty(capsys, comb):
    options = ['--enpt2-comb-replicates', '2'] if comb else []
    csf_driver.main(['--integrals', 'scsf/test/data/lih_sto3g.npz', '--eps', '.05',
                     '--enpt2', '--enpt2-eps-coarse', '.005', '--enpt2-sample-batches', '2',
                     '--enpt2-prefix-depth', '2', '--enpt2-seed', '71', '--nthreads', '2', '--quiet', *options])
    output = capsys.readouterr().out
    assert 'enpt2_se=' in output and 'coarse_enpt2=' in output
    assert 'sampled prefixes=' in output and 'seed=71' in output
    assert ('comb replicates=2' if comb else 'sampled prefixes=2/') in output


def test_hybrid_comb_caches_prefixes_and_estimates_cross_root_covariance():
    ham = random_hamiltonian(5, seed=37)
    labels = list(basis(5, 4, 0))[::2][::-1]
    wfn = basis(5, 4, 0, labels)
    serial = scsf.csf_structured_op(ham, wfn, nthreads=1)
    parallel = scsf.csf_structured_op(ham, wfn, nthreads=4)
    energies = [-17., -20.]
    vectors, _ = np.linalg.qr(np.random.default_rng(23).normal(size=(len(labels), 2)))
    options = dict(eps=.01, eps_coarse=.12, prefix_depth=3, screening='block')
    full = serial.semistochastic_enpt2(energies, vectors, sample_batches=27, **options)
    sampling = dict(sample_batches=20, comb_replicates=6, **options)
    estimates, covariances = [], []
    cache_hits = 0
    for seed in range(240):
        result = serial.semistochastic_enpt2(energies, vectors, seed=seed, **sampling)
        estimates.append(result.corrections)
        covariances.append(result.covariance)
        stats = result.stats
        assert 0 < stats['comb_deterministic_prefixes'] <= stats['comb_pilot_requests']
        assert stats['comb_pilot_requests'] + stats['comb_replicates']*stats['comb_teeth'] == 20
        assert len(result.sampled_prefixes) + stats['comb_cached_requests'] == 20
        cache_hits += stats['comb_cached_requests']
    assert cache_hits > 0
    batch_rows = np.searchsorted(full.sampled_prefixes, result.sampled_prefixes)
    np.testing.assert_array_equal(full.batch_differences[batch_rows], result.batch_differences)
    np.testing.assert_allclose(result.corrections, full.coarse_corrections+result.comb_estimates.mean(axis=0))
    np.testing.assert_allclose(result.covariance, np.cov(result.comb_estimates, rowvar=False)/6, atol=1e-15)
    empirical = np.cov(estimates, rowvar=False)
    standard_error = np.sqrt(empirical.diagonal()/len(estimates))
    assert np.all(np.abs(np.mean(estimates, axis=0)-full.corrections) < 3*standard_error)
    np.testing.assert_allclose(np.mean(covariances, axis=0), empirical, atol=.15*np.max(empirical))
    same = parallel.native_semistochastic_enpt2(energies, parallel.to_native_order(vectors), seed=seed, **sampling)
    np.testing.assert_array_equal(same.sampled_prefixes, result.sampled_prefixes)
    np.testing.assert_allclose(same.comb_estimates, result.comb_estimates, atol=1e-14, rtol=0)
