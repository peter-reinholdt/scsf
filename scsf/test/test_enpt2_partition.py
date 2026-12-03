"""Prefix-leaf partition, default cutoff provenance and the public ENPT2 entry points."""
from itertools import product
import numpy as np
import pytest
import scsf
from .reference.enpt2_cases import case
from .test_point_group import basis
from .reference.oracle import random_hamiltonian, hamiltonian_block


def exact(b, d):
    return np.sum(b.sum(axis=1)**2/d, axis=0)


def test_public_exact_endpoint_and_removed_controls():
    op, e, c, b, d = case()
    result = op.enpt2(e, c, 0.)
    assert isinstance(result, scsf.ENPT2Result)
    assert result.exact and result.eps2 == 0. and result.extrapolated_corrections is None
    np.testing.assert_allclose(result.corrections, exact(b, d), atol=1e-12)
    np.testing.assert_allclose(result.corrected_energies, e+result.corrections, rtol=0, atol=1e-14)
    for name in ('prepare_enpt2', 'prepare_native_enpt2', 'deterministic_enpt2', 'native_deterministic_enpt2',
                 'semistochastic_enpt2', 'prepare_prefix_enpt2'):
        assert not hasattr(op, name)
    assert not hasattr(scsf, 'ENPT2Session')
    for options in (dict(relative_error=.01), dict(absolute_error=1e-4), dict(seed=1), dict(checkpoint='x')):
        with pytest.raises(TypeError):
            op.enpt2(e, c, 0., **options)
    for eps2 in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match='eps2'):
            op.enpt2(e, c, eps2)
    assert np.isfinite(op.matvec(c[:, 0])).all()


@pytest.mark.parametrize('threads', [1, 4])
def test_mixed_depth_ownership_and_deterministic_additivity(threads):
    op, e, c, b, d = case(threads)
    paths = ['0', '10', '11', '12', '2']
    for eps2 in (.2, 0.):
        run = op._prefix_pass(e, c, eps2, _paths=paths)
        assert run.paths == tuple(paths)
        np.testing.assert_allclose(run.leaf_corrections.sum(axis=0), op._reference_enpt2(e, c, eps=eps2).corrections,
                                   atol=1e-12)
        np.testing.assert_allclose(run.leaf_corrections.sum(axis=0), run.corrections, rtol=0, atol=1e-14)
    np.testing.assert_allclose(run.corrections, exact(b, d), atol=1e-12)
    assert run.stats['execution_tasks'] > len(paths)


def test_sparse_frontier_is_prefix_free_and_hardware_independent():
    ham = random_hamiltonian(7, seed=71)
    labels = list(basis(7, 6, 0))[::17]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    frontiers = []
    for threads in (1, 4):
        op = scsf.csf_structured_op(ham, basis(7, 6, 0, labels), nthreads=threads)
        result = op.enpt2(-80., c, 0.)
        paths = result.prefix_paths
        assert 1 < len(paths) <= 8192
        assert result.stats['frontier_leaf_limit'] == 8192
        assert len(set(map(len, paths))) > 1
        assert all(not b.startswith(a) for i, a in enumerate(paths) for b in paths[i+1:])
        assert result.stats['census_transfer_visits'] <= 32768
        frontiers.append(paths)
        np.testing.assert_allclose(result.corrections, op._reference_enpt2(-80., c).corrections, atol=1e-11)
    assert frontiers[0] == frontiers[1]


def test_leaf_caps_are_nested_and_keep_exact_physics():
    ham = random_hamiltonian(7, seed=71)
    labels = list(basis(7, 6, 0))[::17]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    op = scsf.csf_structured_op(ham, basis(7, 6, 0, labels), nthreads=2)
    reference = op._reference_enpt2(-80., c).corrections
    previous = None
    for cap in (16, 64, 256):
        run = op._prefix_pass(-80., c, 0., _leaf_limit=cap)
        assert 1 < len(run.paths) <= cap and run.stats['frontier_leaf_limit'] == cap
        if previous is not None:
            assert len(run.paths) > len(previous)
            assert all(sum(p.startswith(q) for q in previous) == 1 for p in run.paths)
        np.testing.assert_allclose(run.corrections, reference, atol=1e-11, rtol=0)
        previous = run.paths


@pytest.mark.parametrize('limit', [0, -1, 32769, 1.5])
def test_invalid_leaf_limit_releases_operator(limit):
    op, e, c, _, _ = case()
    with pytest.raises((ValueError, TypeError)):
        op._prefix_pass(e, c, 1e-5, _leaf_limit=limit)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_large_given_frontier_within_a_memory_cap():
    k = 9
    one = np.diag(np.arange(1, k+1, dtype=float))
    one[2, 7] = one[7, 2] = .2; one[3, 8] = one[8, 3] = .125
    ham = scsf.Hamiltonian(0., one, np.zeros((k,)*4))
    op = scsf.csf_structured_op(ham, basis(k, 8, 0, ['222200000']), nthreads=2, max_mem=128*1024**2)
    paths = [''.join(p) for p in product('012', repeat=k) if sum(map(int, p)) == 8]
    assert len(paths) > 2048
    run = op._prefix_pass(20., [1.], .1, _paths=paths, _leaf_limit=32768)
    np.testing.assert_allclose(run.corrections, [-2*(.2**2+.125**2)/5], atol=1e-14, rtol=0)
    assert run.stats['peak_tracked_memory_bytes'] <= 128*1024**2 and run.paths == tuple(paths)


@pytest.mark.parametrize('paths', [['0', '00', '1', '2'], ['0', '1'], ['0', '1', '3'], ['0', '0', '1', '2']])
def test_invalid_frontier_releases_operator(paths):
    op, e, c, _, _ = case()
    with pytest.raises(ValueError, match='prefix'):
        op._prefix_pass(e, c, 1e-5, _paths=paths)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_long_prefix_paths_exceed_old_depth_and_integer_code_limits():
    k = 66
    one = np.diag(np.arange(k, dtype=float)); one[0, -1] = one[-1, 0] = .5
    pairs = k*(k+1)//2
    ham = scsf.PackedHamiltonian(2., one, np.zeros(pairs*(pairs+1)//2))
    op = scsf.csf_structured_op(ham, basis(k, 1, 1, ['u'+'0'*(k-1)]), nthreads=4)
    run = op._prefix_pass(2., [1.], 0., _paths=sorted('0'*i+'1' for i in range(k)))
    assert run.stats['maximum_prefix_depth'] == 66
    assert run.corrections[0] == pytest.approx(-.25/(k-1))


@pytest.mark.parametrize('flag', ['--enpt2-eps', '--enpt2-eps-deterministic', '--enpt2-prefix-depth',
    '--enpt2-source-samples', '--enpt2-generators', '--enpt2-sample-batches', '--enpt2-relative-error',
    '--enpt2-error', '--enpt2-seed', '--enpt2-checkpoint', '--enpt2-deterministic'])
def test_cli_rejects_retired_controls(flag):
    from scsf.drivers.csf_driver import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--integrals', 'scsf/test/data/lih_sto3g.npz', '--enpt2', flag, '1'])


def test_interrupt_after_native_preparation_releases_its_context(monkeypatch):
    op, e, c, b, d = case()
    cls = type(op._state[1])
    original = cls.prepare_prefix_enpt2
    def interrupt(native, *args):
        original(native, *args)
        raise KeyboardInterrupt
    monkeypatch.setattr(cls, 'prepare_prefix_enpt2', interrupt)
    with pytest.raises(KeyboardInterrupt):
        op.enpt2(e, c, 0.)
    assert np.isfinite(op.matvec(c[:, 0])).all()
    monkeypatch.setattr(cls, 'prepare_prefix_enpt2', original)
    np.testing.assert_allclose(op.enpt2(e, c, 0.).corrections, exact(b, d), atol=1e-12)


@pytest.mark.parametrize('row', [0, 2])
def test_zero_coefficient_selected_ranks_remain_internal_and_inputs_are_untouched(row):
    op, e, c, _, d = case()
    c[row] = 0.
    c /= np.linalg.norm(c, axis=0)
    labels = list(op.labels())
    external = [a for a in basis(5, 4, 0) if a not in labels]
    amplitudes = hamiltonian_block(op._ham, external, labels, 0)@c
    before = c.copy(), e.copy()
    result = op.enpt2(e, c, 0.)
    np.testing.assert_allclose(result.corrections, np.sum(amplitudes**2/d, axis=0), atol=1e-12)
    np.testing.assert_array_equal(c, before[0]); np.testing.assert_array_equal(e, before[1])


@pytest.mark.parametrize('eps_variational', [1e-2, 1e-3, 3e-4, 0.])
def test_default_cutoff_scales_with_variational_eps(eps_variational):
    op, e, c, b, d = case()
    result = op.enpt2(e, c, eps_variational=eps_variational)
    assert result.eps2 == .01*eps_variational and result.stats['eps2'] == result.eps2
    assert result.stats['eps_variational'] == eps_variational
    assert result.stats['eps2_ratio'] == (.01 if eps_variational else None)
    np.testing.assert_allclose(result.corrections, op._reference_enpt2(e, c, eps=result.eps2).corrections,
                               atol=1e-12)
    # An explicit eps2 wins over the variational default.
    assert op.enpt2(e, c, 0., eps_variational=eps_variational).exact


def test_hci_records_threshold_and_native_order_replays():
    op, e, c, b, d = case()
    for eps in (2e-3, 5e-4):
        op.select_hci(np.zeros(op.shape[0]), eps)
        result = op.enpt2(e, c)
        assert result.stats['eps_variational'] == eps
        assert result.eps2 == pytest.approx(.01*eps, rel=1e-15)
        replay = op.native_enpt2(e, op.to_native_order(c))
        np.testing.assert_array_equal(result.corrections, replay.corrections)
        np.testing.assert_array_equal(result.extrapolated_corrections, replay.extrapolated_corrections)


def test_unknown_selection_threshold_requires_eps2_or_provenance():
    op, e, c, _, _ = case()
    with pytest.raises(ValueError, match='give eps2'):
        op.enpt2(e, c)
    assert op.enpt2(e, c, 0.).exact
    assert np.isfinite(op.matvec(c[:, 0])).all()


@pytest.mark.parametrize('value', [-1., np.inf, np.nan])
def test_invalid_variational_eps_rejected_without_reserving_operator(value):
    op, e, c, _, _ = case()
    with pytest.raises(ValueError, match='eps_variational'):
        op.enpt2(e, c, eps_variational=value)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_manual_basis_growth_clears_selection_threshold_provenance():
    op, e, c, _, _ = case()
    op.select_hci(np.zeros(op.shape[0]), 1e-3)
    labels = list(op.labels())
    added = next(label for label in basis(5, 4, 0) if label not in labels)
    op.update(op._ham, basis(5, 4, 0, labels+[added]))
    c = np.vstack((c, np.zeros((1, 2))))
    with pytest.raises(ValueError, match='give eps2'):
        op.enpt2(e, c)
    assert op.enpt2(e, c, eps_variational=1e-3).eps2 == 1e-5
