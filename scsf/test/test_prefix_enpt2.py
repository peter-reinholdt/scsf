"""Finite-population checks and independent physical oracle for cached prefixes."""
from itertools import combinations, product
from copy import deepcopy
import numpy as np
import pytest
import scsf
from scsf.enpt2_prefix import _strata, _design, _reduce
from .reference.enpt2_cases import case
from .test_point_group import basis
from .reference.oracle import random_hamiltonian


def test_exact_expectation_covariance_and_cache_promotion():
    deterministic = np.array([[2., -1.], [1., 0.], [0., 1.], [0., 0.], [0., 0.], [0., 0.]])
    fine = np.array([[3., -2.], [-4., 2.], [1., 3.], [2., -3.], [-1., 1.], [4., 0.]])
    strata = [np.arange(3), np.arange(3, 6)]
    observations, covariances, next_observations, next_covariances = [], [], [], []
    for a, b in product(combinations(range(3), 2), combinations(range(3, 6), 2)):
        selected = [np.array(a), np.array(b)]
        known = np.zeros(6, dtype=bool)
        value, covariance = _reduce(deterministic, fine, known, (strata, selected))
        observations.append(value); covariances.append(covariance)
        known[np.concatenate(selected)] = True
        # The next epoch starts with a frozen exact cache and exhausts the tail.
        remaining = [s[~known[s]] for s in strata]
        value2, covariance2 = _reduce(deterministic, fine, known, (remaining, remaining))
        next_observations.append(value2); next_covariances.append(covariance2)
    observations = np.asarray(observations)
    np.testing.assert_allclose(observations.mean(axis=0), fine.sum(axis=0), atol=1e-14)
    centered = observations-fine.sum(axis=0)
    np.testing.assert_allclose(np.mean(covariances, axis=0), centered.T@centered/len(observations), atol=1e-14)
    np.testing.assert_allclose(next_observations, np.tile(fine.sum(axis=0), (9, 1)))
    assert not np.any(next_covariances)


def test_mass_strata_tail_support_and_small_budget_fallback():
    deterministic = np.array([100., 1., .01, 0., 0., 0.])[:, None]
    strata = _strata(deterministic)
    assert any(np.array_equal(s, [0]) for s in strata)
    np.testing.assert_array_equal(np.sort(np.concatenate(strata)), np.arange(6))
    known = np.zeros(6, dtype=bool)
    population, selected = _design(strata, known, 2, np.random.default_rng(1))
    assert len(population) == 1 and len(population[0]) == 6 and len(selected[0]) == 2
    population, selected = _design(strata, known, 99, np.random.default_rng(1))
    np.testing.assert_array_equal(np.sort(np.concatenate(selected)), np.arange(6))
    assert len(_strata(np.zeros((6, 2)))) == 1


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('layout', ['dense', 'packed', 'block'])
def test_native_profiles_coherent_oracle_and_complete_cache(threads, layout):
    op, energies, vectors, b, denominators = case(threads, layout, symmetric=True)
    exact = np.sum(b.sum(axis=1)**2/denominators, axis=0)
    deterministic = op._reference_enpt2(energies, vectors, eps=.2).corrections
    with op._prefix_session(energies, vectors, _eps2_deterministic=.2,
            _paths=[''.join(p) for p in product('012', repeat=2)]) as session:
        np.testing.assert_allclose(session._deterministic.sum(axis=0), deterministic, atol=1e-12)
        for action in (lambda: op.matvec(vectors[:, 0]),
                       lambda: op.enpt2(energies, vectors, eps_variational=1e-3),
                       lambda: op._prefix_session(energies, vectors, _eps2_deterministic=.2)):
            with pytest.raises(RuntimeError, match='live ENPT2 prefix session'):
                action()
        first = session._estimate_fixed(sample_batches=8)
        assert not first.deterministically_complete
        assert first.stats['cached_prefixes'] == 8
        count = session.stats['prefix_evaluations']
        result = session._estimate_fixed(sample_batches=1000)
        np.testing.assert_allclose(result.corrections, exact, atol=1e-11)
        assert result.deterministically_complete
        assert result.stats['prefix_evaluations']-count == len(session._codes)-8
        np.testing.assert_array_equal(result.covariance, np.zeros((2, 2)))
        again = session._estimate_fixed(sample_batches=2)
        np.testing.assert_array_equal(again.corrections, result.corrections)
        assert again.stats['sample_batches'] == 0
    assert np.isfinite(op.matvec(vectors[:, 0])).all()
    with pytest.raises(RuntimeError, match='closed'):
        session.estimate()


def test_canonical_replay_zero_cutoff_and_frozen_inputs():
    op, e, c, b, d = case()
    expected = np.sum(b.sum(axis=1)**2/d, axis=0)
    with op._prefix_session(e, op.to_native_order(c), canonical=True, _eps2_deterministic=.3, seed=17) as session:
        results = [session._estimate_fixed(sample_batches=8) for _ in range(3)]
    with op._prefix_session(e, c, _eps2_deterministic=.3, seed=17) as session:
        c[:] = 0; e[:] += 1
        for result in results:
            replay = session._estimate_fixed(sample_batches=8)
            np.testing.assert_array_equal(replay.corrections, result.corrections)
            np.testing.assert_array_equal(replay.covariance, result.covariance)
    op, e, c, _, _ = case()
    with op._prefix_session(e, c, _eps2_deterministic=0.) as session:
        result = session._estimate_fixed(sample_batches=2)
        assert result.deterministically_complete and result.stats['sample_batches'] == 0
        np.testing.assert_allclose(result.corrections, expected, atol=1e-11)


def test_retry_after_interrupted_reduction(monkeypatch):
    import scsf.enpt2_prefix as module
    op, e, c, _, _ = case()
    with op._prefix_session(e, c, _eps2_deterministic=.3) as session:
        state = deepcopy(session._rng.bit_generator.state)
        original = module._reduce
        def fail(*args):
            raise KeyboardInterrupt
        monkeypatch.setattr(module, '_reduce', fail)
        with pytest.raises(KeyboardInterrupt):
            session._estimate_fixed(sample_batches=8)
        assert not session._known.any() and session._epoch == 0
        assert session._rng.bit_generator.state == state
        monkeypatch.setattr(module, '_reduce', original)
        result = session._estimate_fixed(sample_batches=8)
    with op._prefix_session(e, c, _eps2_deterministic=.3) as replay:
        expected = replay._estimate_fixed(sample_batches=8)
        np.testing.assert_array_equal(result.corrections, expected.corrections)


def test_unseen_tail_cannot_claim_completion():
    ham = scsf.Hamiltonian(0., np.diag(np.arange(5, dtype=float)), np.zeros((5,)*4))
    op = scsf.csf_structured_op(ham, basis(5, 2, 0, ['20000']))
    with op._prefix_session(-30., [1.], _eps2_deterministic=1., _paths=['0','1','2']) as session:
        result = session._estimate_fixed(sample_batches=2)
        assert result.precision_status == 'unresolved_zero_variance'
        assert not result.deterministically_complete


def test_memory_cap_and_failed_preparation_release():
    ham = random_hamiltonian(6, seed=12)
    labels = list(basis(6, 6, 0))[::10]
    c = np.ones(len(labels))/np.sqrt(len(labels))
    def operator(cap=None):
        return scsf.csf_structured_op(ham, basis(6, 6, 0, labels), strategy='cih', nthreads=4, max_mem=cap)
    op = operator()
    with op._prefix_session(-40., c, _eps2_deterministic=.1) as session:
        expected = session._estimate_fixed(sample_batches=1000)
        assert expected.stats['occupation_field_bytes'] > 0
    cap = expected.stats['minimum_tracked_memory_bytes']
    tiny = operator(cap)
    with tiny._prefix_session(-40., c, _eps2_deterministic=.1) as session:
        result = session._estimate_fixed(sample_batches=1000)
        assert result.stats['peak_tracked_memory_bytes'] <= cap
        np.testing.assert_allclose(result.corrections, expected.corrections, atol=2e-11)
    failed = operator(100_000)
    with pytest.raises(MemoryError, match='ENPT2'):
        failed._prefix_session(-40., c, _eps2_deterministic=.1)
    assert np.isfinite(failed.matvec(c)).all()


def test_denominator_cancellation_and_failed_evaluation():
    one = np.array([[0., 0., .125], [0., 0., .125], [.125, .125, 0.]])
    op = scsf.csf_structured_op(scsf.Hamiltonian(0., one, np.zeros((3,)*4)),
                               basis(3, 1, 1, ['u00', '0u0']), nthreads=2)
    cancel = np.array([1., -1.])/np.sqrt(2.)
    with op._prefix_session(0., cancel, _eps2_deterministic=1.) as session:
        result = session._estimate_fixed(sample_batches=1000)
        assert result.deterministically_complete and result.corrections[0] == 0.
    with op._prefix_session(0., -abs(cancel), _eps2_deterministic=1.) as session:
        with pytest.raises(ValueError, match='denominator within tolerance'):
            session._estimate_fixed(sample_batches=1000)
        assert not session._known.any()
        assert session._epoch == 0
    assert np.isfinite(op.matvec(cancel)).all()


@pytest.mark.parametrize('k', [66, 130])
def test_wide_occupation_prefixes(k):
    one = np.diag(np.arange(k, dtype=float))
    one[0, k-1] = one[k-1, 0] = .5
    pairs = k*(k+1)//2
    ham = scsf.PackedHamiltonian(2., one, np.zeros(pairs*(pairs+1)//2))
    op = scsf.csf_structured_op(ham, basis(k, 1, 1, ['u'+'0'*(k-1)]), nthreads=2)
    with op._prefix_session(2., [1.], _eps2_deterministic=1.) as session:
        result = session._estimate_fixed(sample_batches=1000)
        assert result.corrections[0] == pytest.approx(-.25/(k-1))
        assert result.deterministically_complete


@pytest.mark.parametrize('k', [24,70,82,130])
def test_large_connection_batches_preserve_parent_coalescing_and_wide_moves(k):
    # A small independent two-root Hamiltonian embedded in large key layouts.
    # Zero-integral candidate transfers still produce large sortable batches.
    from .reference.enpt2_cases import case
    compact,e,c,b,d=case()
    dense=compact._ham
    packed=scsf.PackedHamiltonian.from_dense(dense)
    sites=np.array([0,k//4,k//2,k-2,k-1])
    one=np.zeros((k,k));one[np.ix_(sites,sites)]=dense.one_mo
    pairs=k*(k+1)//2
    values=np.zeros(pairs*(pairs+1)//2)
    p,q=np.tril_indices(5)
    mapped=sites[p]*(sites[p]+1)//2+sites[q]
    p,q=np.tril_indices(len(mapped))
    values[mapped[p]*(mapped[p]+1)//2+mapped[q]]=packed.packed_eri
    def embed(label):
        out=['0']*k
        for p,step in zip(sites,label):out[p]=step
        return ''.join(out)
    ham=scsf.PackedHamiltonian(dense.ecore,one,values)
    op=scsf.csf_structured_op(ham,basis(k,4,0,map(embed,compact.labels())),
        nthreads=2,max_mem=1024**3)
    with op._prefix_session(e,c,_eps2_deterministic=0.,_paths=['']) as session:
        actual=session.estimate(relative_error=0)
    assert actual.stats['largest_execution_records'] > 256
    assert actual.stats['occupation_field_bytes'] > 0
    np.testing.assert_allclose(actual.corrections,np.sum(b.sum(axis=1)**2/d,axis=0),atol=1e-11,rtol=0)


def test_parent_occupation_fields_fall_back_without_changing_physics():
    k=48;selected=40;energy=-40.
    rng=np.random.default_rng(113)
    one=rng.normal(size=(k,k));one=.5*(one+one.T)
    one[np.diag_indices(k)]=np.arange(k)+1.
    pairs=k*(k+1)//2
    ham=scsf.PackedHamiltonian(0.,one,np.zeros(pairs*(pairs+1)//2))
    labels=['0'*i+'u'+'0'*(k-i-1) for i in range(selected)]
    c=rng.normal(size=selected);c/=np.linalg.norm(c)
    numerator=one[selected:,:selected]@c
    expected=np.sum(numerator**2/(energy-np.diag(one)[selected:]))
    def operator(cap=None):
        return scsf.csf_structured_op(ham,basis(k,1,1,labels),nthreads=4,max_mem=cap)
    with operator()._prefix_session(energy,c,_eps2_deterministic=0.) as session:
        full=session.estimate(relative_error=0)
        assert full.stats['occupation_field_bytes'] > 0
    with operator(full.stats['minimum_tracked_memory_bytes'])._prefix_session(
            energy,c,_eps2_deterministic=0.) as session:
        small=session.estimate(relative_error=0)
        assert small.stats['occupation_field_bytes'] == 0
    np.testing.assert_allclose(full.corrections,[expected],atol=1e-13,rtol=0)
    np.testing.assert_allclose(small.corrections,[expected],atol=1e-13,rtol=0)
