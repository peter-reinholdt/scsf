"""Native prefix passes against an independent physical oracle."""
from itertools import product
import numpy as np
import pytest
import scsf
from .reference.enpt2_cases import case
from .test_point_group import basis
from .reference.oracle import random_hamiltonian


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('layout', ['dense', 'packed', 'block'])
def test_native_passes_match_the_oracle_and_release_the_operator(threads, layout):
    op, energies, vectors, b, denominators = case(threads, layout, symmetric=True)
    exact = np.sum(b.sum(axis=1)**2/denominators, axis=0)
    paths = [''.join(p) for p in product('012', repeat=2)]
    screened = op._prefix_pass(energies, vectors, .2, _paths=paths)
    np.testing.assert_allclose(screened.leaf_corrections.sum(axis=0),
                               op._reference_enpt2(energies, vectors, eps=.2).corrections, atol=1e-12)
    complete = op._prefix_pass(energies, vectors, 0., _paths=paths)
    np.testing.assert_allclose(complete.corrections, exact, atol=1e-11)
    assert complete.stats['prefix_evaluations'] == len(paths)
    assert np.isfinite(op.matvec(vectors[:, 0])).all()


def test_canonical_rows_replay_and_inputs_are_copied():
    op, e, c, b, d = case()
    native = op.enpt2(e, op.to_native_order(c), .3, _canonical=True)
    public = op.enpt2(e, c, .3)
    np.testing.assert_array_equal(native.corrections, public.corrections)
    np.testing.assert_array_equal(native.level_corrections, public.level_corrections)
    exact = op.enpt2(e, c, 0.)
    assert exact.exact and exact.extrapolated_corrections is None
    np.testing.assert_allclose(exact.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-11)


def test_memory_cap_and_failed_preparation_release():
    ham = random_hamiltonian(6, seed=12)
    labels = list(basis(6, 6, 0))[::10]
    c = np.ones(len(labels))/np.sqrt(len(labels))
    def operator(cap=None):
        return scsf.csf_structured_op(ham, basis(6, 6, 0, labels), strategy='cih', nthreads=4, max_mem=cap)
    expected = operator()._prefix_pass(-40., c, .1)
    assert expected.stats['occupation_field_bytes'] > 0
    cap = expected.stats['minimum_tracked_memory_bytes']
    result = operator(cap)._prefix_pass(-40., c, .1)
    assert result.stats['peak_tracked_memory_bytes'] <= cap
    np.testing.assert_allclose(result.corrections, expected.corrections, atol=2e-11)
    failed = operator(100_000)
    with pytest.raises(MemoryError, match='ENPT2'):
        failed._prefix_pass(-40., c, .1)
    assert np.isfinite(failed.matvec(c)).all()


def test_denominator_cancellation_and_failed_evaluation():
    one = np.array([[0., 0., .125], [0., 0., .125], [.125, .125, 0.]])
    op = scsf.csf_structured_op(scsf.Hamiltonian(0., one, np.zeros((3,)*4)),
                               basis(3, 1, 1, ['u00', '0u0']), nthreads=2)
    cancel = np.array([1., -1.])/np.sqrt(2.)
    assert op.enpt2(0., cancel, 0.).corrections[0] == 0.
    with pytest.raises(ValueError, match='denominator within tolerance'):
        op.enpt2(0., -abs(cancel), 0.)
    assert np.isfinite(op.matvec(cancel)).all()


@pytest.mark.parametrize('k', [66, 130])
def test_wide_occupation_prefixes(k):
    one = np.diag(np.arange(k, dtype=float))
    one[0, k-1] = one[k-1, 0] = .5
    pairs = k*(k+1)//2
    ham = scsf.PackedHamiltonian(2., one, np.zeros(pairs*(pairs+1)//2))
    op = scsf.csf_structured_op(ham, basis(k, 1, 1, ['u'+'0'*(k-1)]), nthreads=2)
    assert op.enpt2(2., [1.], 0.).corrections[0] == pytest.approx(-.25/(k-1))


@pytest.mark.parametrize('k', [24, 70, 82, 130])
def test_large_connection_batches_preserve_parent_coalescing_and_wide_moves(k):
    # A small independent two-root Hamiltonian embedded in large key layouts.
    # Zero-integral candidate transfers still produce large sortable batches.
    compact, e, c, b, d = case()
    dense = compact._ham
    packed = scsf.PackedHamiltonian.from_dense(dense)
    sites = np.array([0, k//4, k//2, k-2, k-1])
    one = np.zeros((k, k)); one[np.ix_(sites, sites)] = dense.one_mo
    pairs = k*(k+1)//2
    values = np.zeros(pairs*(pairs+1)//2)
    p, q = np.tril_indices(5)
    mapped = sites[p]*(sites[p]+1)//2+sites[q]
    p, q = np.tril_indices(len(mapped))
    values[mapped[p]*(mapped[p]+1)//2+mapped[q]] = packed.packed_eri
    def embed(label):
        out = ['0']*k
        for p, step in zip(sites, label):
            out[p] = step
        return ''.join(out)
    ham = scsf.PackedHamiltonian(dense.ecore, one, values)
    op = scsf.csf_structured_op(ham, basis(k, 4, 0, map(embed, compact.labels())), nthreads=2, max_mem=1024**3)
    actual = op._prefix_pass(e, c, 0., _paths=[''])
    assert actual.stats['largest_execution_records'] > 256
    assert actual.stats['occupation_field_bytes'] > 0
    np.testing.assert_allclose(actual.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-11, rtol=0)


def test_parent_occupation_fields_fall_back_without_changing_physics():
    k = 48; selected = 40; energy = -40.
    rng = np.random.default_rng(113)
    one = rng.normal(size=(k, k)); one = .5*(one+one.T)
    one[np.diag_indices(k)] = np.arange(k)+1.
    pairs = k*(k+1)//2
    ham = scsf.PackedHamiltonian(0., one, np.zeros(pairs*(pairs+1)//2))
    labels = ['0'*i+'u'+'0'*(k-i-1) for i in range(selected)]
    c = rng.normal(size=selected); c /= np.linalg.norm(c)
    numerator = one[selected:, :selected]@c
    expected = np.sum(numerator**2/(energy-np.diag(one)[selected:]))
    def operator(cap=None):
        return scsf.csf_structured_op(ham, basis(k, 1, 1, labels), nthreads=4, max_mem=cap)
    full = operator()._prefix_pass(energy, c, 0.)
    assert full.stats['occupation_field_bytes'] > 0
    small = operator(full.stats['minimum_tracked_memory_bytes'])._prefix_pass(energy, c, 0.)
    assert small.stats['occupation_field_bytes'] == 0
    np.testing.assert_allclose(full.corrections, [expected], atol=1e-13, rtol=0)
    np.testing.assert_allclose(small.corrections, [expected], atol=1e-13, rtol=0)
