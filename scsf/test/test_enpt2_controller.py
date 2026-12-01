"""Precision planning, variable-depth ownership, and restart semantics."""
from itertools import product
import json
import numpy as np
import pytest
import scsf
from .reference.population import PopulationSession
from .reference.enpt2_cases import case
from .test_point_group import basis
from .reference.oracle import random_hamiltonian, hamiltonian_block


def test_public_exact_endpoint_and_removed_controls():
    op, e, c, b, d = case()
    result = op.enpt2(e, c, relative_error=0)
    assert isinstance(result, scsf.ENPT2Result)
    assert result.precision_status == 'complete'
    np.testing.assert_allclose(result.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-12)
    np.testing.assert_array_equal(result.standard_errors, [0., 0.])
    for name in ('source_enpt2', 'prepare_source_enpt2', 'semistochastic_enpt2', 'prepare_prefix_enpt2'):
        assert not hasattr(op, name)
    for options in (dict(eps=0.), dict(prefix_depth=6), dict(sample_batches=64), dict(gamma=1.)):
        with pytest.raises(TypeError):
            op.enpt2(e, c, **options)
    for target in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match='relative_error'):
            op.enpt2(e, c, relative_error=target)


@pytest.mark.parametrize('threads', [1, 4])
def test_mixed_depth_ownership_and_deterministic_additivity(threads):
    op, e, c, b, d = case(threads)
    paths = ['0', '10', '11', '12', '2']
    expected_deterministic = op._reference_enpt2(e, c, eps=.2).corrections
    with op._prefix_session(e, c, _eps2_deterministic=.2, _paths=paths) as session:
        assert session._paths == tuple(paths)
        np.testing.assert_allclose(session._deterministic.sum(axis=0), expected_deterministic, atol=1e-12)
        result = session.estimate(relative_error=0)
    np.testing.assert_allclose(result.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-12)
    assert result.stats['execution_tasks'] > len(paths)


def test_sparse_frontier_is_prefix_free_and_hardware_independent():
    ham = random_hamiltonian(7, seed=71)
    labels = list(basis(7, 6, 0))[::17]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    frontiers = []
    for threads in (1, 4):
        op = scsf.csf_structured_op(ham, basis(7, 6, 0, labels), nthreads=threads)
        with op.prepare_enpt2(-80., c, eps_variational=1e-3) as session:
            paths = session._paths
            assert 1 < len(paths) <= 8192
            assert session.stats['frontier_leaf_limit'] == 8192
            assert len(set(map(len, paths))) > 1
            assert all(not b.startswith(a) for i, a in enumerate(paths) for b in paths[i+1:])
            assert session.stats['census_transfer_visits'] <= 32768
            frontiers.append(paths)
            exact = session.estimate(relative_error=0)
        reference = op._reference_enpt2(-80., c)
        np.testing.assert_allclose(exact.corrections, reference.corrections, atol=1e-11)
    assert frontiers[0] == frontiers[1]


def test_calibration_leaf_caps_are_nested_and_keep_exact_physics(tmp_path):
    ham=random_hamiltonian(7,seed=71)
    labels=list(basis(7,6,0))[::17]
    c=np.random.default_rng(4).normal(size=len(labels));c/=np.linalg.norm(c)
    op=scsf.csf_structured_op(ham,basis(7,6,0,labels),nthreads=2)
    previous=None;exact=None
    for cap in (16,64,256):
        with op._prefix_session(-80.,c,eps_variational=1e-3,_leaf_limit=cap) as session:
            paths=session._paths
            assert 1<len(paths)<=cap
            assert session.stats['frontier_leaf_limit']==cap
            if previous is not None:
                assert len(paths)>len(previous)
                assert all(sum(p.startswith(q) for q in previous)==1 for p in paths)
            result=session.estimate(relative_error=0)
            if exact is None:exact=result.corrections
            np.testing.assert_allclose(result.corrections,exact,atol=1e-11,rtol=0)
            previous=paths
            session.save_checkpoint(tmp_path/'cap.npz')
    with op.prepare_enpt2(-80.,c,checkpoint=tmp_path/'cap.npz') as resumed:
        assert resumed._paths==previous
        assert resumed.stats['frontier_leaf_limit']==256
        np.testing.assert_allclose(resumed.estimate().corrections,exact,atol=1e-11,rtol=0)
    np.testing.assert_allclose(op._reference_enpt2(-80.,c).corrections,exact,atol=1e-11,rtol=0)


@pytest.mark.parametrize('limit',[0,-1,32769,1.5])
def test_invalid_calibration_leaf_limit_releases_operator(limit):
    op,e,c,_,_=case()
    with pytest.raises((ValueError,TypeError)):
        op._prefix_session(e,c,eps_variational=1e-3,_leaf_limit=limit)
    assert np.isfinite(op.matvec(c[:,0])).all()


def test_large_frontier_checkpoint_replays_without_public_size_control(tmp_path):
    k=9
    one=np.diag(np.arange(1,k+1,dtype=float))
    one[2,7]=one[7,2]=.2;one[3,8]=one[8,3]=.125
    ham=scsf.Hamiltonian(0.,one,np.zeros((k,)*4))
    op=scsf.csf_structured_op(ham,basis(k,8,0,['222200000']),nthreads=2,max_mem=128*1024**2)
    paths=[''.join(p) for p in product('012',repeat=k) if sum(map(int,p))==8]
    assert len(paths)>2048
    expected=-2*(.2**2+.125**2)/5
    checkpoint=tmp_path/'large.npz'
    with op._prefix_session(20.,[1.],_eps2_deterministic=.1,_paths=paths,_leaf_limit=32768) as session:
        result=session.estimate(relative_error=0)
        np.testing.assert_allclose(result.corrections,[expected],atol=1e-14,rtol=0)
        assert result.stats['peak_tracked_memory_bytes']<=128*1024**2
        session.save_checkpoint(checkpoint)
    with op.prepare_enpt2(20.,[1.],checkpoint=checkpoint) as restored:
        assert restored._paths==tuple(paths)
        assert restored.stats['frontier_leaf_limit']==32768
        np.testing.assert_allclose(restored.estimate().corrections,[expected],atol=1e-14,rtol=0)


@pytest.mark.parametrize('paths', [['0','00','1','2'], ['0','1'], ['0','1','3'], ['0','0','1','2']])
def test_invalid_frontier_releases_operator(paths):
    op, e, c, _, _ = case()
    with pytest.raises(ValueError, match='prefix'):
        op._prefix_session(e, c, eps_variational=1e-3, _paths=paths)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_precision_policy_is_unbiased_and_reports_misses_without_redrawing():
    rng = np.random.default_rng(32)
    deterministic = -np.exp(np.linspace(-4, 0, 240))[:, None]*np.array([[1., .01]])
    fine = deterministic*(1+rng.normal(0, .1, (240, 2)))
    exact, errors, reported, true = fine.sum(axis=0), [], [], []
    for seed in range(600001, 600001+192):
        replay = PopulationSession(deterministic, fine, seed)
        estimate = replay.estimate(relative_error=.02)
        errors.append(estimate.corrections-exact)
        reported.append(np.diag(estimate.covariance))
        true.append(replay.conditional_variance.copy())
    variance = np.mean(true, axis=0)
    assert np.all(abs(np.mean(errors, axis=0)) < 4*np.sqrt(variance/192))
    np.testing.assert_allclose(np.mean(reported, axis=0), variance, rtol=.4)
    session = PopulationSession(deterministic, fine, 8)
    result = session.estimate(relative_error=.02)
    assert result.stats['epoch_id'] == 1 and len(session._history) == 1
    assert result.precision_status in ('target_met', 'precision_miss', 'complete')
    if not result.deterministically_complete:
        ratios = result.standard_errors/abs(result.corrections)
        assert (result.precision_status == 'target_met') == np.all(ratios <= .02)


def test_zero_pilot_tail_and_near_zero_total_choose_census():
    deterministic = np.zeros((100, 2))
    fine = np.zeros_like(deterministic); fine[97] = [1., -1.]
    result = PopulationSession(deterministic, fine, 3).estimate(relative_error=.1)
    assert result.deterministically_complete
    np.testing.assert_array_equal(result.corrections, [1., -1.])
    zero = PopulationSession(deterministic, deterministic, 2).estimate()
    assert zero.precision_status == 'complete'
    assert zero.stats['relative_standard_errors'] == [0., 0.]


def test_checkpoint_pending_sample_replays_across_resources(tmp_path, monkeypatch):
    op, e, c, _, _ = case()
    paths = [''.join(p) for p in product('012', repeat=4) if sum(map(int, p)) <= 4]
    # n=4 on five sites also needs <=2 electrons in the one remaining site.
    paths = [p for p in paths if 0 <= 4-sum(map(int, p)) <= 2]
    checkpoint = tmp_path/'prefix.npz'
    with op._prefix_session(e, c, eps_variational=1e-3, _paths=paths) as session:
        cls, original = type(session._native), type(session._native).prefix_enpt2_evaluate
        calls = []
        def interrupt(native, ids):
            calls.append(list(ids))
            if len(calls) == 2:
                raise KeyboardInterrupt
            return original(native, ids)
        monkeypatch.setattr(cls, 'prefix_enpt2_evaluate', interrupt)
        with pytest.raises(KeyboardInterrupt):
            session.estimate(relative_error=0)
        assert not session._known.any() and len(session._pending['done']) == 32
        session.save_checkpoint(checkpoint)
        saved_stats=dict(session.stats)
        with pytest.raises(ValueError, match='original precision target'):
            session.estimate(relative_error=.1)
        monkeypatch.setattr(cls, 'prefix_enpt2_evaluate', original)
        expected = session.estimate(relative_error=0)
    other, _, _, _, _ = case(4)
    with other.prepare_enpt2(e, c, checkpoint=checkpoint) as resumed:
        assert len(resumed._pending['done']) == 32 and not resumed._known.any()
        # A resumed calculation includes the new deterministic rebuild, including
        # its sort/diagonal work, while resource gauges describe the new context.
        for key in ('sort_worker_ns','diagonal_prepare_worker_ns','diagonal_apply_worker_ns',
                    'external_occupations','diagonals','hash_collision_groups'):
            assert resumed.stats[key] == saved_stats[key]+resumed._native_snapshot[key]
        assert resumed.stats['occupation_field_bytes'] == resumed._native_snapshot['occupation_field_bytes']
        actual = resumed.estimate(relative_error=0)
        np.testing.assert_allclose(actual.corrections, expected.corrections, atol=1e-12)
        assert actual.stats['active_workers'] == 4
        assert actual.stats['census_sources'] > 0
        assert actual.stats['frontier_planning_ns'] > 0
        resumed.save_checkpoint(checkpoint)
    with other.prepare_enpt2(e, c, checkpoint=checkpoint) as resumed:
        assert resumed._known.all()
        again = resumed.estimate(relative_error=.001)
        np.testing.assert_allclose(again.corrections, expected.corrections, atol=1e-12)
    with pytest.raises(ValueError, match='context mismatch'):
        other.prepare_enpt2(e+.01, c, checkpoint=checkpoint)
    assert np.isfinite(other.matvec(c[:, 0])).all()


def test_long_prefix_paths_exceed_old_depth_and_integer_code_limits():
    k = 66
    one = np.diag(np.arange(k, dtype=float)); one[0, -1] = one[-1, 0] = .5
    pairs = k*(k+1)//2
    ham = scsf.PackedHamiltonian(2., one, np.zeros(pairs*(pairs+1)//2))
    op = scsf.csf_structured_op(ham, basis(k, 1, 1, ['u'+'0'*(k-1)]), nthreads=4)
    paths = sorted('0'*i+'1' for i in range(k))
    with op._prefix_session(2., [1.], eps_variational=1e-3, _paths=paths) as session:
        result = session.estimate(relative_error=0)
    assert result.stats['maximum_prefix_depth'] == 66
    assert result.corrections[0] == pytest.approx(-.25/(k-1))


def test_deterministic_sweep_keeps_partition_baseline_and_fine_cache():
    op, e, c, b, d = case()
    expected = {eps: op._reference_enpt2(e, c, eps=eps).corrections for eps in (0., .05, .2)}
    with op._prefix_session(e, c, _eps2_deterministic=.2, _paths=['0','10','11','12','2']) as session:
        deterministic = session._deterministic.copy()
        for eps, reference in expected.items():
            values, _ = session._native._prefix_enpt2_profile(eps)
            np.testing.assert_allclose(values.sum(axis=0), reference, atol=1e-12)
        np.testing.assert_array_equal(session._deterministic, deterministic)
        assert not session._known.any()
        result = session.estimate(relative_error=0)
    np.testing.assert_allclose(result.corrections, expected[0.], atol=1e-12)


@pytest.mark.parametrize('flag', ['--enpt2-eps', '--enpt2-eps-deterministic', '--enpt2-prefix-depth',
    '--enpt2-source-samples', '--enpt2-source-draws', '--enpt2-generators', '--enpt2-sample-batches',
    '--enpt2-comb-replicates', '--enpt2-uniform-fraction'])
def test_cli_rejects_retired_controls(flag):
    from scsf.drivers.csf_driver import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--integrals', 'scsf/test/data/lih_sto3g.npz', '--enpt2', flag, '1'])


def test_checkpoint_detects_integral_mutation(tmp_path):
    op, e, c, _, _ = case()
    with op.prepare_enpt2(e, c, eps_variational=1e-3) as session:
        original = op._integrals
        op._integrals = (original[0].copy(), original[1])
        try:
            op._integrals[0][0, 0] += .01
            with pytest.raises(ValueError, match='inputs changed'):
                session.save_checkpoint(tmp_path/'bad.npz')
        finally:
            op._integrals = original
        session.save_checkpoint(tmp_path/'good.npz')


def test_incompatible_source_checkpoint_is_not_reinterpreted(tmp_path):
    op, e, c, _, _ = case()
    path = tmp_path/'source.npz'
    np.savez(path, metadata=json.dumps(dict(version=1, estimator='configuration-source')))
    with pytest.raises(ValueError, match='incompatible ENPT2 checkpoint schema'):
        op.prepare_enpt2(e, c, checkpoint=path)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_interrupt_after_native_preparation_releases_its_context(monkeypatch):
    op, e, c, _, _ = case()
    cls = type(op._state[1])
    original = cls.prepare_prefix_enpt2
    def interrupt(native, *args):
        original(native, *args)
        raise KeyboardInterrupt
    monkeypatch.setattr(cls, 'prepare_prefix_enpt2', interrupt)
    with pytest.raises(KeyboardInterrupt):
        op.prepare_enpt2(e, c, eps_variational=1e-3)
    assert np.isfinite(op.matvec(c[:, 0])).all()
    monkeypatch.setattr(cls, 'prepare_prefix_enpt2', original)
    with op.prepare_enpt2(e, c, eps_variational=1e-3) as session:
        with pytest.raises(RuntimeError, match='live ENPT2 prefix session'):
            op.prepare_enpt2(e, c, eps_variational=1e-3)
        assert session.estimate(relative_error=0).deterministically_complete


@pytest.mark.parametrize('row', [0, 2])
def test_zero_coefficient_selected_ranks_remain_internal_and_inputs_are_frozen(row):
    op, e, c, _, d = case()
    c[row] = 0.
    c /= np.linalg.norm(c, axis=0)
    labels = list(op.labels())
    external = [a for a in basis(5, 4, 0) if a not in labels]
    amplitudes = hamiltonian_block(op._ham, external, labels, 0)@c
    expected = np.sum(amplitudes**2/d, axis=0)
    with op.prepare_enpt2(e, c, eps_variational=1e-3) as session:
        c[:] = 0.
        e[:] += 1.
        result = session.estimate(relative_error=0)
    np.testing.assert_allclose(result.corrections, expected, atol=1e-12)


@pytest.mark.parametrize('eps_variational', [1e-2, 1e-3, 3e-4, 0.])
def test_deterministic_threshold_scales_with_variational_eps(eps_variational):
    op, e, c, b, d = case()
    with op.prepare_enpt2(e, c, eps_variational=eps_variational) as session:
        assert session.eps_variational == eps_variational
        assert session.eps2_deterministic_ratio == .01
        assert session.eps2_deterministic == .01*eps_variational
        result = session.estimate(relative_error=0)
        assert result.stats['eps2_deterministic'] == .01*eps_variational
        assert result.stats['eps_variational'] == eps_variational
        assert 'eps_coarse' not in result.stats
    np.testing.assert_allclose(result.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-12)


def test_hci_records_threshold_and_public_native_apis_infer_it():
    op, e, c, b, d = case()
    for eps in (2e-3, 5e-4):
        op.select_hci(np.zeros(op.shape[0]), eps)
        result = op.enpt2(e, c)
        assert result.stats['eps_variational'] == eps
        # The default 0.002 target is tight: the first pass starts at 0.01/3.
        assert result.stats['eps2_deterministic'] == pytest.approx(.01/3*eps, rel=1e-15)
        replay = op.native_enpt2(e, op.to_native_order(c))
        np.testing.assert_array_equal(result.corrections, replay.corrections)


def test_unknown_selection_threshold_requires_provenance_except_exact_requests():
    op, e, c, _, _ = case()
    for action in (lambda: op.enpt2(e, c), lambda: op.prepare_enpt2(e, c)):
        with pytest.raises(ValueError, match='eps_variational is required'):
            action()
    assert op.enpt2(e, c, relative_error=0).deterministically_complete
    assert np.isfinite(op.matvec(c[:, 0])).all()


@pytest.mark.parametrize('value', [-1., np.inf, np.nan])
def test_invalid_variational_eps_rejected_without_reserving_operator(value):
    op, e, c, _, _ = case()
    with pytest.raises(ValueError, match='eps_variational'):
        op.prepare_enpt2(e, c, eps_variational=value)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_checkpoint_restores_ratio_provenance_and_rejects_changed_selection_eps(tmp_path):
    op, e, c, _, _ = case()
    path = tmp_path/'ratio.npz'
    with op.prepare_enpt2(e, c, eps_variational=2e-3) as session:
        session.estimate(relative_error=0)
        session.save_checkpoint(path)
    with op.prepare_enpt2(e, c, checkpoint=path) as resumed:
        assert resumed.eps_variational == 2e-3
        assert resumed.eps2_deterministic == 2e-5
        assert resumed.eps2_deterministic_ratio == .01
        assert resumed.estimate().deterministically_complete
    with pytest.raises(ValueError, match='variational threshold mismatch'):
        op.prepare_enpt2(e, c, eps_variational=1e-3, checkpoint=path)
    assert np.isfinite(op.matvec(c[:, 0])).all()


@pytest.mark.parametrize('eps_variational', [None, 1e-3, 3e-3])
def test_legacy_absolute_cutoff_checkpoint_keeps_its_frozen_baseline(tmp_path, eps_variational):
    op, e, c, b, d = case()
    path = tmp_path/'legacy.npz'
    with op._prefix_session(e, c, _eps2_deterministic=1e-4) as session:
        session._estimate_fixed(sample_batches=8)
        session.save_checkpoint(path)
        identity = session._fingerprint(_legacy=True)
    with np.load(path, allow_pickle=False) as data:
        payload = {k: data[k].copy() for k in data.files}
    metadata = json.loads(str(payload['metadata']))
    metadata.update(schema='adaptive-cached-stratified-prefix-v2', identity=identity,
                    eps_coarse=metadata.pop('eps2_deterministic'))
    metadata.pop('eps_variational'); metadata.pop('eps2_deterministic_ratio')
    payload['coarse'] = payload.pop('deterministic')
    payload['metadata'] = np.array(json.dumps(metadata))
    np.savez(path, **payload)
    with op.prepare_enpt2(e, c, eps_variational=eps_variational, checkpoint=path) as resumed:
        assert resumed.eps2_deterministic == 1e-4
        assert resumed.eps_variational == eps_variational
        assert resumed._known.sum() == 8
        assert resumed.eps2_deterministic_ratio == (1e-4/eps_variational if eps_variational is not None else None)
        result = resumed.estimate(relative_error=0)
        resumed.save_checkpoint(path)
    np.testing.assert_allclose(result.corrections, np.sum(b.sum(axis=1)**2/d, axis=0), atol=1e-12)
    with np.load(path, allow_pickle=False) as data:
        assert json.loads(str(data['metadata']))['schema'].endswith('-v3')
        assert 'deterministic' in data and 'coarse' not in data


def test_manual_basis_growth_clears_selection_threshold_provenance():
    op, e, c, _, _ = case()
    op.select_hci(np.zeros(op.shape[0]), 1e-3)
    labels = list(op.labels())
    added = next(label for label in basis(5, 4, 0) if label not in labels)
    op.update(op._ham, basis(5, 4, 0, labels+[added]))
    c = np.vstack((c, np.zeros((1, 2))))
    with pytest.raises(ValueError, match='eps_variational is required'):
        op.prepare_enpt2(e, c)
    with op.prepare_enpt2(e, c, eps_variational=1e-3) as session:
        assert session.eps2_deterministic == 1e-5


def test_checkpoint_retains_earlier_relative_rule_after_default_changes(tmp_path, monkeypatch):
    import scsf.enpt2_prefix as policy
    op,e,c,_,_=case()
    path=tmp_path/'earlier-relative-rule.npz'
    with monkeypatch.context() as old:
        old.setattr(policy,'_EPS2_DETERMINISTIC_RATIO',.1)
        with op.prepare_enpt2(e,c,eps_variational=1e-3,seed=37) as session:
            session._estimate_fixed(sample_batches=8)
            original=session._fine.copy()
            known=session._known.copy()
            session.save_checkpoint(path)
    assert policy._EPS2_DETERMINISTIC_RATIO == .01
    with op.prepare_enpt2(e,c,checkpoint=path) as resumed:
        assert resumed.eps2_deterministic_ratio == .1
        assert resumed.eps2_deterministic == 1e-4
        np.testing.assert_array_equal(resumed._known,known)
        np.testing.assert_array_equal(resumed._fine,original)


def _refinement_case():
    ham = random_hamiltonian(8, seed=71)
    labels = list(basis(8, 8, 0))[::5]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    return scsf.csf_structured_op(ham, basis(8, 8, 0, labels), nthreads=2), c


def test_pilot_probes_do_not_change_baseline_and_match_profiles():
    op, c = _refinement_case()
    with op.prepare_enpt2(-80., c, eps_variational=1e-2) as session:
        deterministic, baseline = session._deterministic.copy(), session._baseline.copy()
        ids = np.arange(0, len(session._paths), 3)
        for eps in (3e-5, 1e-6):
            values, csfs, _ = session._native.prefix_enpt2_screened(ids, eps)
            profile, _ = session._native._prefix_enpt2_profile(eps)
            np.testing.assert_array_equal(values, profile[ids])
            assert len(csfs) == len(ids)
        np.testing.assert_array_equal(session._deterministic, deterministic)
        np.testing.assert_array_equal(session._baseline, baseline)
        for bad in (0., -1., np.inf):
            with pytest.raises(ValueError):
                session._native.prefix_enpt2_screened(ids, bad)
        with pytest.raises(ValueError):
            session._native.prefix_enpt2_screened(ids[::-1].copy(), 1e-5)
        result = session.estimate(relative_error=0)
    np.testing.assert_allclose(result.corrections, op._reference_enpt2(-80., c).corrections, atol=1e-11)


def test_adaptive_cutoff_refinement_rebaselines_and_checkpoints(tmp_path, monkeypatch):
    op, c = _refinement_case()
    exact = op._reference_enpt2(-80., c).corrections
    # Force the probe decision: make sampling dominate every pass cost.
    monkeypatch.setattr(scsf.ENPT2Session, '_sampling_seconds',
                        lambda self, populations, counts: 1e6*float(np.sum(counts)))
    monkeypatch.setattr(scsf.ENPT2Session, '_cutoff_gain', 1e9)
    path = tmp_path/'refined.npz'
    with op.prepare_enpt2(-80., c, eps_variational=1e-2) as session:
        initial = session.eps2_deterministic
        result = session.estimate(relative_error=.05)
        refined = session.eps2_deterministic
        assert refined < initial and session.stats['cutoff_refinements'] == 1
        assert session.stats['eps2_deterministic_initial'] == initial
        assert result.stats['eps2_deterministic'] == refined
        assert session.eps2_deterministic_ratio == pytest.approx(refined/1e-2, rel=1e-15)
        candidates = result.stats['planning']['cutoff_candidates']
        assert candidates[0]['eps'] == initial and len(candidates) > 1
        refined_baseline = session._baseline.copy()
        everything = np.arange(len(session._paths))
        values, csfs, _ = session._native.prefix_enpt2_screened(everything, refined)
        np.testing.assert_array_equal(values, session._deterministic)
        np.testing.assert_array_equal(csfs, session._deterministic_csfs)
        assert np.all(np.abs(result.corrections-exact) <= 6*result.standard_errors+1e-12)
        session.save_checkpoint(path)
        np.testing.assert_allclose(session.estimate(relative_error=0).corrections, exact, atol=1e-11)
    np.testing.assert_allclose(refined_baseline, op._reference_enpt2(-80., c, eps=refined).corrections, atol=1e-12)
    with op.prepare_enpt2(-80., c, checkpoint=path) as resumed:
        assert resumed.eps2_deterministic == refined
        np.testing.assert_array_equal(resumed._deterministic, session._deterministic)
        np.testing.assert_allclose(resumed.estimate(relative_error=0).corrections, exact, atol=1e-11)


def test_adaptive_cutoff_keeps_cutoff_when_probes_do_not_pay(monkeypatch):
    op, c = _refinement_case()
    monkeypatch.setattr(scsf.ENPT2Session, '_sampling_seconds', lambda self, populations, counts: 0.)
    with op.prepare_enpt2(-80., c, eps_variational=1e-2) as session:
        initial = session.eps2_deterministic
        session.estimate(relative_error=.05)
        assert session.eps2_deterministic == initial and 'cutoff_refinements' not in session.stats


def test_pilot_grows_with_stratum_size_within_bounds():
    session = PopulationSession(-np.ones((10, 1)), -np.ones((10, 1)), 1)
    sizes = [np.arange(n) for n in (0, 3, 8, 100, 512, 1000, 5000)]
    assert session._pilot_counts(sizes) == [0, 3, 8, 8, 8, 16, 32]


def test_absolute_target_plans_against_hartree_and_skips_near_zero_census():
    rng = np.random.default_rng(11)
    deterministic = -np.exp(np.linspace(-6, -1, 3000))[:, None]
    fine = deterministic*(1+rng.normal(0, .3, deterministic.shape))
    goal = 1e-2*abs(fine.sum())
    absolute = PopulationSession(deterministic, fine, 3).estimate(absolute_error=goal)
    relative = PopulationSession(deterministic, fine, 3).estimate(relative_error=1e-2)
    assert absolute.precision_status == 'target_met' and absolute.standard_errors[0] <= goal
    assert absolute.stats['absolute_error'] == goal and absolute.stats['relative_error'] is None
    # The same target in hartree plans essentially the same sample.
    a, r = (sum(x.stats['planning']['terminal_counts']) for x in (absolute, relative))
    assert abs(a-r) <= .02*r
    # A total near zero: the relative request must census, the absolute one need not.
    signed = np.concatenate([deterministic, -deterministic[::-1]])
    signed_fine = np.concatenate([fine, -fine[::-1]*1.001])
    near_zero = PopulationSession(signed, signed_fine, 5).estimate(relative_error=.1)
    assert near_zero.precision_status == 'complete'
    absolute_zero = PopulationSession(signed, signed_fine, 5).estimate(absolute_error=4*goal)
    assert absolute_zero.precision_status == 'target_met' and not absolute_zero.deterministically_complete


def test_absolute_target_api_cli_and_checkpoint(tmp_path, capsys):
    from scsf.drivers import csf_driver
    op, e, c, b, d = case()
    exact = np.sum(b.sum(axis=1)**2/d, axis=0)
    np.testing.assert_allclose(op.enpt2(e, c, absolute_error=0).corrections, exact, atol=1e-12)
    with pytest.raises(ValueError, match='not both'):
        op.enpt2(e, c, relative_error=.01, absolute_error=1e-4)
    for bad in (-1., np.inf):
        with pytest.raises(ValueError, match='absolute_error'):
            op.enpt2(e, c, absolute_error=bad)
    path = tmp_path/'absolute.npz'
    with op.prepare_enpt2(e, c, eps_variational=1e-3) as session:
        session._start_plan(1e-5, 'absolute')
        session.save_checkpoint(path)
    with op.prepare_enpt2(e, c, checkpoint=path) as resumed:
        assert resumed._pending['target_mode'] == 'absolute'
        with pytest.raises(ValueError, match='original precision target'):
            resumed.estimate(relative_error=1e-5)
        result = resumed.estimate(absolute_error=1e-5)
        assert result.stats['absolute_error'] == 1e-5
    csf_driver.main(['--integrals', 'scsf/test/data/lih_sto3g.npz', '--eps', '.05', '--enpt2-error', '1e-6',
                     '--nthreads', '2'])
    output = capsys.readouterr().out
    assert 'Target: standard error 1e-06 Eh for every root' in output
    assert 'ENPT2 absolute target=1e-06 Eh' in output
    for extra in (['--enpt2-error', '1e-6', '--enpt2-relative-error', '.01'], ['--enpt2-error', '-1'],
                  ['--enpt2-error', '1e-6', '--enpt2-deterministic', '1e-5']):
        with pytest.raises(SystemExit):
            csf_driver.main(['--integrals', 'scsf/test/data/lih_sto3g.npz', '--nthreads', '2']+extra)


def test_start_ratio_follows_the_precision_request():
    from scsf.enpt2_prefix import start_ratio
    assert start_ratio() == pytest.approx(.01/3)
    assert start_ratio(relative_error=2e-3) == pytest.approx(.01/3)
    assert start_ratio(relative_error=5e-4) == pytest.approx(.01/3)
    assert start_ratio(relative_error=5e-3) == .01
    assert start_ratio(relative_error=0) == .01
    assert start_ratio(absolute_error=1e-5) == .01
    op, e, c, _, _ = case()
    loose = op.enpt2(e, c, eps_variational=1e-3, relative_error=.01)
    assert loose.stats['eps2_deterministic'] == pytest.approx(1e-5) and loose.stats['eps2_deterministic_ratio'] == .01
