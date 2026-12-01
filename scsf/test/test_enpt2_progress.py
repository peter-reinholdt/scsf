"""Physical CSF work counts and observation-only ENPT2 reporting."""
from threading import Event
import numpy as np
import pytest
from benchmarks.prefix_controller import PopulationSession
from scsf.enpt2_progress import ProgressPrinter
from .reference.enpt2_cases import case
from .test_point_group import basis


def test_fine_counts_are_unique_external_csfs_per_leaf_and_not_per_root():
    op, e, c, _, _ = case(4)
    paths = ['0','10','11','12','2']
    convert = str.maketrans('ud','11')
    configs = list(dict.fromkeys(label.translate(convert) for label in op.labels(native=True)))
    occupations = np.array([[int(d) for d in cfg] for cfg in configs])
    sites = sorted(range(5), key=lambda p:(np.bincount(occupations[:,p],minlength=3).max(),-p))
    labels = set(op.labels())
    counts = np.zeros(len(paths), dtype=int)
    for label in basis(5,4,0):
        if label in labels:
            continue
        target = np.array(list(map(int,label.translate(convert))))
        if not any(np.maximum(source-target,0).sum() <= 2 for source in occupations):
            continue
        digits = ''.join(str(target[p]) for p in sites)
        owner = next(i for i,path in enumerate(paths) if digits.startswith(path))
        counts[owner] += 1
    with op._prefix_session(e,c,_eps2_deterministic=.2,_paths=paths) as session:
        assert np.all(session.external_csfs_per_leaf == -1)
        result = session.estimate(relative_error=0)
        np.testing.assert_array_equal(result.external_csfs_per_leaf,counts)
        assert result.prefix_paths == tuple(paths)
        assert result.stats['fine_external_csfs'] == int(counts.sum())
        summary = result.stats['fine_external_csfs_per_leaf_summary']
        assert summary['min'] == int(counts.min())
        assert summary['median'] == float(np.median(counts))
        assert summary['max'] == int(counts.max())
        assert np.all(result.deterministic_external_csfs_per_leaf <= counts)
        again = session.estimate(relative_error=0)
        assert again.stats['fine_external_csfs'] == result.stats['fine_external_csfs']
        copy = session.external_csfs_per_leaf;copy[:] = -1
        np.testing.assert_array_equal(session.external_csfs_per_leaf,counts)


def test_progress_preserves_sample_rng_and_covariance_and_labels_pilot_diagnostic():
    rng = np.random.default_rng(3)
    deterministic = -np.exp(np.linspace(-4,0,240))[:,None]
    fine = deterministic*(1+rng.normal(0,.1,(240,1)))
    observed = PopulationSession(deterministic,fine,19)
    events=[];observed._progress=events.append
    result=observed.estimate(relative_error=.02)
    reference=PopulationSession(deterministic,fine,19)
    expected=reference.estimate(relative_error=.02)
    np.testing.assert_array_equal(result.corrections,expected.corrections)
    np.testing.assert_array_equal(result.covariance,expected.covariance)
    assert observed._rng.bit_generator.state == reference._rng.bit_generator.state
    pilot=next(event for event in events if event['phase']=='pilot_complete')
    assert pilot['diagnostics_only']
    assert events[-1]['phase']=='complete'
    for event in events:
        if event['phase'] not in ('pilot_complete','complete'):
            assert 'corrections' not in event and 'standard_errors' not in event


def test_callback_interruption_keeps_fixed_terminal_plan_for_resume():
    c = -np.linspace(.1,1,180)[:,None]
    f = c*(1+np.random.default_rng(6).normal(0,.2,c.shape))
    session=PopulationSession(c,f,23)
    def interrupt(event):
        if event['phase']=='terminal_plan':
            raise KeyboardInterrupt
    session._progress=interrupt
    with pytest.raises(KeyboardInterrupt):session.estimate(relative_error=.03)
    selected=session._pending['selected']
    assert session._pending['stage']=='terminal' and not session._pending['done']
    session._progress=None
    result=session.estimate(relative_error=.03)
    expected=PopulationSession(c,f,23).estimate(relative_error=.03)
    np.testing.assert_array_equal(result.corrections,expected.corrections)
    np.testing.assert_array_equal(result.covariance,expected.covariance)


def test_builtin_printer_heartbeat_reads_native_counters_and_stops(capsys):
    polled=Event()
    def native():
        polled.set()
        return dict(running=1,completed_leaves=3,total_leaves=10,external_csfs=17)
    printer=ProgressPrinter(native,interval=.01)
    printer(dict(phase='preparing',eps2_deterministic=1e-4,elapsed_seconds=0))
    printer.start()
    try:assert polled.wait(1.)
    finally:printer.stop()
    output=capsys.readouterr().out
    assert '3/10 leaves done' in output
    assert '17 external CSFs so far in this batch' in output
    assert printer._thread is None


def test_native_progress_and_counts_checkpoint_roundtrip(tmp_path,capsys):
    op,e,c,_,_=case()
    path=tmp_path/'counts.npz'
    with op.prepare_enpt2(e,c,eps_variational=1e-3,progress=True) as session:
        result=session.estimate(relative_error=0)
        session.save_checkpoint(path)
        snapshot=session._native.prefix_enpt2_progress()
        assert not snapshot['running']
        assert snapshot['completed_leaves']==snapshot['total_leaves']
    output=capsys.readouterr().out
    assert 'ENPT2 | Step 1: deterministic pass' in output and 'ENPT2 | Result: PT2 =' in output
    assert 'external CSFs evaluated exactly' in output
    with op.prepare_enpt2(e,c,checkpoint=path) as restored:
        np.testing.assert_array_equal(restored.external_csfs_per_leaf,result.external_csfs_per_leaf)
        again=restored.estimate(relative_error=0)
        assert again.stats['fine_external_csfs']==result.stats['fine_external_csfs']


def test_older_checkpoint_without_counts_keeps_cached_energies_and_unknown_counts(tmp_path):
    op,e,c,_,_=case()
    path=tmp_path/'old-without-counts.npz'
    with op.prepare_enpt2(e,c,eps_variational=1e-3) as session:
        expected=session.estimate(relative_error=0)
        session.save_checkpoint(path)
    with np.load(path,allow_pickle=False) as data:
        saved={key:data[key].copy() for key in data.files if key!='fine_external_csfs'}
    np.savez_compressed(path,**saved)
    with op.prepare_enpt2(e,c,checkpoint=path) as restored:
        assert np.all(restored.external_csfs_per_leaf == -1)
        result=restored.estimate(relative_error=0)
        np.testing.assert_array_equal(result.corrections,expected.corrections)
        assert result.stats['fine_external_csfs'] == 0
        assert result.stats['unknown_fine_leaf_counts'] == len(result.prefix_paths)


def test_running_estimates_are_labelled_and_end_at_the_final_result():
    import scsf
    from .reference.oracle import random_hamiltonian
    ham = random_hamiltonian(8, seed=71)
    labels = list(basis(8, 8, 0))[::5]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    op = scsf.csf_structured_op(ham, basis(8, 8, 0, labels), nthreads=2)
    events = []
    with op.prepare_enpt2(-80., c, eps_variational=1e-2, seed=5, progress=events.append) as session:
        session._adaptive_cutoff = False
        result = session.estimate(relative_error=.01)
    with op.prepare_enpt2(-80., c, eps_variational=1e-2, seed=5) as quiet:
        quiet._adaptive_cutoff = False
        reference = quiet.estimate(relative_error=.01)
    np.testing.assert_array_equal(result.corrections, reference.corrections)
    np.testing.assert_array_equal(result.covariance, reference.covariance)
    partial = [e for e in events if e['phase'] == 'terminal_progress' and 'partial_corrections' in e]
    assert partial, 'terminal batches report running estimates'
    for event in events:
        if event['phase'] not in ('pilot_complete', 'complete'):
            assert 'corrections' not in event and 'standard_errors' not in event
    last = partial[-1]
    assert last['selected_completed'] == last['selected_total']
    np.testing.assert_allclose(last['partial_corrections'], result.corrections, rtol=0, atol=1e-15)
    np.testing.assert_allclose(last['partial_standard_errors'], result.standard_errors, rtol=0, atol=1e-15)
