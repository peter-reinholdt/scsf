"""Physical CSF work counts and observation-only ENPT2 reporting."""
from threading import Event
import numpy as np
from scsf.enpt2_progress import ProgressPrinter
from .reference.enpt2_cases import case
from .test_point_group import basis


def test_counts_are_unique_external_csfs_per_leaf_and_not_per_root():
    op, e, c, _, _ = case(4)
    paths = ['0', '10', '11', '12', '2']
    convert = str.maketrans('ud', '11')
    configs = list(dict.fromkeys(label.translate(convert) for label in op.labels(native=True)))
    occupations = np.array([[int(d) for d in cfg] for cfg in configs])
    sites = sorted(range(5), key=lambda p: (np.bincount(occupations[:, p], minlength=3).max(), -p))
    labels = set(op.labels())
    counts = np.zeros(len(paths), dtype=int)
    for label in basis(5, 4, 0):
        if label in labels:
            continue
        target = np.array(list(map(int, label.translate(convert))))
        if not any(np.maximum(source-target, 0).sum() <= 2 for source in occupations):
            continue
        digits = ''.join(str(target[p]) for p in sites)
        owner = next(i for i, path in enumerate(paths) if digits.startswith(path))
        counts[owner] += 1
    exact = op._prefix_pass(e, c, 0., _paths=paths)
    np.testing.assert_array_equal(exact.external_csfs_per_leaf, counts)
    assert exact.paths == tuple(paths) and exact.stats['external_csfs'] == int(counts.sum())
    screened = op._prefix_pass(e, c, .2, _paths=paths)
    assert np.all(screened.external_csfs_per_leaf <= counts)


def test_builtin_printer_heartbeat_reads_native_counters_and_stops(capsys):
    polled = Event()
    def native():
        polled.set()
        return dict(running=1, completed_leaves=3, total_leaves=10, external_csfs=17)
    printer = ProgressPrinter(native, interval=.01)
    printer(dict(phase='preparing', eps2=1e-4, elapsed_seconds=0))
    printer.start()
    try:
        assert polled.wait(1.)
    finally:
        printer.stop()
    output = capsys.readouterr().out
    assert '3/10 leaves done' in output and '17 external CSFs so far' in output
    assert printer._thread is None


def test_native_progress_and_printed_summary(capsys):
    op, e, c, _, _ = case()
    events = []
    result = op.enpt2(e, c, 1e-3, progress=events.append)
    assert [event['phase'] for event in events] == ['preparing', 'prepared']
    assert events[-1]['corrections'] == result.corrections.tolist()
    np.testing.assert_allclose(events[-1]['extrapolated_corrections'], result.extrapolated_corrections,
                               rtol=0, atol=0)
    snapshot = op._state[1].prefix_enpt2_progress()
    assert not snapshot['running'] and snapshot['completed_leaves'] == snapshot['total_leaves']
    op.enpt2(e, c, 1e-3, progress=True)
    output = capsys.readouterr().out
    assert 'ENPT2 | deterministic pass' in output and 'PT2(eps2) =' in output
    assert 'extrapolated to eps2 -> 0 from 12 screening levels' in output
