"""Multi-level deterministic ENPT2 sums and their eps2 -> 0 extrapolation."""
import json
import numpy as np
import pytest
import scsf
from scsf.drivers import csf_driver
from scsf.enpt2_extrapolation import extrapolate, screening_grid
from .reference.enpt2_cases import case
from .reference.oracle import random_hamiltonian
from .test_point_group import basis


def single_root_case():
    ham = random_hamiltonian(8, seed=71)
    labels = list(basis(8, 8, 0))[::5]
    c = np.random.default_rng(4).normal(size=len(labels)); c /= np.linalg.norm(c)
    return scsf.csf_structured_op(ham, basis(8, 8, 0, labels), nthreads=2), np.array([-80.]), c[:, None]


@pytest.mark.parametrize('threads,layout', [(1, 'dense'), (4, 'packed'), (4, 'block')])
def test_level_sums_equal_separate_screened_passes(threads, layout):
    op, e, c, _, _ = case(threads, layout, symmetric=True)
    for energies, vectors, grid in [(e, c, [.4, .2, .1, .05, .02]),
                                    (e[:1], c[:, :1], [.3, .1, .03, .01])]:
        run = op._prefix_pass(energies, vectors, grid[-1], levels=grid)
        levels = run.level_energies.sum(axis=0).T
        np.testing.assert_array_equal(run.levels, grid)
        np.testing.assert_allclose(levels[-1], run.corrections, rtol=0, atol=1e-14)
        for value, eps2 in zip(levels, grid):
            np.testing.assert_allclose(value, op._reference_enpt2(energies, vectors, eps=eps2).corrections,
                                       rtol=0, atol=1e-12)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_single_root_level_sums_follow_generation_bounds():
    op, e, c = single_root_case()
    grid = screening_grid(1e-4, 9)
    result = op.enpt2(e, c, 1e-4, levels=9)
    np.testing.assert_array_equal(result.screening_levels, grid)
    for value, eps2 in zip(result.level_corrections, grid):
        np.testing.assert_allclose(value, op._reference_enpt2(e, c, eps=eps2).corrections, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.level_corrections[-1], result.corrections, rtol=0, atol=1e-14)


def test_deterministic_result_reports_extrapolation_only_with_a_grid():
    op, e, c = single_root_case()
    result = op.enpt2(e, c, 1e-4)
    assert result.screening_levels.shape == (12,) and result.level_corrections.shape == (12, 1)
    assert result.extrapolated_corrections.shape == (1,) and np.all(result.extrapolation_uncertainties > 0)
    assert result.stats['extrapolation']['screening_levels'] == result.screening_levels.tolist()
    np.testing.assert_array_equal(result.extrapolated_energies, result.variational_energies
                                  + result.extrapolated_corrections)
    assert not result.exact
    for disabled in (op.enpt2(e, c, 1e-4, levels=1), op.enpt2(e, c, 0.)):
        assert disabled.screening_levels is None and disabled.extrapolated_corrections is None
        assert disabled.extrapolated_energies is None
    with pytest.raises(ValueError, match='levels'):
        op.enpt2(e, c, 1e-4, levels=0)
    with pytest.raises(ValueError, match='2 to 16'):
        op.enpt2(e, c, 1e-4, levels=17)


@pytest.mark.parametrize('grid', [[1e-3], [1e-3, 2e-3, 1e-4], [1e-3, 5e-4], [1e-3]*17, [np.nan, 1e-4]])
def test_native_rejects_invalid_screening_grids(grid):
    op, e, c = single_root_case()
    with pytest.raises(ValueError, match='screening levels'):
        op._prefix_pass(e, c, 1e-4, levels=grid)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_screening_grid():
    np.testing.assert_allclose(screening_grid(1e-4, 5), 1e-4*10**np.array([1., .75, .5, .25, 0.]), rtol=1e-15)
    assert screening_grid(1e-4, 5)[-1] == 1e-4 and screening_grid(1e-4, 5)[0] == 1e-4*10.
    np.testing.assert_allclose(screening_grid(1e-4, 3, per_decade=1), [1e-2, 1e-3, 1e-4], rtol=1e-15)
    for bad in [dict(eps2=0.), dict(eps2=1e-4, levels=1), dict(eps2=1e-4, levels=17),
                dict(eps2=1e-4, per_decade=0), dict(eps2=1e-4, per_decade=2.5)]:
        with pytest.raises(ValueError):
            screening_grid(**bad)


def lognormal_series(levels=12, limit=-0.1):
    """E2 on the default grid whose steps are exactly exp(quadratic in ln eps)."""
    grid = screening_grid(1e-6, levels)
    x = np.log(np.concatenate([grid, 1e-6*10**(-np.arange(1, 200)/4)]))
    steps = -np.exp(-2.-.4*(x[0]-x)-.06*(x[0]-x)**2)
    tails = np.cumsum(steps[::-1])[::-1]       # sum of every later step
    return grid, limit-np.concatenate([tails[1:], [0.]])[:levels], limit


def test_extrapolation_recovers_a_lognormal_tail():
    grid, energies, limit = lognormal_series()
    result = extrapolate(grid, energies)
    assert result.methods == ('lognormal',) and result.windows == (5,)
    finest_error = abs(energies[-1]-limit)
    assert abs(result.corrections[0]-limit) < 1e-3*finest_error
    assert result.uncertainties[0] >= abs(result.corrections[0]-limit)
    np.testing.assert_array_equal(result.finest, energies[-1:])
    # Roots are independent columns.
    two = extrapolate(grid, np.stack([energies, 2*energies], axis=1))
    np.testing.assert_allclose(two.corrections, [result.corrections[0], 2*result.corrections[0]], rtol=1e-12)


def test_sign_changing_steps_keep_the_finest_level():
    grid = screening_grid(1e-6, 8)
    energies = np.array([-.090, -.095, -.098, -.0995, -.1, -.10002, -.09999, -.10001])
    result = extrapolate(grid, energies)
    assert result.methods == ('none',) and result.corrections[0] == energies[-1]
    assert result.uncertainties[0] == pytest.approx(3e-5)   # largest of the last three steps
    with pytest.raises(ValueError):
        extrapolate(grid[::-1], energies)
    with pytest.raises(ValueError):
        extrapolate(grid, energies[:-1])


def test_cli_prints_extrapolated_corrections(capsys, tmp_path):
    argv = ['--integrals', 'scsf/test/data/lih_sto3g.npz', '--eps', '.05', '--enpt2-eps2', '1e-4',
            '--nthreads', '2', '--nroots', '2', '--quiet']
    csf_driver.main(argv+['--results-json', str(tmp_path/'r.json')])
    output = capsys.readouterr().out
    saved = json.loads((tmp_path/'r.json').read_text())['enpt2']
    assert len(saved['screening_levels']) == 12 and np.shape(saved['level_corrections']) == (12, 2)
    table = output.split('PT2 at each screening threshold')[1].split('Final energies')[0]
    for eps2, values in zip(saved['screening_levels'], saved['level_corrections']):
        row = next(line for line in table.splitlines() if line.strip().startswith(f'{eps2:.3e}'))
        assert all(f'{value:.9f}' in row for value in values)
    assert '-> 0 (extrapolated)' in table and 'root 1:' in table
    final = output.split('Final energies (Eh)')[1]
    assert 'E(var) + PT2(eps2 -> 0)' in final and '± extrapolation uncertainty' in final
    assert 'Excitation energies relative to root 0 (eV)' in final
    csf_driver.main(argv+['--enpt2-levels', '1'])
    output = capsys.readouterr().out
    assert 'screening threshold' not in output and 'eps2 -> 0' not in output
    for bad in ('0', '17'):
        with pytest.raises(SystemExit):
            csf_driver.main(argv+['--enpt2-levels', bad])


@pytest.mark.parametrize('threads', [1, 3])
def test_level_sums_with_more_than_eight_roots(threads):
    ham = random_hamiltonian(8, seed=71)
    labels = list(basis(8, 8, 0))[::5]
    roots = 11
    c = np.linalg.qr(np.random.default_rng(9).normal(size=(len(labels), roots)))[0]
    e = -80. - .1*np.arange(roots)
    op = scsf.csf_structured_op(ham, basis(8, 8, 0, labels), nthreads=threads)
    grid = [.3, .1, .03, .01]
    run = op._prefix_pass(e, c, grid[-1], levels=grid)
    levels = run.level_energies.sum(axis=0).T
    assert levels.shape == (len(grid), roots)
    np.testing.assert_allclose(levels[-1], run.corrections, rtol=0, atol=1e-14)
    for value, eps2 in zip(levels, grid):
        np.testing.assert_allclose(value, op._reference_enpt2(e, c, eps=eps2).corrections, rtol=0, atol=1e-12)
