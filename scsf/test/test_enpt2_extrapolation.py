"""Multi-level deterministic ENPT2 sums and their eps2 -> 0 extrapolation."""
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
        with op._prefix_session(energies, vectors, _eps2_deterministic=grid[-1], _levels=grid) as session:
            levels = session._level_energies.sum(axis=0).T
            np.testing.assert_array_equal(session._levels, grid)
            np.testing.assert_allclose(levels[-1], session._baseline, rtol=0, atol=1e-14)
        for value, eps2 in zip(levels, grid):
            np.testing.assert_allclose(value, op._reference_enpt2(energies, vectors, eps=eps2).corrections,
                                       rtol=0, atol=1e-12)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_single_root_level_sums_follow_generation_bounds():
    op, e, c = single_root_case()
    grid = screening_grid(1e-4, 9)
    result = op.deterministic_enpt2(e, c, 1e-4, levels=9)
    np.testing.assert_array_equal(result.screening_levels, grid)
    for value, eps2 in zip(result.level_corrections, grid):
        np.testing.assert_allclose(value, op._reference_enpt2(e, c, eps=eps2).corrections, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.level_corrections[-1], result.corrections, rtol=0, atol=1e-14)


def test_deterministic_result_reports_extrapolation_only_with_a_grid():
    op, e, c = single_root_case()
    result = op.deterministic_enpt2(e, c, 1e-4)
    assert result.screening_levels.shape == (12,) and result.level_corrections.shape == (12, 1)
    assert result.extrapolated_corrections.shape == (1,) and np.all(result.extrapolation_uncertainties > 0)
    assert result.stats['extrapolation']['screening_levels'] == result.screening_levels.tolist()
    assert result.precision_status == 'screened'
    for disabled in (op.deterministic_enpt2(e, c, 1e-4, levels=1), op.deterministic_enpt2(e, c, 0.)):
        assert disabled.screening_levels is None and disabled.extrapolated_corrections is None
    with pytest.raises(ValueError, match='levels'):
        op.deterministic_enpt2(e, c, 1e-4, levels=0)
    with pytest.raises(ValueError, match='2 to 16'):
        op.deterministic_enpt2(e, c, 1e-4, levels=17)


@pytest.mark.parametrize('grid', [[1e-3], [1e-3, 2e-3, 1e-4], [1e-3, 5e-4], [1e-3]*17, [np.nan, 1e-4]])
def test_native_rejects_invalid_screening_grids(grid):
    op, e, c = single_root_case()
    with pytest.raises(ValueError, match='screening levels'):
        op._prefix_session(e, c, _eps2_deterministic=1e-4, _levels=grid)
    assert np.isfinite(op.matvec(c[:, 0])).all()


def test_screening_grid():
    np.testing.assert_allclose(screening_grid(1e-4, 4), 1e-4*3**np.array([1.5, 1., .5, 0.]))
    assert screening_grid(1e-4, 4)[-1] == 1e-4
    for bad in [dict(eps2=0.), dict(eps2=1e-4, levels=1), dict(eps2=1e-4, levels=17), dict(eps2=1e-4, spacing=1.)]:
        with pytest.raises(ValueError):
            screening_grid(**bad)


def lognormal_series(levels=12, limit=-0.1):
    """E2 on a sqrt(3) grid whose steps are exactly exp(quadratic in ln eps)."""
    grid = screening_grid(1e-6, levels)
    x = np.log(np.concatenate([grid, 1e-6*3**(-np.arange(1, 200)/2)]))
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


def test_cli_prints_extrapolated_corrections(capsys):
    argv = ['--integrals', 'scsf/test/data/lih_sto3g.npz', '--eps', '.05', '--enpt2-deterministic', '1e-4',
            '--nthreads', '2', '--quiet']
    csf_driver.main(argv)
    output = capsys.readouterr().out
    assert 'root=0 enpt2_extrapolated=' in output and 'extrapolation_uncertainty=' in output
    csf_driver.main(argv+['--enpt2-levels', '1'])
    assert 'enpt2_extrapolated' not in capsys.readouterr().out
    for bad in ('0', '17'):
        with pytest.raises(SystemExit):
            csf_driver.main(argv+['--enpt2-levels', bad])
