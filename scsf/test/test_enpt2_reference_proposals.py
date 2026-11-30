"""Historical proposal identities, independent of production algorithms."""
import numpy as np
import pytest

def test_gamma_variance_identity_matches_exact_histograms():
    from benchmarks.source_enpt2_gamma import exact_variance
    from benchmarks.source_enpt2_proposals import fixtures, measure
    for fixture in fixtures():
        b = np.array(fixture['b'])
        matrix = b.T @ (b/np.array(fixture['denominators'])[:, None])
        coefficient = [np.asarray(c) for c in fixture['coefficients']]
        norms = np.array([sum(c*c) for c in coefficient])
        for generators in (0, 1):
            residual = matrix.copy()
            head = np.argsort(-norms, kind='stable')[:generators]
            residual[np.ix_(head, head)] = 0.
            for gamma in (0., 1., 2.):
                score = np.ones(len(coefficient)) if gamma == 0 else np.array([sum(abs(c)**gamma) for c in coefficient])
                p = score/score.sum()
                variance = exact_variance(residual, p, 4)
                expected = measure(fixture, 4, generators, gamma, 0)['single_sample_variance']
                assert float(variance) == pytest.approx(expected, abs=1e-11, rel=1e-10)


def test_gamma_zero_counts_nonzero_selected_csfs():
    from benchmarks.source_enpt2_gamma import coefficient_proposals
    values=np.array([.5,-.5,0.,.7])
    p,_=coefficient_proposals(values,np.array([0,3,4]),np.array([0,1]),[0.,1.,2.])
    np.testing.assert_allclose(p[0],[2/3,1/3],atol=1e-15)
    np.testing.assert_allclose(p[1],np.array([1.,.7])/1.7,atol=1e-15)
    np.testing.assert_allclose(p[2],np.array([.5,.49])/.99,atol=1e-15)

