"""Independent small multiroot, partial-spin-rank ENPT2 fixture."""
import numpy as np
import scsf
from .oracle import random_hamiltonian, hamiltonian_block
from ..test_point_group import basis, spatial_integrals

def case(threads=2, layout='dense', symmetric=False):
    symmetry = scsf.PointGroup('C2', [0, 1, 1, 0, 0]) if symmetric else None
    ham = spatial_integrals(symmetry)[0] if symmetric else random_hamiltonian(5, seed=45)
    if symmetric:
        ham = scsf.Hamiltonian(ham.ecore, ham.one_mo, ham.two_mo, symmetry=symmetry)
    reference = ham
    if layout == 'packed':
        ham = scsf.PackedHamiltonian.from_dense(ham)
    elif layout == 'block':
        ham = scsf.BlockPackedHamiltonian.from_dense(ham, symmetry=symmetry)
    labels = ['uudd0', 'udud0', '22000', '0u2d0', '2u0d0', 'uu0dd']
    vectors = np.random.default_rng(37).normal(size=(len(labels), 2))
    vectors /= np.linalg.norm(vectors, axis=0)
    energies = np.array([-30., -29.])+ham.ecore
    op = scsf.csf_structured_op(ham, basis(5, 4, 0, labels, symmetry=symmetry), nthreads=threads)
    external = [a for a in basis(5, 4, 0) if a not in labels]
    native = list(op.labels(native=True))
    groups = list(dict.fromkeys(label.translate(str.maketrans('ud', '11')) for label in native))
    elements = hamiltonian_block(reference, external, labels, 0)
    b = np.zeros((len(external), len(groups), 2))
    for i, label in enumerate(labels):
        g = groups.index(label.translate(str.maketrans('ud', '11')))
        b[:, g, :] += elements[:, i, None]*vectors[i]
    diagonal = np.diag(hamiltonian_block(reference, external, external, 0))
    denominators = energies[None, :]-ham.ecore-diagonal[:, None]
    return op, energies, vectors, b, denominators


