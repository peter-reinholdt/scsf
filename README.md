# SCSF

Spin-adapted selected configuration interaction with configuration state
functions (CSFs). SCSF provides

- heat-bath CI (HCI) selection of CSFs or complete configurations, with a
  Davidson solver for one or several roots;
- Epstein–Nesbet second-order perturbation theory (ENPT2) for the remaining
  space, extrapolated to the unscreened limit;
- natural orbitals, D2h-subgroup point-group symmetry and target irreps;
- spin-summed one- and two-particle (transition) density matrices;
- variational singlet polarizabilities.

Hamiltonian products run in a threaded C++ extension over occupation blocks,
with exact N−2, CIH, N−1 and particle–hole kernels.

## Installation

Python 3.10+, a C++17 compiler and NumPy/SciPy are required; pybind11 headers
are bundled.

```sh
python -m pip install --no-build-isolation -e .
# or, in a checkout whose Python dependencies are already installed:
python setup.py build_ext --inplace
```

Install `.[molecule]` to run from XYZ geometries with PySCF, and `.[profile]`
for the benchmark tools. `EXTRA_CXXFLAGS` passes compiler options such as
`-march=native`.

## Quick start

```sh
# Selected CI from an integral snapshot, then ENPT2
python -m scsf --integrals scsf/test/data/lih_sto3g.npz --eps 1e-2 --enpt2

# From a geometry (PySCF), frozen core, two roots in the A1 irrep
python -m scsf --xyz examples/water.xyz --basis cc-pvdz --ncore 1 --nroots 2 --target-irrep A1 --enpt2

# Natural orbitals from a pilot SCI run
python -m scsf --integrals scsf/test/data/lih_sto3g.npz --natorb sci

# Static polarizability
python -m scsf.drivers.polarizability --xyz examples/water.xyz --basis sto-3g
```

The installed commands are `scsf` and `scsf-polarizability`. `--help` lists
every option.

## Selected CI

Starting from a reference (by default the aufbau occupation, or
`--reference 22ud`, right-padded with zeros), each HCI step adds the CSFs whose
coupling `|H_ai c_i|` to the current wavefunction reaches `--eps`, and solves
for `--nroots` roots. `--selection-unit configuration` adds complete
occupations instead of individual spin couplings. The run stops after a step
that grows the space by at most `--stop-growth-fraction` (default 1%), once the
enlarged space is solved; `--stop-growth-fraction 0` continues until no CSF is
added.

`--start-guess cis` seeds the first space with every coupling of the
reference configuration and its singly excited configurations (restricted to
the target irrep, if any). The first Davidson solve is then a spin-adapted
CIS, which gives better starting vectors for excited roots.

`--two-s` sets twice the total spin and `--ncore` freezes core orbitals (XYZ
input). The Davidson solver takes `--davidson-tol`, an exact leading-block
preconditioner (`--davidson-block-size`) and Jacobi–Davidson corrections
(`--davidson-jd-iterations`). `--kernel` chooses the Hamiltonian product
kernel; N−2 is the default.

### Orbitals and symmetry

XYZ input uses the real orbital irreps of the largest supported point group
(D2h and its subgroups). Choose a subgroup with `--point-group C2v` or disable
symmetry with `--no-point-group`. `--target-irrep A1` (or the numeric irrep
code) restricts the CI to one irrep; the default reference is chosen in that
sector. Integral snapshots carry their own orbital irreps.

`--natorb sci` (or bare `--natorb`) runs a pilot SCI with the same settings,
diagonalizes the root-averaged spin-summed 1-RDM within each orbital irrep and
reruns SCI in natural orbitals of descending occupation. With XYZ input,
`--natorb mp2` and `--natorb ccsd` use the PySCF 1-RDM instead. All active
orbitals are kept, and `--reference` refers to the orbital order of each run.

## Perturbative correction (ENPT2)

`--enpt2` adds the Epstein–Nesbet correction after the final Davidson solve.
One deterministic pass visits every external CSF connected to the variational
space and skips couplings whose bound `|H_ai c_i|` falls below `eps2` hartree.
`--enpt2-eps2 EPS2` sets the cutoff (default `0.01 * --eps`; implies
`--enpt2`), and `--enpt2-eps2 0` gives exact PT2.

A positive cutoff makes PT2 too small in magnitude. In the same pass, PT2 is
also accumulated at `--enpt2-levels` coarser thresholds (default 12, four per
decade: `EPS2*10**(j/4)`), about 10–15% extra cost, and extrapolated to
`eps2 -> 0` from the decay of the differences between thresholds. The output
lists PT2 at every threshold, the extrapolated value and how each root was
extrapolated. The extrapolation uncertainty is an empirical estimate, not a
bound; when the differences have not settled into a steady decay, the
extrapolated value is the finest-threshold value with an uncertainty from the
recent differences. Lower `eps2` (it costs roughly in proportion to the visited
couplings) when the uncertainty is too large for the quantity of interest.
`--enpt2-levels 1` turns the grid off.

## Output

The driver reports each HCI step and the Davidson iterations, then a results
section:

- the HCI history (CSFs, additions, energies and wall time per step) and the
  reason for stopping;
- variational energies with Ritz residuals and, for several roots, excitation
  energies in eV;
- with ENPT2, PT2 at every screening threshold and a final table of
  `E(var)`, `PT2(eps2)`, `E(var) + PT2(eps2)` and the extrapolated values with
  their uncertainty, roots as columns;
- a timing table and the tracked peak memory.

`--quiet` keeps one line per HCI step plus the results; `--sci-stats` adds
detailed counters. `--results-json PATH` also writes the results (energies,
HCI history, PT2 with its screening levels, timings) for scripts.

## Threads and memory

Both commands default to one native worker per available physical core (up to
256); `--nthreads` overrides this. On Linux, `--worker-cpus 4 6 ...` pins the
workers to the listed CPUs. Davidson linear algebra uses NumPy's BLAS, which is
controlled separately with `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` or
`OMP_NUM_THREADS`.

`--max-mem 4GiB` caps the tracked native allocations (HCI tables, schedules,
coefficients, product arrays and the ENPT2 workspace); an insufficient cap
raises a memory error. Process memory also includes integrals, the basis and
Python arrays. The default is unlimited.

## Python API

```python
import numpy as np
import scsf

ham, nelec = scsf.load_hamiltonian("scsf/test/data/lih_sto3g.npz")
wfn = scsf.csf_wfn(ham.nbasis, nelec, 0)
wfn.add_all_csfs()
op = scsf.csf_structured_op(ham, wfn, strategy="nminus2")
y = op.matvec(np.ones(len(wfn)))
```

`matvec`, `matmat` and `diagonal` use the order in which CSFs were added; the
`native_*` methods and `select_hci` use the internal occupation-block order
(`op.to_native_order(c)` converts). [examples/hci.py](examples/hci.py) shows
an HCI loop.

### ENPT2

```python
result = op.enpt2(energies, vectors)        # eps2 = 0.01 * eps of the last select_hci
result = op.enpt2(energies, vectors, 1e-5)  # explicit eps2 in hartree
result.corrections                  # PT2 at eps2, one per root
result.extrapolated_corrections     # eps2 -> 0
result.extrapolation_uncertainties  # empirical estimate, not a bound
result.extrapolated_energies        # energies + extrapolated PT2
exact = op.enpt2(energies, vectors, 0.)
```

Pass total variational energies (including `ecore`) and normalized vectors;
`native_enpt2` takes vectors in native order. Without `eps2`, the cutoff is
`0.01 * eps_variational`, which defaults to the threshold of the operator's last
`select_hci`; for a space built otherwise, pass `eps2` or `eps_variational`.
`levels=` sets the screening grid (`1` disables it). The result also holds the
grid (`screening_levels`, `level_corrections`), denominator diagnostics and
timing and memory statistics. `progress=True` prints status and a heartbeat; a
callable instead receives event dictionaries. A nonzero amplitude with a
denominator within `1e-10` hartree of zero raises an error.

### Integrals and symmetry

`scsf.Hamiltonian(ecore, one, two)` takes dense ERIs `two[p,r,q,s] = (pq|rs)`;
`PackedHamiltonian` stores eightfold-packed ERIs and `BlockPackedHamiltonian`
the symmetry-allowed blocks only. Describe orbital symmetry with
`scsf.PointGroup("C2v", orbital_irreps)` and pass `symmetry=` (and optionally
`target_irrep=`) to `csf_wfn` and `csf_dimension`. `scsf.save_hamiltonian` and
`scsf.load_hamiltonian` write and read snapshots with `ecore`, `one`, optional
`nelec`, one ERI payload and, if labeled, the point group and orbital irreps.
A saved basis can be reloaded with `csf_wfn.from_file()`.

`csf_one_electron_product` applies spin-scalar one-electron operators,
including complex nonsymmetric matrices.

### Density matrices

`op.native_rdm1(c)` and `op.native_rdm2(c)` return spin-summed density
matrices in native order, and `op.native_transition_rdm1(bra, ket)` /
`op.native_transition_rdm2(bra, ket)` transition densities. The 1-RDM is
indexed `[p,q]` (creation, annihilation); the 2-RDM uses physicist order
`[p,r,q,s]`, so `0.5 * np.sum(ham.two_mo * rdm2)` is the two-electron energy.
`op.native_rdms(c)` returns both with memory counters, and `layout="blocks"`
returns a `BlockRDM2` (`to_dense()`, `eri_projection()`). The 2-RDM routines
accept `max_output_bytes` (default 256 MiB), `max_link_bytes` and
`max_workspace_bytes`. `op.native_density_energy(c)` or `(bra, ket)` contracts
with the integrals without forming the four-index density.

## Development

Run `python -m pytest -q` after building.

SCSF is licensed under GPL-3.0-or-later. Bundled pybind11 has its own license
in `LICENSE.pybind11`.
