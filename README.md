# SCSF

Spin-adapted selected configuration interaction using genealogically coupled
configuration state functions. The native occupation-block operator implements
exact N−2, CIH, N−1 and particle–hole Hamiltonian products. Python drivers
provide Davidson CI, HCI selection, and variational singlet
polarizabilities.

## Build

Python 3.10+, a C++17 compiler and NumPy/SciPy are required. Pybind11 headers are
bundled. The native extension uses standard C++ threads.

```sh
python -m pip install --no-build-isolation -e .
# For an offline checkout with its Python dependencies already installed:
python setup.py build_ext --inplace
```

Install `.[molecule]` for XYZ/PySCF inputs and `.[profile]` for benchmark tools.
`EXTRA_CXXFLAGS` can supply compiler options such as `-march=native`.

## Energy and response

```sh
python -m scsf --integrals scsf/test/data/lih_sto3g.npz
python -m scsf --xyz examples/water.xyz --basis cc-pvdz --ncore 1 --reference 2222
python -m scsf --xyz examples/water.xyz --basis sto-3g --target-irrep A1
python -m scsf --integrals scsf/test/data/lih_sto3g.npz --natorb sci
python -m scsf --xyz examples/water.xyz --basis sto-3g --ncore 1 --natorb ccsd
python -m scsf --integrals scsf/test/data/lih_sto3g.npz --kernel cih --selection-unit configuration
python -m scsf.drivers.polarizability --xyz examples/water.xyz --basis sto-3g
```

The installed commands are `scsf` and `scsf-polarizability`. N−2 is the
default Hamiltonian kernel. HCI selects individual spin couplings by default.
Use `--selection-unit configuration` to add complete occupations.
The energy driver stops after adding a batch of at most 1% of the current CSF
count and converging all requested roots in the enlarged space. Set
`--stop-growth-fraction 0` for strict selection through a zero-addition step.
The driver right-pads `--reference` with zeros to fill the active orbital space.

XYZ input uses real orbital irreps of the largest supported point group by
default. Supply a subgroup such as `--point-group C2v` to choose it
explicitly, or `--no-point-group` to disable symmetry. The supported
groups are `D2h` and its subgroups. Use `--target-irrep A1` (or the subgroup's
numeric irrep code) to restrict the CI. The default seed is chosen in that
sector, and an explicit reference must belong to it. A labeled calculation
without a target retains seed-driven selection. The polarizability driver
uses the same options and grows response spaces in the sectors connected by the property.

Use `--natorb sci` (or bare `--natorb`) to generate natural orbitals from a
pilot SCI run with the same selection settings. The driver diagonalizes the
spin-summed 1-RDM, averaged equally over the requested roots, and starts a new
SCI run in descending natural occupation order. SCI natural orbitals work with
XYZ and integral snapshots. With XYZ input, `--natorb mp2` and `--natorb ccsd`
use the corresponding PySCF 1-RDM before running SCI. These modes honor
`--ncore`. All modes retain every active orbital and interpret `--reference`
in the orbital order of each run. With point-group symmetry, the natural
orbital rotation diagonalizes the 1-RDM within each orbital irrep.

Both commands default to one native worker per available physical core,
up to 256. Set `--nthreads` to override the worker count, which includes
the calling thread. On Linux, `--worker-cpus` pins each energy driver worker
to a distinct allowed logical CPU in the order listed. For example,
`--nthreads 2 --worker-cpus 4 6` pins workers to CPUs 4 and 6 if both are
in the process's allowed CPU set.

NumPy and SciPy use their linked BLAS library for Davidson linear algebra.
Set `OPENBLAS_NUM_THREADS` for pthreads OpenBLAS, `MKL_NUM_THREADS` for MKL,
or `OMP_NUM_THREADS` for an OpenMP BLAS before launching the driver.
`--nthreads` controls the native SCSF workers independently.

`--max-mem 4GiB` sets one shared limit for the tracked native allocation
sizes, including HCI transfer tables, schedules, spin coefficients, caches,
and the full RHS block's product arrays. The default is unlimited. An
insufficient limit raises a memory error. Process RSS also includes the
integral input, the basis, Python and Davidson arrays, and other workspace.
The Python constructor accepts the same limit as `max_mem` in bytes.

The energy driver prints HCI growth, per-iteration Davidson timings and a
final phase table by default. Use `--quiet` for summaries and the table, or
`--sci-stats` for detailed counters. The energy driver also supports an exact
leading-block preconditioner and Jacobi–Davidson corrections.

ENPT2 uses stratified sampling of exclusive, adaptive occupation prefixes and
caches complete zero-cutoff contributions. Use `--enpt2` after the final Davidson
solve. The accuracy control is `--enpt2-relative-error` (default `0.002`),
which requests an estimated one-sigma error relative to the PT2 correction for
every root, or alternatively `--enpt2-error EH`, an absolute one-sigma target in
hartree for every root (useful for energy differences and for corrections near
zero). Either implies `--enpt2`; set it to zero for exact PT2. `--enpt2-seed` controls reproducibility;
`--enpt2-checkpoint path.npz` saves progress and resumes a compatible calculation.
For a fixed-cutoff estimate without sampling, `--enpt2-deterministic EPS2`
(implies `--enpt2`) runs only the screened deterministic pass: couplings whose
bound falls below `EPS2` hartree are dropped for whole occupation pairs. A
positive `EPS2` is biased and reports `precision_status=screened` with zero
standard error; `EPS2=0` is exact. It excludes `--enpt2-relative-error` and
`--enpt2-checkpoint`. The Python equivalents are `op.deterministic_enpt2(energies,
vectors, eps2)` and `native_deterministic_enpt2`.
The driver reports corrections, standard errors and a precision status. During
ENPT2 it prints numbered steps (deterministic pass, pilot, threshold choice with
predicted times, sampling), a running `PT2 ≈ value ± error` estimate after each
sampling batch, and a heartbeat whose interval grows from 10 s to at most one
minute. The result line separates the deterministic part from the sampled
remainder and compares the achieved relative error with the target. `--quiet`
suppresses these updates.

## Python API

```python
import numpy as np
import scsf

with np.load("scsf/test/data/lih_sto3g.npz", allow_pickle=False) as data:
    ham = scsf.Hamiltonian(float(data["ecore"]), data["one"], data["two"])
    nelec = int(data["nelec"])

wfn = scsf.csf_wfn(ham.nbasis, nelec, 0)
wfn.add_all_csfs()
op = scsf.csf_structured_op(ham, wfn, strategy="nminus2")
y = op.matvec(np.ones(len(wfn)))
```

`matvec`, `matmat` and `diagonal` use the submitted CSF order. The
`native_*` methods and the HCI selector use occupation-block order.
The driver remaps the previous Davidson vectors when selected rows move.
[HCI example](examples/hci.py).

```python
result = op.enpt2(energies, coefficients, eps_variational=1e-3, relative_error=2e-3, seed=11)
absolute = op.enpt2(energies, coefficients, eps_variational=1e-3, absolute_error=1e-5)  # hartree
print(result.corrections, result.standard_errors, result.precision_status)
exact = op.enpt2(energies, coefficients, relative_error=0)
```

`enpt2` accepts public CSF rows; `native_enpt2` accepts native occupation-block
rows. Pass total variational energies including `ecore` and matching signed,
normalized Ritz vectors. `ENPT2Result` contains per-root corrections, corrected
energies, covariance, relative standard errors, evaluated denominator diagnostics
and timing/memory statistics. ENPT2 uses the operator's `max_mem` budget and
supports dense, packed and symmetry-blocked integrals. A nonzero amplitude with
an absolute denominator at or below `1e-10` hartree raises an error.

Pass `progress=True` to any of the ENPT2 entry points for flushed stage messages
and a heartbeat. Alternatively pass a callable receiving progress dictionaries on
the calculation thread. A diagnostic pilot estimate is labelled as such. Batch
events carry `partial_corrections` and `partial_standard_errors` once every
stratum has at least two completed leaves: planned samples are evaluated in a
seeded random order (independent of the sampling RNG), so the completed leaves
form a stratified random sample and the running estimate ends at the final
result. Reporting does not change the selected sample or the precision decision.
Callbacks run at stage/batch barriers; the built-in heartbeat polls read-only
native counters in a background thread.

Results expose `prefix_paths`, `external_csfs_per_leaf` and
`deterministic_external_csfs_per_leaf`. These count unique external CSFs visited
in each exclusive leaf, once for all roots, including zero-amplitude candidates.
The deterministic pass visits only screened candidates. Fine counts are exact
after evaluating a leaf and `-1` for unknown leaves; they are not predictions of
the entire formal Hilbert space. `session.external_csfs_per_leaf` returns the
current counts. Checkpoints retain available counts; old caches without counts
remain unknown until evaluated again.

The planner starts from the root occupation prefix and splits expensive regions
using bounded structural probes. The resulting leaves can have different depths;
all remain exclusive and cover the external space. Execution can subdivide a
sampled leaf further while reducing all its children back to the same observation.
There is no coefficient-probability exponent or user prefix-depth parameter.

The screened deterministic cutoff starts at `eps2_deterministic = 0.01 * eps_variational`,
or one step finer (`0.01/3 * eps_variational`) for relative targets of `0.002` or tighter,
including the default; absolute targets start at `0.01`.
After the pilot, the pilot leaves are also screened at one third, one ninth, ...
of that cutoff. These probes predict both the cost of a complete deterministic
pass and the terminal sampling work at each candidate. When a finer cutoff is
predicted to lower the remaining time, the deterministic baseline is recomputed
once at that cutoff before the terminal draw; the strata and pilot are retained.
Large basis sets typically refine (ozone/aug-cc-pVTZ: 1e-5 to 3.3e-6), while
small systems keep the initial cutoff. Results record `eps2_deterministic_initial`,
`cutoff_refinements` and the probed candidates; checkpoints store the refined cutoff. The driver supplies the final HCI `--eps`
automatically. Python operators retain their last successful `select_hci`
threshold; for a loaded or manually constructed selected space, pass
`eps_variational` explicitly. An unknown threshold is not replaced by an absolute
default. A zero variational threshold gives an exact deterministic pass, and an
explicit `relative_error=0` request bypasses screening without requiring selection
metadata. The actual thresholds and ratio are recorded in result statistics.
The ratio was selected for the default precision using
[water, ozone, benzene and two-root N2 tests](benchmarks/records/deterministic-ratio/README.md).

A bounded pilot chooses a fixed terminal stratified sample or exact census.
The production draw is fresh. `target_met` means every root's **estimated**
`sigma_PT2 / abs(E_PT2)` meets the request; it does not bound the actual error.
`precision_miss` and `unresolved_zero_variance` are explicit outcomes, with no
redraw-until-success loop. `complete` means exact population exhaustion and zero
sampling uncertainty, including for an exactly zero correction. Tight targets
can legitimately favor a census. Internal policies remain subject to the
[calibration plan](plans/stratified-cached-prefix-enpt2-production-plan.md).

To reuse exact block energies or resume an interrupted experiment:

```python
with op.prepare_enpt2(energies, coefficients, eps_variational=1e-3, seed=11) as session:
    try:
        result = session.estimate(relative_error=2e-3)
    finally:
        session.save_checkpoint('pt2.npz')

with op.prepare_enpt2(energies, coefficients, checkpoint='pt2.npz') as session:
    result = session.estimate(relative_error=2e-3)
```

`prepare_native_enpt2` accepts native coefficient rows. Live sessions reserve the
operator workspace; close them before products, density calculations or basis
growth. Eigenpairs are copied; integral arrays must remain unchanged. Checkpoints
validate physical inputs and variational-threshold provenance, retain the frozen leaf population and selected terminal
sample, and allow different execution resources. Interrupted calls publish no
partial estimate and resume with their original target. Successive estimates
share a cache and must not be averaged as independent measurements.

Prefix checkpoints written before the cutoff rename can still be resumed: their
stored absolute cutoff and frozen experiment are preserved. If their variational
threshold is known, its actual stored ratio is recorded; it is not silently
replaced by the new default. Saving upgrades the checkpoint to the current schema.

The experimental source/owner/comb samplers, legacy uniform sampler and their
cutoff/sample-count/depth options have been retired. Historical experiments and
negative results remain under `benchmarks/records/stage5` and `stage6`.

Use `op.native_rdm1(c)` and `op.native_rdm2(c)` for spin-summed density
matrices. For transition densities, use `op.native_transition_rdm1(bra, ket)`
and `op.native_transition_rdm2(bra, ket)`. The routines take real coefficients
in the same native CSF basis. Convert public-order vectors with
`op.to_native_order(c)`. The 1-RDM is indexed by creation and annihilation
orbital `[p,q]`. The 2-RDM uses physicist order `[p,r,q,s]` and contracts
with dense ERIs as `0.5 * np.sum(ham.two_mo * rdm2)`. Both 2-RDM routines
accept `max_output_bytes`, `max_link_bytes` and `max_workspace_bytes`.
The default output cap is 256 MiB. The combined `op.native_rdms(c)` also returns memory counters.
`layout="blocks"` returns a `BlockRDM2` with directed orbital-pair blocks.
Use `to_dense()` to restore physicist order or `eri_projection()` to sum the
density entries that share each eightfold ERI. Pass `block_packed=False`
to get the projection in global eightfold order. Use
`op.native_density_energy(c)` or `op.native_density_energy(bra, ket)` to
contract directly without allocating the four-index density. Pass
`include_ecore=True` to include the core energy times the bra–ket overlap.

For fixed-space calculations, construct the operator with a saved basis
from `csf_wfn.from_file()` or enumerate the spin sector with `add_all_csfs()`.

`csf_one_electron_product` applies spin-scalar spatial operators, including
complex nonsymmetric matrices. The energy operator consumes dense, global
eightfold-packed, or point-group block-packed integrals. Dense ERIs use
`two[p,r,q,s] = (pq|rs)`.

Construct orbital metadata with `scsf.PointGroup("C2v", orbital_irreps)`.
`scsf.BlockPackedHamiltonian.from_dense(ham, symmetry=group)` packs the
lower triangle of each allowed pair-irrep block. Supply `symmetry=group`
and optionally `target_irrep` when constructing a `csf_wfn` or querying
`csf_dimension`. Array imports check symmetry-forbidden elements against
an absolute tolerance of `1e-12`. The PySCF molecular driver allows
`1e-10` hartree for residuals from numerical geometry and integration.

Use `scsf.save_hamiltonian` and `scsf.load_hamiltonian` for integral snapshots.
Snapshots store `ecore`, `one`, optional `nelec`, and one ERI payload
(`two`, `packed_eri`, or `block_packed_eri`). Labeled snapshots also
store the subgroup and active orbital irreps.

## Development

Run `python -m pytest -q` after building. Tests cover signed Hamiltonian and
property products, selection, response and the command-line drivers.

SCSF is licensed under GPL-3.0-or-later. Bundled pybind11 has its own license
in `LICENSE.pybind11`.
