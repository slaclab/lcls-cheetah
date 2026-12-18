# LCLS Cheetah-Bmad comparison

## Final deliverables

The final Cheetah lattice tracks CATHODE through END from
`lcls-lattice/bmad/models/cu_hxr/tao.init`. The final deliverables use
conda-forge Bmad `20261128.0`, the latest Linux conda release available on
2026-12-17, with physical wake normalization.
Strict accuracy and convergence criteria are not satisfied.

- [Cheetah lattice](runs/final_model/cathode_end_candidate.json)
  and [conversion/provenance](runs/final_model/conversion.json).
- [Full four-case END comparison](runs/final_validation/report.json)
  and [particle snapshots](runs/final_validation/particles.npz).
- Combined CSR+wakes phase spaces at the
  [undulator-line entrance BEGUNDH](runs/final_validation/phase_space_both_BEGUNDH.png),
  [undulator-system start HXRSTART](runs/final_validation/phase_space_both_HXRSTART.png),
  and [END](runs/final_validation/phase_space_both_END.png).
  All four cases have plots at eight checkpoints, with shared axes between codes.

Load the lattice with `dtype=torch.float64`. Use the validation runner for CSR:
ordinary Cheetah `track` applies enabled wakes but does not enable CSR or load
the source-piece CSR boundaries from the conversion report.

## Comparison contract

- Electron bunch: the same synthetic 128 particles, 250 pC total charge, and
  6 MeV reference energy at CATHODE. The original launch is retained in
  [final snapshots](runs/final_validation/particles.npz) under the `input`
  and `charges` keys; there is no separate launch file.
  This is not a cathode-emission or gun-acceleration simulation.
- The supplied Tao configuration instead launches a measured 100000-particle
  distribution at OTR2. Our launch and collective settings are explicit
  benchmark choices, not untouched Tao defaults.
- Four independent cases: collectives off, wakes only, CSR only, and both.
  CSR runs retain upstream history from CATHODE, with 32 bins, one interval
  per source piece, and unshielded 1D CSR.
- Source RF integration counts; 131072 cavity wake bins and 1048576 thin
  wall-wake bins. Bmad's fitted short-range modes are evaluated particle by
  particle, without this wake-bin parameter; CSR bins are a separate setting.
- Radiation, aperture losses, space charge, transverse wakes, and long-range
  wakes are excluded. The populated source tables represented here contain
  longitudinal short-range modes only.
- No recentering, charge renormalization, energy alignment, fitted strengths,
  or particle reordering is used to improve agreement. Unexpected losses
  and changed weights fail the comparison.

## Conversion and benchmarking workflow

Run the workflow from this project directory. The complete shell commands
and environment variables are in [Environment and reproduction](#environment-and-reproduction).
Use fresh output paths rather than overwriting the retained final results.

1. **Prepare the environment and source.** Use the required Cheetah fork and
   Bmad 20261128 installation. Set `LCLS_LATTICE`, `BMAD_PREFIX`, and
   `PYTHONPATH` as documented below. The converter reads
   `bmad/models/cu_hxr/tao.init` within the LCLS lattice checkout.
2. **Recover the benchmark launch.** Extract the original `input` coordinates
   and `charges` from [the saved snapshots](runs/final_validation/particles.npz)
   into a new NPZ with keys `input` and `charge`, using the extraction command
   below. This preserves the exact 128 particles and weights; do not generate
   a new bunch when comparing against the retained result.
3. **Convert the lattice.** Run [convert_lcls.py](convert_lcls.py) with
   `--end END --wake-convention bmad --wake-bins 131072
   --wall-wake-bins 1048576`. Its output directory contains
   `cathode_end_candidate.json` and `conversion.json`: the model, wake tables,
   aligned exits, CSR split points, and provenance.
   Conversion alone neither tracks the bunch nor certifies agreement.
4. **Benchmark against Bmad.** Run [validate_lcls.py](validate_lcls.py) with
   `--candidate` pointing to the new conversion directory, `--input` to the
   recovered launch, and `--csr-bins 32 --csr-steps 1`. The runner derives
   the TD11 or END endpoint from the conversion metadata. It checks
   model/source/library provenance, loads float64, and tracks Bmad and Cheetah
   through the four physics cases using identical launch coordinates and
   weights. CSR cases retain the full upstream history. If the loose
   collectives-off check fails, the runner stops before the collective cases.
5. **Inspect agreement and saved outputs.** Review `report.json` for per-exit
   RMS/maximum errors, first failed checkpoints, and wake/CSR-induced signal
   residuals relative to the off case. `particles.npz` preserves the tracked
   coordinates and references for further analysis. Compare the shared-axis
   phase-space plots, particularly at BEGUNDH, HXRSTART, and END. An interrupted
   ladder can leave `partial-report.json`; it is not a completed comparison.
6. **Apply the independent precision check.** Run
   [check_transport_precision.py](check_transport_precision.py) on the new
   validation directory, with a new `--output` report path. This tests the
   stricter transport-only budget separately from the main runner's loose
   baseline check. Preserve failed predicates and nonzero exits: the accepted
   final result still fails the original strict budgets, and cross-code
   agreement does not by itself establish RF, wake-grid, or CSR convergence.

To benchmark the existing model without reconverting, start at step 2 and
use `--candidate runs/final_model` in step 4. Historical local diagnostics in
[archive/](archive/) are optional investigations, not prerequisites for this
conversion/full-line workflow; their removed input data must be regenerated.

## Model implementation

### Source transport and coordinate conventions

The converter preserves source geometry, magnet strengths, RF phases and
frequencies, RF step counts, finite super-slave boundaries, and source identity
at comparison exits. Nonlinear tracking is used where supported by the source
transport. The END model includes 128 source Taylor maps, two rotation patches,
297 cavity wakes, and three thin resistive-wall wakes.

The supplied Taylor matrices are first order; increasing a global Taylor order
does not make these explicitly supplied maps nonlinear. They must be retained
rather than replaced with drifts. The Cheetah fork provides thin-wall-wake
elements and CSR support for pure reference-roll patches.

Coordinate conversion must distinguish Bmad's momentum deviation and
longitudinal coordinate from Cheetah's energy deviation and arrival time:

```text
Bmad:    pz = (P - P0)/P0, z = -beta_particle * tau
Cheetah: delta = (E - E0)/(P0*c), tau = c*(t - t_ref)
```

Use the local reference energy and particle beta, not mean beam energy,
`delta = pz`, or `tau = -z`. Preserve normalized transverse momenta, charge
weights, and particle order. The Tao interface used here does not expose
particle IDs. Reported Twiss values use charge-magnitude weighted projected
population covariances of `(x, Px/P0)` and `(y, Py/P0)`, including dispersion.

### Wake physics and CSR history

The source lattice includes `master/cu/cu_linac_wakefields.bmad`, attaching
S-band modes to L0*/K* and X-band modes to L1X*. RWWAKE3H, RWWAKE4H, and
RWWAKE5H provide the three thin wall wakes. Mode tables are read from Tao,
not replaced with amplitude fits.

The longitudinal wake is a momentum kick at fixed Bmad z, sampled in -z,
including the half-strength self term. It is not interchangeable with an
energy kick at fixed Cheetah tau. Apply the length-scaled cavity wake once
at the physical midpoint, including when RF or CSR tracking slices the cavity.
Preserve finite source-piece boundaries and upstream history for CSR; restarting
only the particles is not equivalent to uninterrupted collective tracking.

### Wake normalization

The final model uses the physical `bmad` wake convention. Bmad 20261128 includes
the [upstream normalization fix](https://github.com/bmad-sim/bmad-ecosystem/pull/2297),
which normalizes wake kicks using the particle's local reference momentum.
No legacy compatibility convention, cavity-name overrides, or fitted wake
amplitudes are used. Regenerate the model after changing source geometry,
strengths, integration counts, or Bmad libraries; the runner checks conversion
and library provenance rather than silently accepting a different reference.

## Final END results

The [final comparison](runs/final_validation/report.json) completed
all four cases. Residuals are Cheetah minus Bmad, using identical particles:

| Physics | END RMS energy | END maximum energy | END RMS tau |
|---|---:|---:|---:|
| Collectives off | 1.833 eV | 11.468 eV | 0.00318 nm |
| Wakes only | 2.376 keV | 4.260 keV | 0.542 nm |
| CSR only | 11.870 keV | 32.568 keV | 8.074 nm |
| Wakes and CSR | 21.528 keV | 93.884 keV | 2.665 nm |

At BEGUNDH, the combined residual is 22.228 keV RMS energy and 0.904 nm RMS tau.

**Accuracy limits:** all three collective comparisons and induced-signal
checks fail their configured budgets. First budget crossings are
BXH1#2 for wakes/combined and BX01#2 for CSR-only. The runner's loose
transport check passes; the [strict transport check](runs/final_transport_precision.json)
fails first at QB#1. Both validation commands returned exit status 1.

Full-line RF, wake-grid, CSR-step, and particle-count convergence are not
established. Cheetah uses a horizontal projected-path CSR
approximation, and Taylor maps receive no internal CSR kicks. Combined wake/CSR
responses are coupled, not additive; the smaller combined error does not rule
out cancellation or certify CSR accuracy. No tolerances were relaxed and failed
predicates/nonzero validation exits remain in the saved evidence.

The [Bmad-only restart control](runs/final_validation/restart_control.json)
also reproduces the six-coordinate restart observation on this release:
16.268 nm RMS exit z disagreement with upstream wakes on. Cached beta and
absolute time are not preserved by that restart, so this is not yet a
confirmed tracking defect; see [the maintainer follow-up note](bmad_issues.md).

## Experimental pyDFCSR 1D backend

The separate Cheetah branch `experiment/pydfcsr-1d` adds an opt-in adapter
importing upstream pyDFCSR 1D.
The native Cheetah solver remains the default. This is a different CSR model,
not an optimization preserving the original physics.

On the same CATHODE-to-END 128-electron, 250 pC launch, with nonlinear
transport, RF, Taylor maps, longitudinal wakes and CSR enabled, one CPU thread,
32 CSR bins and one interval per source piece, the experimental run took
56.722, 57.595 and 56.256 s after a 57.311 s warmup. Its 56.722 s median is
1.50x faster than the 85.120 s native compiled-solver median. The timed repeats
consume the same tracking generator without retaining exits; the warmup also
captures aligned exits. The timings are separate runs on a shared machine.

The speedup is **not an equivalent-physics speedup**. At END, experimental
versus Bmad particle RMS differences are 68.3 micrometres in x, 51.6 micrometres
in y, 1.04 micrometres in tau and 2.40 MeV in energy; versus native Cheetah
they are 68.3 micrometres, 51.6 micrometres, 1.04 micrometres and 2.40 MeV.
The first native energy RMS difference above 0.01 eV occurs at BXH1#2.
This experiment does not meet the existing collective agreement budgets and
does not establish numerical convergence. No experimental GPU timing was run.

pyDFCSR uses an ultrarelativistic isolated-bend model, discards earlier bend
history at each new bend, and has no transverse CSR force. The adapter uses
upstream extent binning without smoothing, linear wake interpolation, the
local reference energy and arc-length kick intervals; the native solver uses
its own deposition and projected chord lengths. A one-million-cell bend-weight
safety limit raises an error rather than changing the upstream kernel.
The adapter requires unbatched, equal-charge electrons on CPU under
`torch.no_grad()` and rejects particle losses. It does not validate
multidirectional reference-history physics.

The [experiment report](runs/timing_benchmark/pydfcsr_clean/report.json)
contains per-exit residuals and signal residuals, moments, timing samples and
source hashes; [particle snapshots](runs/timing_benchmark/pydfcsr_clean/particles.npz)
preserve order, charges and reference energies. Eight phase-space plots compare
Bmad with experimental Cheetah, including
[END](runs/timing_benchmark/pydfcsr_clean/phase_space_END.png) and
[TD11](runs/timing_benchmark/pydfcsr_clean/phase_space_TD11.png).
The [conversion](runs/timing_benchmark/pydfcsr_model_lf/conversion.json)
records the experimental source hashes; its model JSON is byte-identical to
the compiled native benchmark. An independent full run produced identical
particles at all aligned exits. Forty-one focused native and experimental CSR
tests passed, including direct upstream bend and drift wake comparisons.

For reproduction, use the experimental Cheetah branch, pyDFCSR commit
`b873772ff0419a203d90efd752593bef27dd4bf1` and Bmad-X commit
`563c8254300fc19758e2bec9460a2bb65f25da95`. pyDFCSR's imports also require
`mpi4py` and a compatible MPI library. With the environment below configured,
point these variables at the respective checkouts and dependencies, then run:

```bash
export PYTHONPATH="/path/to/experiment-pydfcsr-1d:/path/to/pyDFCSR:/path/to/Bmad-X:/path/to/mpi4py-dependencies:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark_pydfcsr.py --lcls-root "$LCLS_LATTICE" \
  --candidate runs/timing_benchmark/pydfcsr_model_lf \
  --validation runs/final_validation \
  --output runs/timing_benchmark/pydfcsr-new --warmups 1 --repeats 3
```

The imports must resolve to the recorded sources and their compatible native
libraries. Regenerate the candidate with the converter if source hashes differ;
always use a fresh output directory.

## Result files

The retained deliverables include the original launch coordinates and charges
inside the particle snapshots:

- [Final model](runs/final_model/): lattice JSON and conversion metadata.
- [Final END benchmark](runs/final_validation/): report, particle
  snapshots, Bmad-format launch, all 32 checkpoint plots, and the restart-control
  report.
- [Final strict-precision report](runs/final_transport_precision.json).

Saved reports preserve their original provenance. Embedded paths can predate
directory renames; use the current links above to locate the files.

## Scripts

The top level contains the core workflow, experimental benchmark and imported helpers:

- [convert_lcls.py](convert_lcls.py): convert CATHODE to TD11 or END.
- [validate_lcls.py](validate_lcls.py): run the full four-case comparison.
- [check_transport_precision.py](check_transport_precision.py): apply the
  separate strict transport criterion.
- [benchmark_pydfcsr.py](benchmark_pydfcsr.py): time and compare the opt-in
  experimental pyDFCSR 1D model.
- [validate_injector.py](validate_injector.py),
  [validate_l0a.py](validate_l0a.py), and
  [validate_taylor.py](validate_taylor.py): shared beam I/O, provenance,
  plotting, wake-table, and Taylor-map helpers used by the core scripts.
  Their original focused validation CLIs remain available.

Optional wake/CSR/restart diagnostics and the Fortran trace hook are in
[archive/](archive/). Run archived scripts as modules
**from the project root**, with the environment below, for example:

```bash
python -m archive.validate_bc2_csr_refinement --help
python -m archive.bmad_issue_diagnostics --help
```

These utilities are not required for conversion or the full-line benchmark.
Their diagnostic input data must be regenerated before use. Tests remain in
[tests/](tests/) and still cover the archived calculation helpers.

## Environment and reproduction

Use Python with PyTorch, NumPy, SciPy, Matplotlib, h5py, and PyTao, plus the
[LCLS benchmark Cheetah branch](https://github.com/roussel-ryan/cheetah/tree/lcls_benchmark)
at commit [1936011edc9afc9e850583f8a9dc0f132e07f433](https://github.com/roussel-ryan/cheetah/commit/1936011edc9afc9e850583f8a9dc0f132e07f433).
This commit includes the cavity wakes, thin wall wakes, and CSR
roll support used here. Its Python source content matches the benchmark
checkout after normalizing CRLF/LF line endings. Reports retain the original
byte-level source hashes: a checkout with different line endings can fail the
saved model's provenance checks. In that case, regenerate the candidate with
the converter rather than editing saved hashes.
The Bmad reference is conda-forge `20261128.0`, build `nompi_h9a6d46a_100`,
installed at `/home/rroussel/miniforge3/envs/lcls-bmad-20261128`.
This project does not vendor either checkout.

The recorded Python was `/home/rroussel/miniforge3/envs/lume/bin/python`.
The separate Bmad prefix contains native dependencies, not the Python
benchmark packages. This Linux build uses HDF5 1.14, compatible with the
existing scientific environment. The existing PyTao emits a version-banner
parsing warning; the converter and runner independently verify the conda
library hashes and the actual mapped Tao library.

Preserve the lattice sources and Tao init/startup files as well as the fork:
provenance inventories cover `.bmad`/Python sources but not every helper
or initialization file.

Each output directory below must be new. Full-line and strict-precision
commands are expected to return nonzero while the retained budgets fail.

```bash
# Install only if this separate prefix does not already exist.
conda create --prefix "$HOME/miniforge3/envs/lcls-bmad-20261128" \
  --override-channels --channel conda-forge \
  "bmad=20261128.0=nompi_h9a6d46a_100"

export LCLS_LATTICE=/absolute/path/to/lcls-lattice
export BMAD_PREFIX="$HOME/miniforge3/envs/lcls-bmad-20261128"
export PYTHONPATH=/absolute/path/to/cheetah-fork
export LD_LIBRARY_PATH="$BMAD_PREFIX/lib"
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg

# Recover the original launch in the runner's input/charge format.
python - <<'PY'
import numpy as np

with np.load("runs/final_validation/particles.npz", allow_pickle=False) as saved:
    with open("runs/launch-new.npz", "xb") as output:
        np.savez(output, input=saved["input"], charge=saved["charges"])
PY

# Regenerate the current physical-wake candidate.
python convert_lcls.py --lcls-root "$LCLS_LATTICE" --bmad-prefix "$BMAD_PREFIX" \
  --end END --wake-convention bmad \
  --wake-bins 131072 --wall-wake-bins 1048576 --output runs/model-new

# Full END ladder: off, wakes only, CSR only, then both.
python validate_lcls.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" --candidate runs/model-new \
  --input runs/launch-new.npz --csr-bins 32 --csr-steps 1 \
  --output runs/validation-new
python check_transport_precision.py runs/validation-new \
  --output runs/transport_precision-new.json
```

To rerun only the final comparison without reconverting, use
`--candidate runs/final_model` with a fresh output directory.
The full-line runner checks model/source/library provenance, loads float64,
and reads the endpoint and CSR split points from conversion metadata.
It currently supports one CSR interval per source piece; more detailed scans
use `python -m archive.validate_bc2_csr_refinement`. To regenerate the original synthetic
launch, use `validate_injector.py`.

