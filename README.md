# LCLS Cheetah-Bmad comparison

## Final deliverables

The final Cheetah lattice tracks CATHODE through END from
`lcls-lattice/bmad/models/cu_hxr/tao.init`. The benchmark results below quantify
agreement with Bmad; strict accuracy and convergence criteria are not satisfied.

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
   Bmad 20260508 installation. Set `LCLS_LATTICE`, `BMAD_PREFIX`, and
   `PYTHONPATH` as documented below. The converter reads
   `bmad/models/cu_hxr/tao.init` within the LCLS lattice checkout.
2. **Recover the benchmark launch.** Extract the original `input` coordinates
   and `charges` from [the saved snapshots](runs/final_validation/particles.npz)
   into a new NPZ with keys `input` and `charge`, using the extraction command
   below. This preserves the exact 128 particles and weights; do not generate
   a new bunch when comparing against the retained result.
3. **Convert the lattice.** Run [convert_lcls.py](convert_lcls.py) with
   `--end END --wake-convention bmad_20260508_source --wake-bins 131072
   --wall-wake-bins 1048576`. Its output directory contains
   `cathode_end_candidate.json` and `conversion.json`: the model, source-derived
   wake references, aligned exits, CSR split points, and provenance.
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

### Source-derived wake references

The opt-in `bmad_20260508_source` convention reproduces Bmad 20260508's
reference bookkeeping without changing source strengths or fitting wake amplitudes:

1. **Owner versus local momentum.** Bmad divides the mode potential by the
   physical wake owner's exit `p0c`, while particle coordinates use the local
   wake-point `p0c`. The physical kick therefore contains the ratio
   `p0c_local / p0c_owner`.
2. **RF boundary selection.** Bmad's position-derived `int(r_rel) + 1` can
   select opposite sides of a nominal midpoint RF boundary because of
   absolute-position roundoff.
   Tao's formatted `ele_head` positions lose the decisive low bits: the
   converter must use binary `tao.evaluate("ele::NAME[s]")` coordinates.
3. **Last-super-slave exception.** Bmad's RF setup assigns the full owner's
   exit reference to a slice of its last super-slave, even when its physical
   wake is near the midpoint. The converter derives this rule from source topology.

The final lattice stores `wake_reference_position`: 229 cavities use a position-derived
RF reference, and 68 use the last-super-slave exit reference. The actual slice
position and selection rule remain in conversion provenance. There are **no
cavity-name overrides**.

The physical `bmad` wake convention remains available. This is version-specific
compatibility, not a silent change to the physical default.
Float64 geometry is required. Regenerate metadata
after source geometry or placement changes; changing `num_steps` recomputes
the RF index. Geometry derivatives across this discrete branch are not a
smooth physical model.

## Final END results

The [final comparison](runs/final_validation/report.json) completed
all four cases. Residuals are Cheetah minus Bmad, using identical particles:

| Physics | END RMS energy | END maximum energy | END RMS tau |
|---|---:|---:|---:|
| Collectives off | 0.00397 eV | 0.0123 eV | 0.00326 nm |
| Wakes only | 2.077 keV | 3.814 keV | 1.094 nm |
| CSR only | 165.630 keV | 454.619 keV | 60.677 nm |
| Wakes and CSR | 26.066 keV | 57.921 keV | 22.712 nm |

At BEGUNDH, the combined residual is 21.378 keV RMS energy and 12.229 nm RMS tau.

**Accuracy limits:** all three collective comparisons and induced-signal
checks fail their configured budgets. First budget crossings are
BXH1#2 for wakes/combined and BX01#2 for CSR-only. The runner's loose
transport check passes; the [strict transport check](runs/final_transport_precision.json)
fails first at K21_1B#2.

Full-line RF, wake-grid, CSR-step, and particle-count convergence are not
established. Cheetah uses a horizontal projected-path CSR
approximation, and Taylor maps receive no internal CSR kicks. Combined wake/CSR
responses are coupled, not additive; the smaller combined error does not rule
out cancellation or certify CSR accuracy. No tolerances were relaxed and failed
predicates/nonzero validation exits remain in the saved evidence.

## Result files

Only the final deliverables remain, including the original launch coordinates
and charges inside the particle snapshots:

- [Final model](runs/final_model/): lattice JSON and conversion metadata.
- [Final END benchmark](runs/final_validation/): report, particle
  snapshots, Bmad-format launch, and all 32 checkpoint plots.
- [Final strict-precision report](runs/final_transport_precision.json).

Saved reports preserve their original provenance. Embedded paths can predate
directory renames; use the current links above to locate the files.

## Scripts

The top level contains only the core workflow and its imported helpers:

- [convert_lcls.py](convert_lcls.py): convert CATHODE to TD11 or END.
- [validate_lcls.py](validate_lcls.py): run the full four-case comparison.
- [check_transport_precision.py](check_transport_precision.py): apply the
  separate strict transport criterion.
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
This commit includes the source-aware cavity wakes, thin wall wakes, and CSR
roll support used here. Its Python source content matches the benchmark
checkout after normalizing CRLF/LF line endings. Reports retain the original
byte-level source hashes: a checkout with different line endings can fail the
saved model's provenance checks. In that case, regenerate the candidate with
the converter rather than editing saved hashes.
The Bmad reference is conda-forge `20260508.0`
`nompi_h435f159_100`; the source-aware converter rejects other versions.
This project does not vendor either checkout.

The recorded Python was `/home/rroussel/miniforge3/envs/lume/bin/python`.
Preserve the lattice sources and Tao init/startup files as well as the fork:
provenance inventories cover `.bmad`/Python sources but not every helper
or initialization file.

Each output directory below must be new. Full-line and strict-precision
commands are expected to return nonzero while the retained budgets fail.

```bash
export LCLS_LATTICE=/absolute/path/to/lcls-lattice
export BMAD_PREFIX=/absolute/path/to/bmad-conda-environment
export PYTHONPATH=/absolute/path/to/cheetah-fork
export LD_LIBRARY_PATH="$BMAD_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg

# Recover the original launch in the runner's input/charge format.
python - <<'PY'
import numpy as np

with np.load("runs/final_validation/particles.npz", allow_pickle=False) as saved:
    with open("runs/launch-new.npz", "xb") as output:
        np.savez(output, input=saved["input"], charge=saved["charges"])
PY

# Regenerate the current source-aware candidate.
python convert_lcls.py --lcls-root "$LCLS_LATTICE" --bmad-prefix "$BMAD_PREFIX" \
  --end END --wake-convention bmad_20260508_source \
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

