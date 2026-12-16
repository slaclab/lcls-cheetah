# LCLS Cheetah–Bmad comparison

The [CATHODE-to-TD11 candidate](runs/td11-source-rf-model/cathode_td11_candidate.json)
contains source-resolved nonlinear transport, the two LH_UND Taylor maps, and
six longitudinal cavity wakes. Its conversion report includes Bmad boundary
alignment and CSR split points. The candidate retains the source RF step counts,
but **has not been validated at those counts**. It is not an END model.

The comparison uses a synthetic 128-particle, 250 pC bunch with 6 MeV
reference energy. The supplied Tao configuration instead starts a measured
distribution at OTR2. The Bmad model uses a 6 MeV cathode reference: this
comparison does not simulate emission or gun acceleration.

## Current TD11 results

The [four-case report](runs/td11-rf25/report.json) uses RF step counts reduced
by a factor of 25, 32 CSR bins, one requested CSR interval per source piece,
and 131072 Cheetah wake bins. At TD11, Cheetah minus Bmad RMS differences are:

| Physics | x | tau | energy |
|---|---:|---:|---:|
| Collectives off | 4.20e-15 m | 1.49e-15 m | 1.60e-5 eV |
| Wakes only | 1.21 µm | 11.23 µm | 49.08 keV |
| CSR only | 0.302 µm | 0.0865 µm | 1.51 keV |
| Wakes and CSR | 6.59 µm | 11.24 µm | 38.37 keV |

The [transport precision check](runs/td11-transport-precision.json) passes at
every aligned exit for that reduced grid. Its explicit RMS budgets are
1e-12 m in x/y/tau, 1e-13 in normalized transverse momenta, and 5e-13 of the
local reference energy plus 1e-8 eV; maximum limits are five times those
values. This is an operational floating-point budget, not proof of convergence.

Collective differences are reported rather than assigned a new acceptance
threshold. The original, tighter cross-code predicates remain in the report
and fail; consequently the comparison command exits nonzero. The first
wake-related failure is at L0A exit; the first CSR-only failure is at BX01.
The [combined phase spaces at TD11](runs/td11-rf25/phase_space_both_TD11.png)
and all checkpoint particle arrays are saved alongside the report.

## Numerical and conversion checks

- The [RF refinement report](runs/td11-rf-refinement-exact-mass.json) compares
  divisor 100, 50, and 25 runs within each code and **fails** its independent
  budgets. For divisor 50 to 25, the combined-case TD11 RMS energy changes
  are 30.3 eV in Bmad and 7.44 eV in Cheetah. Passing transport agreement is
  therefore not RF convergence.
- The [L0A wake-grid check](runs/l0a-wake-refinement.json) compares 32768,
  65536, and 131072 bins against an independent direct pair sum. Its finest
  pair passes, but the complete three-grid check fails because the coarsest
  grid exceeds its 1 eV RMS budget. This is local to L0A, not the full line.
- At 256 RF steps, the [L0A comparison](runs/l0a-wakebins-131072/report.json)
  has 33.37 keV RMS wake-on energy disagreement. A
  [Bmad midpoint diagnostic](runs/wake-diag-256/report.json) finds its wake
  differs from the direct pair sum by a nearly constant factor close to an RF
  reference-momentum ratio. This is a diagnostic observation, not a proven
  cause or a correction; no suspected Bmad behavior is emulated.
- The [isolated LH_UND test](runs/taylor-002/report.json) passes at both map
  exits and demonstrates a nonzero response relative to a drift.
- The [earlier default-import audit](runs/td11-audit-002/audit.json) failed:
  the importer omitted source Taylor behavior and BC1 overlay corrections.
  The candidate resolves these from Tao, restores the maps, and aligns its
  TD11 exit to within 1.5e-14 m. This alignment is not itself a tracking test.

CSR-step, full-line wake-grid, particle-count, and source-RF-grid convergence
remain untested. Do not treat the collective results as verified or extend the
claim to END.

## Physics and outputs

The six populated wakes are L0A, L0B, K21_1B, K21_1C, K21_1D, and L1X.
The source mode tables are read from the lattice and checked against Tao.
Cheetah applies a length-scaled longitudinal wake at each cavity midpoint.
CSR uses the fork's history-dependent 1D implementation, preserving finite
source-piece boundaries; Bmad is configured with 1D CSR and no shielding.
The comparison explicitly disables space charge, transverse/long-range
wakes, radiation, and apertures. This is a controlled comparison, not the
unchanged Tao configuration, where CSR is initially off.

Reports include per-exit RMS/maximum residuals, induced-signal residuals,
effective Bmad settings, source hashes, beam snapshots, and weighted projected
Twiss. Twiss uses charge-magnitude weighted population covariance in
`(x, px/p0)` and `(y, py/p0)` and includes dispersion. Particle arrays retain
their input order; the Tao `bunch1` interface used here does not expose
particle IDs. Losses and changed weights are rejected.

## Reproduce

Use Python with PyTorch, NumPy, SciPy, Matplotlib, and PyTao, plus the
[FACET-II Cheetah fork](https://github.com/roussel-ryan/cheetah/tree/facet2_benchmark)
at commit `7d42d5b5ab79babe887adcb428b4bdbaa79d2db9`. The scripts verify
Bmad conda package libraries; the recorded runs used Bmad 20260508.0
`nompi_h435f159_100`. They do not install or vendor either project.
The recorded Cheetah and LCLS checkouts were dirty; the commit alone does not
identify their contents. Reports record Python and `.bmad` source hashes, but
do not include all helper scripts or the Tao init/startup files. Exact
reproducibility requires preserving those files as well.

```bash
export LCLS_LATTICE=/absolute/path/to/lcls-lattice
export BMAD_PREFIX=/absolute/path/to/bmad-conda-environment
export PYTHONPATH=/absolute/path/to/cheetah-fork
export LD_LIBRARY_PATH="$BMAD_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg

# Each output path must be new.
python validate_injector.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" --output runs/pre-rf-new

python convert_td11.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" --rf-divisor 25 --output runs/model-new

# Runs off, wake, CSR, and combined cases. Nonzero exit retains failed checks.
python validate_td11.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" --candidate runs/model-new \
  --input runs/pre-rf-new/particles.npz --csr-bins 32 --output runs/td11-new

python check_transport_precision.py runs/td11-new \
  --output runs/transport-precision-new.json
```

`convert_td11.py` defaults to the original RF counts; `--rf-divisor` is an
explicit diagnostic resolution reduction. `validate_td11.py` currently
supports one CSR interval per source piece only. The saved refinement and
diagnostic reports are retained as evidence; their analysis scripts have been
removed. `validate_taylor.py` remains available for the isolated Taylor check.
