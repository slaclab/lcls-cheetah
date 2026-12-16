# LCLS Cheetah–Bmad comparison

The latest [mixed-wake TD11 candidate](runs/td11-mixed-wake-model/cathode_td11_candidate.json)
uses the Bmad 20260508 compatibility convention for L0A, L0B, K21_1D and
L1X, and the physical `bmad` convention for K21_1B and K21_1C. This is an
explicit, empirically selected comparison model, not a general rule for Bmad
cavities. Its [four-case validation](runs/td11-mixed-wake-validation/report.json)
gives the following TD11 RMS Cheetah-minus-Bmad residuals:

| Physics | x | tau | energy |
|---|---:|---:|---:|
| Collectives off | 4.24e-15 m | 1.43e-14 m | 0.000426 eV |
| Wakes only | 0.112 nm | 8.43 nm | 179 eV |
| CSR only | 0.304 µm | 87.1 nm | 1.52 keV |
| Wakes and CSR | 0.134 µm | 92.4 nm | 580 eV |

These are not acceptance claims: the existing collective checks and the
[strict source-resolution transport check](runs/td11-mixed-wake-transport-precision.json)
still fail. RF, full-line wake-grid and CSR convergence remain unestablished.
The [issue notes](bmad_issues.md) describe cached-beta evidence and the
isolated downstream cavity controls. This remains a TD11 model, not END.

The candidate contains source-resolved nonlinear transport, the two LH_UND
Taylor maps, and six longitudinal cavity wakes. Its conversion report includes
Bmad boundary alignment and CSR split points.

The comparison uses a synthetic 128-particle, 250 pC bunch with 6 MeV
reference energy. The supplied Tao configuration instead starts a measured
distribution at OTR2. The Bmad model uses a 6 MeV cathode reference: this
comparison does not simulate emission or gun acceleration.

## Opt-in Bmad wake compatibility

The `bmad_20260508` convention emulates an observed Bmad normalization and is
not the direct physical wake calculation; the default `bmad` convention is
unchanged. The mixed-wake model uses explicit per-cavity overrides.
The [Bmad issue notes](bmad_issues.md) document the supporting controls.

The strict transport check first fails at K21_1B#2, with 0.000131 eV RMS
against a 0.0000890 eV limit; at TD11 the limit is 0.000110 eV. The runner's
older, looser transport predicate passes. Phase-space plots in the validation
directory overlay Bmad and Cheetah on the same axes.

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
- The [isolated LH_UND test](runs/taylor-002/report.json) passes at both map
  exits and demonstrates a nonzero response relative to a drift.
- An earlier reduced-grid [transport precision check](runs/td11-transport-precision.json)
  passes at every aligned exit, but does not establish convergence.

The refinement and reduced-grid reports are retained as summaries; their
intermediate runs and particle arrays were removed during cleanup. They cannot
be independently rechecked from those reports alone.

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

Use Python with PyTorch, NumPy, SciPy, Matplotlib, h5py (for issue diagnostics),
and PyTao, plus the
[FACET-II Cheetah fork](https://github.com/roussel-ryan/cheetah/tree/facet2_benchmark)
at commit `7d42d5b5ab79babe887adcb428b4bdbaa79d2db9`. The scripts verify
Bmad conda package libraries; the recorded runs used Bmad 20260508.0
`nompi_h435f159_100`. They do not install or vendor either project.
The recorded Cheetah and LCLS checkouts were dirty; the commit alone does not
identify their contents. Reports record Python and `.bmad` source hashes, but
do not include all helper scripts or the Tao init/startup files. Exact
reproducibility requires preserving those files as well.
The compatibility convention additionally requires the local fork changes to
`cheetah/accelerator/cavity.py`. Model reports verify the fork's Python source
hashes; regenerate an older model after changing the fork.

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
  --bmad-prefix "$BMAD_PREFIX" --wake-convention bmad_20260508 \
  --wake-convention-override K21_1B=bmad \
  --wake-convention-override K21_1C=bmad --output runs/model-new

# Runs off, wake, CSR, and combined cases. Nonzero exit retains failed checks.
python validate_td11.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" --candidate runs/model-new \
  --input runs/pre-rf-new/particles.npz --csr-bins 32 --output runs/td11-new

python check_transport_precision.py runs/td11-new \
  --output runs/transport-precision-new.json
```

`convert_td11.py` defaults to the original RF counts; `--rf-divisor` is an
explicit diagnostic resolution reduction. `validate_td11.py` currently
supports one CSR interval per source piece only. The saved RF and wake
refinement reports are retained as evidence, though their analysis scripts
have been removed. `validate_taylor.py` remains available for the isolated
Taylor check.
Overrides are explicit and unknown or duplicate cavity names are rejected.
