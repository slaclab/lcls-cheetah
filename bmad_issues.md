# Potential Bmad longitudinal tracking issues

These are observations, not confirmed defects or a complete root-cause analysis.
Tests used the conda-forge Bmad `20260508.0` `nompi_h435f159_100` libraries,
verified against the package record, with 128 identical synthetic particles.
The diagnostic results and raw snapshots are not retained; use the commands
below to regenerate them.

## Accelerating cavity wake normalization

For an isolated traveling-wave cavity with the LCLS S-band wake, we compared
Bmad's wake-on minus wake-off momentum kick at a midpoint marker with an
independent causal particle-pair sum, including the half self-wake. The cavity
has 256 RF steps and the same input in each case.

| Voltage | Direct RMS kick | Bmad RMS kick | Bmad/direct fit |
|---|---:|---:|---:|
| 0 MV | 73.40 keV | 73.40 keV | 1.000000 |
| 20 MV | 73.37 keV | 45.03 keV | 0.613700 |
| 58.01 MV | 73.35 keV | 39.98 keV | 0.545063 |

For the L0A case, the fitted ratio closely tracks the reference momentum just
before the midpoint RF step divided by the cavity exit reference momentum. This suggests a
reference-normalization issue, but the code path and its intended semantics
have not been conclusively established. The diagnostic measures momentum
kicks using the saved midpoint reference; it does not establish a general
physical error for other cavities, versions, or tracking modes.

The opt-in Cheetah `bmad_20260508` wake convention reproduces this observed
normalization; it is **not** the direct physical wake calculation.

### Downstream cavities are not equivalent

Fresh-process restarts at each K21 cavity entrance use the same particles for
wake-on and wake-off tracking, with CSR and other excluded effects off. The
table compares the wake-induced exit energy changes in Bmad and Cheetah:

| Cavity | Bmad signal RMS | `bmad` signal residual RMS | `bmad_20260508` residual RMS |
|---|---:|---:|---:|
| K21_1B | 67.99 keV | 1.41 eV | 8.22 keV |
| K21_1C | 67.99 keV | 0.615 eV | 4.97 keV |
| K21_1D | 67.54 keV | 4.60 keV | 0.0478 eV |

These are local restart tests, not proof of convergence or equivalence for
other lattices. They demonstrate that applying one normalization to every
cavity is wrong for this comparison; the mechanism for the difference between
the K21 cavities is not yet established. The mixed-wake candidate explicitly
uses the conventions in the table rather than silently inferring a general rule.

## Bend timing after restart

We tracked the LCLS line through the first dogleg bend in Bmad, then restarted
in a fresh Bmad process at `LHBEG` with the same six coordinates, reference
momentum and charge. CSR, space charge, radiation, and apertures were off.
There is no collective history inside the tested bend. Coordinates at restart
agreed exactly at the reported precision.

| Upstream wakes | RMS z difference at BXH1#2 | Maximum |
|---|---:|---:|
| Off | 2.48e-14 m | 8.07e-14 m |
| On | 9.23e-9 m | 1.37e-8 m |

The other five coordinates and reference momentum agreed exactly in this
comparison. Momentum-derived Cheetah tau at the bend exit differs from the
uninterrupted Bmad trajectory by 9.27e-9 m RMS with wakes on, but from the
restarted Bmad trajectory by 5.63e-11 m RMS. The restart recreates internal
particle metadata; it does not preserve every hidden state variable or the
original absolute time. At the wake-on restart the reported absolute time
differs by 2.26e-15 s RMS.

Bmad's HDF5 beam export records `time = -z / (cached_beta * c)`. At LHBEG,
the beta derived from this time differs from the beta derived from momentum by
7.40e-8 RMS with wakes on. The bend expression
`length * (beta_full - beta_restart) / beta_reference` predicts the observed
z difference with 2.09e-17 m RMS residual. With wakes off, the corresponding
beta difference is 1.99e-13 RMS and prediction residual is 1.71e-17 m. This
strongly supports a cached-beta explanation for the tested bend restart,
including its small wake-off difference; it does not establish the entire TD11
error or a general physical defect.

A temporary, model-specific cached-beta experiment also reduced the dogleg
timing error, but its assumptions about RF, deflector and collective-state
updates have not been validated generally. It is not part of the production
Cheetah tracking path. In particular, the source-resolution strict nonlinear
precision check still fails and this evidence does not justify proceeding to END.

## Reproduce

With the environment described in the [README](README.md), run:

```bash
python bmad_issue_diagnostics.py --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" \
  --input runs/td11-mixed-wake-validation/input.bmad \
  --candidate runs/td11-mixed-wake-model/cathode_td11_candidate.json \
  --output runs/bmad-issues-new
```

The script launches fresh Tao processes for each case and saves both raw
particle arrays, HDF5 timing exports, and its report. It requires h5py, the
retained input file or an equivalent 128-particle Bmad-format cathode beam.
The lattice source and configured Cheetah fork must also be preserved for exact
reproducibility.
