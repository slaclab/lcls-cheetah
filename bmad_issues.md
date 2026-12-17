# Suggested Bmad follow-up: longitudinal restart state after wakes

## Status and scope

This is a request to clarify restart-state semantics and, if necessary, add a
tracking correction and regression test. It is not a confirmed current Bmad bug.
The observation was reproduced using conda-forge Bmad `20261128.0`,
build `nompi_h9a6d46a_100`, the latest Linux conda release available on
2026-12-17, with libraries verified against the package record.
This tests the released binary, not the December upstream development head.

## Reproduced observation

Using 128 synthetic electrons in the LCLS `cu_hxr` lattice, we compared:

1. Uninterrupted tracking from `CATHODE` through the first dogleg bend, `BXH1#2`.
2. A fresh Tao process starting at `LHBEG`, using the uninterrupted run's six
   coordinates, reference momentum and charge, and tracking to the same exit.

CSR, space charge, radiation and apertures were disabled. Upstream short-range
wakes were independently enabled or disabled; the tested bend has no wake or
CSR history to reconstruct.

The six coordinates and reference momentum at `LHBEG` match exactly.

| Upstream wakes | RMS exit z difference | Maximum exit z difference |
|---|---:|---:|
| Off | 2.48e-14 m | 8.07e-14 m |
| On | 1.63e-8 m | 2.41e-8 m |

The other five exit coordinates and reference momentum match exactly.
However, the restart does **not** preserve the complete particle state:
the wake-on absolute time at `LHBEG` differs by 4.10e-15 s RMS.
This is therefore not a demonstration that identical complete Bmad states
track differently.

## Evidence pointing to cached beta

The HDF5 beam export records relative time as
`time = -z / (cached_beta * c)`. Inferring beta from this export at `LHBEG`
gives a 1.30e-7 RMS difference from momentum-derived beta with upstream wakes on.

For bend length 0.1247603979295033 m, the expression

```text
length * (beta_uninterrupted - beta_restart) / beta_reference
```

predicts the observed exit z difference with a 2.05e-17 m RMS residual.
This strongly supports a cached-beta explanation for this restart comparison,
but does not establish whether the difference is a tracking defect or an
incomplete restart representation.

## Suggested changes for maintainers to consider

1. **Clarify the state contract after a longitudinal wake kick.** Document
   whether `coord%beta` should agree with the updated momentum immediately,
   how `z` and absolute time remain consistent, and which state fields a
   restart must preserve. If the cached beta is intentionally different,
   document that convention and the supported lossless restart procedure.
2. **Check the wake-to-bend transition.** If the documented
   contract requires momentum-consistent beta, check whether longitudinal wake
   kicks leave it stale. Any correction should keep beta, z and time consistent
   with the intended coordinate convention, rather than resetting beta alone.
3. **Add a Bmad-only regression for the supported restart procedure.** Compare
   uninterrupted tracking against a full-state save/reload before a bend,
   with upstream wakes both off and on. Verify equivalent restart state first,
   then compare longitudinal coordinates and time after the bend.

The latest conda release reproduces this six-coordinate restart observation.
Before classifying it as a tracking defect, establish whether a supported
full-state restart removes the difference. This observation does not attribute
the full-line Cheetah/Bmad energy or CSR residuals to Bmad.

## Reproducing the tested release

The [saved restart-control report](runs/final_validation/restart_control.json)
records the measurements, library hashes and raw snapshot hashes.
Use the Bmad 20261128 environment and retained inputs described in the
[README](README.md#environment-and-reproduction).
From the project root, choose a new output directory and run:

```bash
python -m archive.bmad_issue_diagnostics --lcls-root "$LCLS_LATTICE" \
  --bmad-prefix "$BMAD_PREFIX" \
  --input runs/final_validation/input.bmad \
  --candidate runs/final_model/cathode_end_candidate.json \
  --output runs/bmad-issues-new
```

Inspect `results.bend_wake_off` and `results.bend_wake_on` in the generated
`report.json`, alongside the raw snapshots and HDF5 timing exports.
The archived harness also runs other historical diagnostics; only its bend
restart controls support this note. Those controls compare Bmad with Bmad,
not Bmad with the Cheetah candidate.
