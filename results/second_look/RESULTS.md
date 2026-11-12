# Second look: the frozen real pipelines on SIR2, Real20 and Nature (494 pairs)

**This is not confirmatory.** Every method has been evaluated on these pairs before, and the deep networks were
trained on related data. The pipelines, gates and fusion fits are the frozen ones of `docs/PROTOCOL_V2.md`, with
τ from `openrr_gatecal` and the fusion fitted on `openrr_dev`. They were run by `scripts/run_second_look.sh`
on 2026-11-13, with the freeze intact.

The tests are those of family R in `scripts/analyse_replication.py`, evaluated here without the fixed sequence. The
hypothesis texts in `analysis/*/analysis.md` still say "openrr_test" because the texts are frozen. The unit is the
scene: 135 scenes in the pooled set, the photograph in Real20 and Nature. Per-subset numbers are in
`second_look_R.json` and `analysis/<subset>/`.

The pooled files use subset-prefixed image ids. The first pooled run of the script keyed the rows by image name
alone, which merged 10 names shared between subsets; it was redone, and the per-subset analyses were unaffected.

## Pooled, 494 pairs

| | Result |
|---|---|
| R1 RSGAR − S≡0.5, full-image PSNR | +0.49 dB [0.16, 0.82], p = 0.002 |
| RSGAR − input (ungated) | −0.32 dB; 13 % of pairs harmed |
| R2 gated RSGAR, restored and harmful | 26/494 = 3.3 %, 99 % bound 0.065 (coverage 71 %) |
| Raw network (Zhu) − input | +2.91 dB; 7.3 % harmed |
| Guided fusion (`iso2d`) − input | +1.56 dB; 1.4 % harmed (R4: 5.9 points less harm) |
| R3 gated deep pipeline, restored and harmful | 7/494 = 1.4 %, 99 % bound 0.056 (coverage 84 %) |
| R5 gated deep pipeline − input | +0.69 dB [0.39, 1.00], p = 9e-6 |

## Per subset

| Subset | n | RSGAR − S≡0.5 | RSGAR − input | Raw Zhu − input | Fusion − input | Gated deep − input | Gated deep harm |
|---|---:|---:|---:|---:|---:|---:|---:|
| SIR2 objects | 200 | +0.38 | −0.19 | +3.13 | +0.46 | +0.46 | 0 % |
| SIR2 postcard | 199 | −0.90 | −0.63 | +3.00 | +2.76 | +1.52 | 2 % |
| SIR2 wild | 55 | +1.36 | −0.06 | +0.44 | −0.03 | −0.06 | 5 % |
| Real20 | 20 | +0.08 | +0.30 | +3.99 | +3.27 | +1.55 | 0 % |
| Nature | 20 | +0.02 | +0.01 | +5.58 | +3.18 | +1.32 | 0 % |

## Reading

- **The gates hold here.** On these sets the real gates' harm rates are low: 3.3 % and 1.4 %, bounds 0.065 and
  0.056. Together with the failure on `openrr_test`, this shows that whether a real certificate holds depends on
  how close the test photographs are to the calibration photographs. A guarantee calibrated on one dataset is not
  a property of the method.
- **Safety costs most of the networks' gain on sets they know.** The raw network gains +2.9 dB on average and
  harms only 7 % of pairs. The OpenRR-fitted fusion keeps +1.6 dB of that, and the gated pipeline +0.7 dB. On SIR2
  objects the fusion keeps only +0.46 of +3.13 dB. The blend curve fitted on OpenRR, where the raw network harmed
  15–48 % of photographs, is too conservative for these sets.
- **RSGAR against constant strength:**
  - it beats S≡0.5 on the pooled set and on SIR2 wild;
  - it ties on Real20 and Nature;
  - it loses on SIR2 postcard (−0.90 dB).

  On real photographs, the advantage over constant strength is therefore real but uneven across sets.
