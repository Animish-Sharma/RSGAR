# Outcome record of `docs/PROTOCOL_V2.md`

The protocol file itself is frozen and is not edited after the freeze: its SHA-256 is in
`docs/PROTOCOL_V2_FREEZE.json`. This file records what happened.

- **Frozen:** 2026-11-13 00:53 +05:30, freeze SHA-256 `78768907d3f4a949c885882077558fc51e41f5d3e2129e790c92761563745e0c`.
- **Confirm split generated:** 2026-11-13 00:56. 750 images, 2 composites redrawn by the mask-share rule, 0
  unresolved, no reserve source used.
- **Confirmatory run:** `scripts/run_confirmatory.sh`, 00:55–02:14. Every step ran once, and the freeze check passed
  before each step (`results/confirmatory/logs/steps.log`).
- **Deviations:** none.
- **Decisions:** P1–P5, S1–S4, F1–F4, G1–G3 and R1 rejected their null hypotheses. R2 did not. R3–R5 were not tested.
  Details and interpretation are in `results/confirmatory/RESULTS.md`.
- **After the run (exploratory, labelled as such):**
  - `results/confirmatory/exploratory_after_R2.json`;
  - the second look on the 494 SIR2 / Real20 / Nature pairs, in `results/second_look/` (`scripts/run_second_look.sh`).
- **Second look** (03:15, freeze intact): `results/second_look/RESULTS.md`. The real gates held on the 494 seen
  pairs (bounds 0.065 and 0.056). The pooled files were rebuilt once with subset-prefixed image ids, because 10
  image names occur in two subsets; the script is fixed.
- **The confirm split and `openrr_test` are now spent.** Any further method change has to be evaluated on new data.
