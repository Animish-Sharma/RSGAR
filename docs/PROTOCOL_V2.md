# RSGAR confirmatory replication protocol (v2)

status: frozen

confirm_sources_sha256: 74ce8cdd747ff45c15b4289d29633508792b9b72194175868a930ae1768b403a

This protocol fixes, before any confirmatory number exists, what is tested, on which data, with which tests, at
which levels and margins, and in which order. It replaces the confirmatory part of `docs/EVALUATION_PLAN.md`,
whose tests were run once on the exploratory synthetic test split, and it is motivated by
`reports/RSGAR guidance proof and safe restoration.md`.

Everything chosen below was chosen on development data: `dev1`, `dev2`, the calibration split, and the real
non-test pairs `openrr_dev` and `openrr_gatecal`. The confirmatory data (`confirm`, `openrr_test`) does not exist
yet in the case of `confirm` (it is generated after the freeze from the source list hashed above) and has never
been read in the case of `openrr_test`.

## 1. Why a replication

The guidance claim (estimated severity beats constant strength) was tested once on the exploratory test split:
18 source photographs, a source-level Wilcoxon p = 0.031 (Holm 0.062), and power of about 33 % for a 0.5 dB
effect. The "no harm in clean regions" claim was tested by TOST, which also rejects a method for helping. No real
photograph had been part of a pre-registered test.

This protocol:
1. replicates the guidance claim on 150 new source photographs, giving 98 % power at 0.5 dB at the levels below;
2. replaces TOST with a certified harm rate of a frozen input-fallback gate (conformal risk control);
3. adds two claims about deep networks: severity-guided fusion, and a gated deep pipeline;
4. adds a pre-registered real-photograph test on 100 untouched pairs.

## 2. Claims

| Claim | Statement |
|---|---|
| C1 guidance | RSGAR restores better with its estimated severity map than its own operators at a fixed constant severity. On masked and full-image PSNR, it beats S≡0.5 (pre-registered in v1) and S≡0.25 (the constant the tuning rule selects). Against S≡0.75 it is a trade-off: more masked reflection removal for S≡0.75, better clean regions and full-image PSNR for RSGAR, and only the full-image side is tested. |
| C2 no harm | With the frozen gate (output = RSGAR when the harm score is below τ, else the unchanged input), the share of images that are restored and harmed is certified below a margin, and the gated output is still better than the input. |
| C3 deep fusion | Blending a deep network's output with the input through `w = g(S)`, where `S` is RSGAR's severity map and `g` is fitted in closed form, beats a constant blend and the raw network on a population that includes reflection-free photographs, and it harms fewer images. |
| C4 gated deep pipeline | The same gate construction, applied to the deep pipeline, certifies its harm rate and keeps a gain over the input and over gated RSGAR. |
| C5 real photographs | On 100 untouched real pairs (`openrr_test`), the guidance claim holds and the gated pipelines' harm rates are certified, after the gates' τ is recalibrated on real non-test pairs. |

## 3. Data

**Synthetic confirm split** (`data/synthetic/confirm`): 150 COCO val2017 source photographs, listed in group
`confirm` of `docs/replication_sources.csv` and hashed above. Each source gives 4 reflection composites and 1
reflection-free hard negative (the five negative kinds in equal shares), so 750 images at 256 × 256 px.
- Generator: `scripts/generate_replication_data.py --splits confirm --protocol docs/PROTOCOL_V2.md`, seed 73,
  with the distributions of `dev1` (seed 71) and `dev2` (seed 72).
- The sources were assigned by `sha256("rsgar-coco-v1:" + file name)` order with dHash de-duplication, before
  any result on them existed.
- 30 reserve sources (`confirm_reserve`) replace a source only if its generation fails. Any replacement is a
  deviation and is listed as one.

**Real confirm set** (`data/real_train/openrr_test`): OpenRR-5k validation pairs 201–300 (CC BY-NC-SA 4.0), at
most 512 px on the longer side.
- They are de-duplicated against every other set (`data/real_train/dedup_log.json`).
- No result of any method on these pairs has been computed. Only file hashes have been read.

**Second look, not confirmatory**: the 494 SIR2, Real20 and Nature test pairs. Every method has been evaluated on
them before, and the deep networks were trained on related data. Results on them are reported with the same
statistics but labelled "second look", and they decide nothing.

**Development data** (everything below was fitted or chosen here):

| Data | Used for |
|---|---|
| `calib` | severity model, RSGAR operating point, constant selected by the tuning rule (S≡0.25) |
| `dev1` | harm scorer of each gate; fusion curve `g`; choice of network and variant |
| `dev2` | τ of each synthetic gate |
| `openrr_dev` | fusion curve `g` on real photographs; choice of the real deep pipeline |
| `openrr_gatecal` | τ of the real gates (the frozen scorers are kept) |

## 4. Methods under test (frozen artefacts)

All files below are hashed in `docs/PROTOCOL_V2_FREEZE.json` (`scripts/freeze_protocol.py`). `--check` is run
before every confirmatory step, and a changed hash stops the run.

| Arm | Definition |
|---|---|
| Input | the mixture, unchanged |
| RSGAR | `results/tuned_config.yaml` with the packaged severity calibration (`src/rsgar/severity/default_calibration.json`) |
| Uniform S≡c | RSGAR's operators with the constant map `c` for c ∈ {0.25, 0.5, 0.75} (`scripts/run_replication.py`) |
| Gated RSGAR | `models/safety_gate_rsgar_v1.joblib` (logistic harm scorer fitted on dev1; τ by source-level CRC on dev2 at α = 0.05) |
| Deep network | Zhu et al. (CVPR 2024), released weights under `third_party/zhu2024/` (chosen on dev1, section 9) |
| Guided fusion | `results/deep_fusion/zhu2024__S-rsgar+dong2021_reflection__dev1/final_fit.json`, variant `colour_iso`, `S` = RSGAR's map of the confirm image |
| Constant fusion | the `const` variant of the same fit (one weight fitted on dev1) |
| Gated deep pipeline | Zhu's raw output gated by `models/safety_gate_zhu2024_raw_v1.joblib` (quantile harm scorer on dev1 from RSGAR's severity map, the change and DSRNet's output as a second opinion; τ by source-level CRC on dev2 at α = 0.05) |
| Real gates | `models/safety_gate_rsgar_real_v1.joblib` and `models/safety_gate_deep_real_v1.joblib`: the frozen synthetic scorers, τ recalibrated on `openrr_gatecal` (CRC with one photograph per unit, α = 0.05) |
| Real deep pipeline | Zhu, `results/deep_fusion/zhu2024__S-classical+dong2021_reflection__openrr_dev/final_fit.json`, variant `iso2d` (a 2-D curve `g(S_RSGAR, S_Dong)`, with Dong et al.'s reflection map as the second guide), fitted on `openrr_dev`; gated by the real deep gate |

## 5. Definitions

- **Positive image**: a synthetic composite (`negative = 0`). For the real set, every pair counts.
- **Masked PSNR**: PSNR inside the reflection mask `|I − T| > 5/255`, any channel
  (`rsgar.evaluation.metrics.masked_psnr`).
- **Full-image PSNR**: PSNR over all pixels. The input of an identity image (I = T) is capped at 100 dB. No
  hypothesis compares a capped value.
- **Harm**: `MSE(out, T) > 10^(δ/10) · MSE(I, T) + 10^(−ε/10)`, with δ = 1 dB and ε = 42 dB. The output is more
  than 1 dB worse than the input or, for an image that needs no change, it changed beyond 42 dB PSNR.
- **Gated output**: the arm's output where its harm score is below τ, else the input. "Restored and harmful" is
  the loss that conformal risk control bounds.
- **Unit of analysis**:
  - synthetic: the source photograph (K = 150, five images each, balanced);
  - real: the photograph (n = 100).

## 6. Hypotheses

The hypotheses, their order, populations, margins and levels are fixed in `scripts/analyse_replication.py`
(`HYPOTHESES`); its SHA-256 is part of the freeze. All alternatives are one-sided. They are listed here in
testing order.

| ID | Alternative | Data | Population |
|---|---|---|---|
| P1 | RSGAR > S≡0.5, masked PSNR (the comparator pre-registered in v1) | confirm | positives |
| P2 | RSGAR > S≡0.5, full-image PSNR | confirm | positives |
| P3 | RSGAR > input, masked PSNR | confirm | positives |
| P4 | RSGAR > S≡0.25 (the constant the tuning rule selects), masked PSNR | confirm | positives |
| P5 | RSGAR > S≡0.75, full-image PSNR | confirm | positives |
| S1 | restored-and-harmful rate of gated RSGAR < 0.075 | confirm | all 750 |
| S2 | gated RSGAR > input, full-image PSNR | confirm | positives |
| S3 | harm rate of gated RSGAR < ungated RSGAR | confirm | all 750 |
| S4 | harm rate of gated RSGAR < S≡0.5 | confirm | all 750 |
| F1 | guided fusion > constant fusion, full-image PSNR | confirm | all 750 |
| F2 | harm rate of guided fusion < raw network | confirm | all 750 |
| F3 | guided fusion > raw network, PSNR outside the mask | confirm | all 750 |
| F4 | guided fusion > raw network, full-image PSNR | confirm | all 750 |
| G1 | restored-and-harmful rate of the gated deep pipeline < 0.075 | confirm | all 750 |
| G2 | gated deep pipeline > input, full-image PSNR | confirm | positives |
| G3 | gated deep pipeline > gated RSGAR, full-image PSNR | confirm | positives |
| R1 | RSGAR > S≡0.5, full-image PSNR | openrr_test | all 100 |
| R2 | restored-and-harmful rate of gated RSGAR (real τ) < 0.15 | openrr_test | all 100 |
| R3 | restored-and-harmful rate of the gated deep pipeline (real τ) < 0.15 | openrr_test | all 100 |
| R4 | harm rate of the real guided fusion < raw network | openrr_test | all 100 |
| R5 | gated deep pipeline > input, full-image PSNR | openrr_test | all 100 |

**Not claimed:** RSGAR beats S≡0.75 on masked PSNR. On dev1 it loses 0.79 dB there, because S≡0.75 removes more
reflection but damages clean regions (low-severity PSNR 23.0 vs 31.6 dB). This trade-off is reported
descriptively, with 95 % CIs, and P5 tests its full-image side.

## 7. Statistical analysis

**Superiority tests.**
- The statistic is the one-sided t-test on the per-unit means of the paired differences, with K − 1 df.
- In this balanced design (every source has the same number of images per population) it equals the REML
  random-intercept model's test of the fixed effect, so no separate mixed model is fitted.
- A unit with no finite difference is dropped, which happens only with masked metrics on an empty mask.

**Certificates.**
- For synthetic data: the one-sided upper confidence bound at level 1 − α_f of the mean per-source fraction of
  restored-and-harmful images, by the t bound on the 150 source fractions.
- For real data (one image per unit): the exact Clopper–Pearson bound.
- The hypothesis is accepted if the bound is below the margin.
- The margins are 0.075 (synthetic) and 0.15 (real). The gates target α = 0.05 in expectation, and the margins
  leave room for sampling error at the confirm sizes:
  - synthetic: on dev2 the bound was 0.061;
  - real: with n = 100, the 99 % CP bound is below 0.15 for at most 6 harmful images (power 0.77 at a true rate of 0.05 and 0.89 at 0.04); a margin of 0.10 would allow 3 (power 0.26 and 0.43), which was the first draft and was changed on dev data (`openrr_gatecal`: 4 of 100 restored and harmful).

**Multiplicity.**
- The five families P, S, F, G and R are each tested at α_f = 0.01, Bonferroni over families, so the family-wise
  error rate is at most 0.05.
- Inside a family, the hypotheses form a fixed sequence: a hypothesis is tested only if every earlier one of its
  family was rejected.
- P1 is the single primary hypothesis of the study.

**Sensitivity analyses** (reported, never decisive):
- exact or Monte-Carlo sign-flip test on unit means;
- Wilcoxon signed-rank on unit means;
- cluster-bootstrap 95 % CI;
- image-level t-test;
- harm with δ ∈ {0, 0.5} dB and with ε = 35 dB;
- image-level Clopper–Pearson bounds at 95 % and 1 − α_f.

**Descriptive** (no test):
- means per arm in masked, full, low-severity and high-severity PSNR;
- RSGAR − S≡0.75 in masked and low-severity PSNR;
- gate coverage;
- the change on hard negatives;
- composite-only fusion numbers;
- all second-look results.

**Failures.**
- If a method fails on an image (exception or non-finite output), its output counts as the input for PSNR and as
  harmful for the certificates. Failures are listed.
- No image is excluded for any other reason.

## 8. Execution (each step once, in this order)

1. Set `status: frozen` below the title, then run `scripts/freeze_protocol.py --write`. It hashes every file in
   `docs/PROTOCOL_V2_ARTEFACTS.txt` (this protocol included), the `src/rsgar` tree and the network weights.
2. Run `scripts/run_confirmatory.sh`, which does the following once each, checking the freeze before every step:
   1. generate `confirm`;
   2. RSGAR and the constant controls on `confirm`;
   3. RSGAR on `openrr_test`;
   4. the three networks on `confirm` and `openrr_test`;
   5. the frozen fusion fits applied;
   6. the frozen gates applied;
   7. `scripts/analyse_replication.py`, written to `results/confirmatory/`.
3. Second look (not confirmatory): the same pipeline on the 494 SIR2, Real20 and Nature pairs, written to
   `results/second_look/`.

Every result is reported, whatever its sign.

## 9. Choices made on development data

Each choice was made by a rule stated before the result it uses was seen. Each was made on the data named, and
none on `confirm` or `openrr_test`.

| Choice | Data | Rule | Result | Record |
|---|---|---|---|---|
| Constant comparator chosen by the tuning rule | `calib` | `select_operating_point`, the images and limits that chose RSGAR's operating point | S≡0.25 (S≡0.5 breaks the low-severity loss limit) | `results/replication/constant_selection/` |
| Gate of RSGAR | dev1 / dev2 | scorer type by source-grouped CV AUGRC on dev1; α = 0.05 | logistic; τ on dev2 | `results/safety_gate/gate_fit_summary.json` |
| Network and fusion variant | dev1 (out-of-fold) | highest all-image full-image PSNR; variant among the pre-planned `iso` and `colour_iso` | Zhu, `colour_iso` (26.57 dB; DSRNet 25.32, Dong 25.61) | `results/deep_fusion/dev1_selection.md` |
| Fusion population | dev1 | — | all images. On composites alone, guided fusion is equal to the constant blend (+0.00 dB) and 0.42 dB below the raw network. The gain comes from reflection-free images, where the raw network harms | same |
| Gated deep output | dev1 (scorer on 1/3 of the sources, τ on 1/3, scored on 1/3, 20 partitions) | largest gated gain on positives with harm ≤ α | Zhu raw with DSRNet as second opinion (+4.01 dB; fused `colour_iso` +3.81) | `results/safety_gate/selection/dev1_gate_design.json` |
| Real deep pipeline | `openrr_dev` (τ on half, scored on half, 200 partitions; frozen synthetic deep scorer) | largest gated gain with harm ≤ α | Zhu `iso2d` (+1.61 dB; Dong `colour_iso` +1.56, Dong raw +1.58, Zhu raw +0.92) | `results/safety_gate/selection/openrr_dev_gate_design.json` |
| Real fusion of family R | `openrr_dev` | the same pipeline as the gated one, so R tests one real system | Zhu `iso2d`. The highest ungated out-of-fold PSNR was Dong `colour_iso` (28.09 vs 27.96 dB), first noted as the choice in `results/deep_fusion/openrr_dev_selection.md` and replaced by this rule before the freeze | `results/deep_fusion/openrr_dev_selection.md` |
| Real certificate margin | `openrr_gatecal` | power ≥ 0.75 at a true rate of 0.05 | 0.15 (first draft 0.10) | section 7 |
| Real-photo severity estimator | `openrr_dev`, held-out fold | — | the classical map stays RSGAR's map. The fine-tuned `severity_unet_real_r3.pt` ranks better (PLCC 0.56 vs 0.37), but it harms at RSGAR's operating point and was no better as a fusion guide (Zhu `colour_iso` 27.59 vs 27.52 dB); it is reported, not tested | `results/real_severity/summary.md` |

What dev data already showed, as expected effects (not results):
- **dev2 (RSGAR, gates in-sample):** P1 +0.74 dB, P5 +1.60 dB, S1 bound 0.061.
- **dev2 (fusion out-of-sample, fitted on dev1):** F1 +1.25 dB, F4 +1.16 dB, harm reduction 5.2 points.
- **Real:** RSGAR − S≡0.5 was +1.59 dB on `openrr_dev` and +2.86 dB on `openrr_gatecal`.
  - Ungated RSGAR is not better than the input on real photographs (+0.06 and −0.39 dB). No hypothesis claims it.

## 10. Deviations

None yet. Any departure from sections 3–8 after the freeze is listed here with its date and reason, and every
result it touches is labelled exploratory.
