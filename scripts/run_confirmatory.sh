#!/usr/bin/env bash
# Confirmatory run of docs/PROTOCOL_V2.md, section 8: every step once, in order, with the freeze checked before each.
# Run it once, after `scripts/freeze_protocol.py --write` and with `status: frozen` in the protocol.  A failed step
# stops the run; rerunning a step is a deviation (protocol section 10).  Logs: results/confirmatory/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
GPY=".venv-gpu/bin/python"
LOG=results/confirmatory/logs
mkdir -p "$LOG"
step() { echo "=== $(date -Is) $*" | tee -a "$LOG/steps.log"; $PY scripts/freeze_protocol.py --check | tee -a "$LOG/steps.log"; }

# frozen choices (protocol sections 4 and 9)
SYN_FIT=results/deep_fusion/zhu2024__S-rsgar+dong2021_reflection__dev1/final_fit.json     # Zhu, colour_iso
REAL_FIT=results/deep_fusion/zhu2024__S-classical+dong2021_reflection__openrr_dev/final_fit.json   # Zhu, iso2d
GATE_RSGAR=models/safety_gate_rsgar_v1.joblib
GATE_DEEP=models/safety_gate_zhu2024_raw_v1.joblib
GATE_RSGAR_REAL=models/safety_gate_rsgar_real_v1.joblib
GATE_DEEP_REAL=models/safety_gate_deep_real_v1.joblib
REAL_DEEP_METHOD=zhu2024                     # network of the real deep pipeline (section 9)
REAL_DEEP_VARIANT=iso2d                      # its fused (and gated) output (section 9)

step "1 generate confirm"
$PY scripts/generate_replication_data.py --splits confirm --protocol docs/PROTOCOL_V2.md > "$LOG/1_generate.log" 2>&1

step "2 RSGAR and constant controls on confirm"
$PY scripts/run_replication.py run --split data/synthetic/confirm --out results/replication/confirm --save-maps \
    --save-outputs --workers 4 > "$LOG/2_replication_confirm.log" 2>&1

step "3 RSGAR on openrr_test"
$PY scripts/run_replication_real.py run --subsets openrr_test --out results/replication/openrr_test --workers 3 \
    > "$LOG/3_replication_openrr_test.log" 2>&1
$GPY -I scripts/run_replication_real.py learned-maps --subsets openrr_test --out results/replication/openrr_test \
    --workers 2 >> "$LOG/3_replication_openrr_test.log" 2>&1

step "4 deep networks on confirm and openrr_test"
for m in zhu2024 dsrnet dong2021; do
  $GPY scripts/run_deep_baselines.py --methods input $m --save-outputs --datasets synthetic \
      --data-synthetic data/synthetic/confirm --synthetic-subset synthetic_confirm --out-dir data/deep_outputs/confirm \
      > "$LOG/4_deep_${m}_confirm.log" 2>&1
  $GPY scripts/run_deep_baselines.py --methods input $m --save-outputs --datasets openrr_test \
      --data-real data/real_train --out-dir data/deep_outputs/openrr_test > "$LOG/4_deep_${m}_openrr_test.log" 2>&1
done

step "5 fusion: frozen fits applied"
$PY scripts/fit_deep_fusion.py apply --root data/deep_outputs/confirm --subset synthetic_confirm \
    --synthetic-split data/synthetic/confirm --fit "$SYN_FIT" --severity results/replication/confirm/maps \
    --variants const,iso,colour_iso --run-name zhu2024__apply_confirm --save-images --save-variants colour_iso,raw \
    --no-oracles --workers 4 > "$LOG/5_fusion_confirm.log" 2>&1
$PY scripts/fused_to_replication.py --fusion-dir results/deep_fusion/zhu2024__apply_confirm --variant raw \
    --maps results/replication/confirm/maps --out results/replication/confirm__zhu2024_raw >> "$LOG/5_fusion_confirm.log" 2>&1
$PY scripts/fit_deep_fusion.py apply --root data/deep_outputs/openrr_test --real-root data/real_train \
    --real-subsets openrr_test --max-side 512 --fit "$REAL_FIT" --severity results/replication/openrr_test/maps \
    --variants const,$REAL_DEEP_VARIANT --run-name ${REAL_DEEP_METHOD}__apply_openrr_test --save-images \
    --save-variants $REAL_DEEP_VARIANT,raw --no-oracles --workers 4 > "$LOG/5_fusion_openrr_test.log" 2>&1
$PY scripts/fused_to_replication.py --fusion-dir results/deep_fusion/${REAL_DEEP_METHOD}__apply_openrr_test \
    --variant $REAL_DEEP_VARIANT --maps results/replication/openrr_test/maps \
    --out results/replication/openrr_test__${REAL_DEEP_METHOD}_${REAL_DEEP_VARIANT} >> "$LOG/5_fusion_openrr_test.log" 2>&1

step "6 gates applied"
$PY scripts/fit_safety_gate.py apply --gate $GATE_RSGAR --split confirm > "$LOG/6_gates.log" 2>&1
$PY scripts/fit_safety_gate.py apply --gate $GATE_DEEP --split confirm__zhu2024_raw >> "$LOG/6_gates.log" 2>&1
$PY scripts/fit_safety_gate.py apply --gate $GATE_RSGAR_REAL --split openrr_test --real-root data/real_train \
    >> "$LOG/6_gates.log" 2>&1
$PY scripts/fit_safety_gate.py apply --gate $GATE_DEEP_REAL --split openrr_test__${REAL_DEEP_METHOD}_${REAL_DEEP_VARIANT} \
    --real-root data/real_train >> "$LOG/6_gates.log" 2>&1

step "7 analysis"
cat > results/confirmatory/spec.json <<JSON
{"split": "confirm",
 "rep": "results/replication/confirm",
 "gate": "results/safety_gate/gate_applied_confirm.csv",
 "fusion": "results/deep_fusion/zhu2024__apply_confirm/per_image.csv", "fusion_variant": "colour_iso",
 "fused_gate": "results/safety_gate/gate_applied_confirm__zhu2024_raw.csv",
 "real": {"rep": "results/replication/openrr_test",
          "gate": "results/safety_gate/gate_applied_openrr_test.csv",
          "fusion": "results/deep_fusion/${REAL_DEEP_METHOD}__apply_openrr_test/per_image.csv",
          "fusion_variant": "${REAL_DEEP_VARIANT}",
          "fused_gate": "results/safety_gate/gate_applied_openrr_test__${REAL_DEEP_METHOD}_${REAL_DEEP_VARIANT}.csv"}}
JSON
$PY scripts/analyse_replication.py --spec results/confirmatory/spec.json --out results/confirmatory \
    > "$LOG/7_analysis.log" 2>&1
echo "=== $(date -Is) confirmatory run complete" | tee -a "$LOG/steps.log"
