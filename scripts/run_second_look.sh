#!/usr/bin/env bash
# Second look (docs/PROTOCOL_V2.md, section 8, step 3): the frozen real pipelines on the 494 SIR2 / Real20 / Nature
# pairs, which every method has been evaluated on before.  NOT confirmatory: same statistics, labelled "second look".
# Uses the network outputs already in data/deep_outputs/eval (512 px, the same resize rule).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
OUT=results/second_look
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/replication" "$OUT/deep" "$OUT/fusion" "$OUT/gates"
$PY scripts/freeze_protocol.py --check | tee -a "$LOG/steps.log"
REAL_FIT=results/deep_fusion/zhu2024__S-classical+dong2021_reflection__openrr_dev/final_fit.json
SUBSETS="sir2_objects sir2_postcard sir2_wild real20 nature"
for sub in $SUBSETS; do
  echo "=== $(date -Is) $sub" | tee -a "$LOG/steps.log"
  [ -f "$OUT/replication/$sub/run_info.json" ] || $PY scripts/run_replication_real.py run --real-root data/real \
      --subsets $sub --out "$OUT/replication/$sub" --workers 4 > "$LOG/rsgar_$sub.log" 2>&1
  $PY scripts/fit_deep_fusion.py apply --root data/deep_outputs/eval --real-root data/real --real-subsets $sub \
      --max-side 512 --fit "$REAL_FIT" --severity "$OUT/replication/$sub/maps" --variants const,iso2d \
      --out-dir "$OUT/fusion/zhu2024__apply_$sub" --run-name zhu2024__apply_$sub --save-images \
      --save-variants iso2d,raw --no-oracles --workers 4 > "$LOG/fusion_$sub.log" 2>&1
  $PY scripts/fused_to_replication.py --fusion-dir "$OUT/fusion/zhu2024__apply_$sub" --variant iso2d \
      --maps "$OUT/replication/$sub/maps" --out "$OUT/replication/${sub}__zhu2024_iso2d" >> "$LOG/fusion_$sub.log" 2>&1
  # the gates read the second-opinion network from <deep-root>/<split>/outputs/<method>/<split>
  for d in "$sub" "${sub}__zhu2024_iso2d"; do
    mkdir -p "$OUT/deep/$d/outputs/dsrnet"
    ln -sfn "$(pwd)/data/deep_outputs/eval/outputs/dsrnet/$sub" "$OUT/deep/$d/outputs/dsrnet/$d"
  done
  $PY scripts/fit_safety_gate.py apply --gate models/safety_gate_rsgar_real_v1.joblib --split $sub --real-root data/real \
      --rep-root "$OUT/replication" --deep-root "$OUT/deep" --out "$OUT/gates" > "$LOG/gates_$sub.log" 2>&1
  $PY scripts/fit_safety_gate.py apply --gate models/safety_gate_deep_real_v1.joblib --split ${sub}__zhu2024_iso2d \
      --real-root data/real --rep-root "$OUT/replication" --deep-root "$OUT/deep" --out "$OUT/gates" \
      >> "$LOG/gates_$sub.log" 2>&1
done
# pooled files (all 494 pairs) and one analysis per subset and pooled; only family R applies here
$PY - "$OUT" $SUBSETS <<'PYEOF'
import csv, json, sys
from pathlib import Path
out, subs = Path(sys.argv[1]), sys.argv[2:]
def cat(paths, dst):
    # image ids are made unique across subsets (names such as "003" occur in more than one subset)
    rows = []
    for p in paths:
        sub = next(s for s in subs if s in str(p))
        for r in csv.DictReader(open(p)):
            key = "image_id" if "image_id" in r else "image"
            r[key] = f"{sub}/{r[key]}"
            rows.append(r)
    dst.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
pool = out / "pooled"
cat([out / "replication" / s / "per_image.csv" for s in subs], pool / "rep" / "per_image.csv")
cat([out / "gates" / f"gate_applied_{s}.csv" for s in subs], pool / "gate.csv")
cat([out / "fusion" / f"zhu2024__apply_{s}" / "per_image.csv" for s in subs], pool / "fusion.csv")
cat([out / "gates" / f"gate_applied_{s}__zhu2024_iso2d.csv" for s in subs], pool / "fused_gate.csv")
specs = {s: {"rep": f"{out}/replication/{s}", "gate": f"{out}/gates/gate_applied_{s}.csv",
             "fusion": f"{out}/fusion/zhu2024__apply_{s}/per_image.csv", "fusion_variant": "iso2d",
             "fused_gate": f"{out}/gates/gate_applied_{s}__zhu2024_iso2d.csv"} for s in subs}
specs["all494"] = {"rep": f"{pool}/rep", "gate": f"{pool}/gate.csv", "fusion": f"{pool}/fusion.csv",
                   "fusion_variant": "iso2d", "fused_gate": f"{pool}/fused_gate.csv"}
for name, real in specs.items():
    (out / "specs").mkdir(exist_ok=True)
    json.dump({"split": f"SECOND LOOK (not confirmatory): {name}", "real": real}, open(out / "specs" / f"{name}.json", "w"), indent=1)
PYEOF
for f in "$OUT"/specs/*.json; do
  n=$(basename "$f" .json)
  $PY scripts/analyse_replication.py --spec "$f" --out "$OUT/analysis/$n" > "$LOG/analysis_$n.log" 2>&1
done
echo "=== $(date -Is) second look complete" | tee -a "$LOG/steps.log"
