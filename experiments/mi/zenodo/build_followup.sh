#!/bin/bash
# Add the review follow-up data as a fourth Zenodo zip, without rebuilding
# the three main zips (see build_archive.sh):
#
#   bash experiments/mi/zenodo/build_followup.sh [OUT]
#
#   blade-mi-review-followup.zip  reader-control activations (Sec. 4.1),
#     ranked multi-parent counterfactuals (Sec. 5), regex-vs-judge concept
#     labels (Sec. 7) and their result tables
# and appends its checksum to OUT/SHA256SUMS. Paths are relative to the
# repository root; text files are anonymised as in build_archive.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MI=experiments/mi
HOMEDIR=$(echo "$ROOT" | cut -d/ -f1-3)
NAME=$(basename "$HOMEDIR")
OUT=${1:-$HOMEDIR}
ZIP=blade-mi-review-followup.zip
STAGE=$OUT/.zenodo-blade-mi-followup-stage
rm -rf "$STAGE" && mkdir -p "$STAGE"
cd "$ROOT"
FILES=(
  $MI/exp01_probing/data/processed/main/reader-qwen3-8b.npz
  $MI/exp01_probing/data/processed/main/reader-gemma-3-12b.npz
  $MI/exp01_probing/results/main/followup/reader_controls.csv
  $MI/exp02_feedback_attribution/data/processed/cf-multi
  $MI/exp02_feedback_attribution/data/raw/cf-multi
  $MI/exp02_feedback_attribution/results/cf-multi
  $MI/exp05_steering/results/concept-validation
)
for f in "${FILES[@]}"; do
  mkdir -p "$STAGE/$(dirname "$f")"
  cp -rL "$f" "$STAGE/$f"
done
REAL=$(cd "$(readlink -f "$MI/exp01_probing/data")/../../../.." && pwd)
grep -rlIZ -e "$ROOT" -e "$REAL" -e "$HOMEDIR" "$STAGE" |
  xargs -0 -r sed -i -e "s#$ROOT#<BLADE_ROOT>#g" -e "s#$REAL#<BLADE_ROOT>#g" \
    -e "s#$HOMEDIR#<HOME>#g" || true
if grep -rqI -e "$NAME" -e "$USER" -e "$(hostname -s)" "$STAGE"; then
  echo "identifying strings left:" >&2
  grep -rlI -e "$NAME" -e "$USER" -e "$(hostname -s)" "$STAGE" | head >&2
  exit 1
fi
cat > "$STAGE/README_followup.md" <<'MD'
# Review follow-up data (fourth archive)

Unzip in the repository root next to the three main archives.

* `exp01_probing/data/processed/main/reader-<model>.npz`: mean
  residual-stream activations per layer for the reader controls of the
  crash probe (Sec. 4.1): teacher-forced generation and code prefixes
  (10/25/50/75%) for Qwen3-8B, the finished code read alone, and the
  model asked whether the code will crash (Qwen3-8B, Gemma-3-12B).
  Script: `exp01_probing/scripts/11_reader_controls.py`; AUROCs in
  `exp01_probing/results/main/followup/reader_controls.csv`.
* `exp02_feedback_attribution/{data/processed,data/raw,results}/cf-multi`:
  ranked multi-parent counterfactuals (Sec. 5, Appendix): 36 sets of four
  parents in four variants (true ranking, reversed ranking, reversed
  scores with the order kept, no scores), four offspring each (576
  evaluated). Scripts `07_prepare_multiparent.py`,
  `04_generate_counterfactuals.py --tag cf-multi`,
  `08_summarise_multiparent.py`.
* `exp05_steering/results/concept-validation`: regex concept labels
  against an LLM judge (Qwen3-14B) on 240 algorithms of
  `llamea-confirm` (Sec. 7, limitations). Script
  `exp05_steering/scripts/22_concept_validation.py`.
MD
(cd "$STAGE" && find . -type f -printf '%s\t%P\n' | sort -k2 > FILES_followup.txt)
rm -f "$OUT/$ZIP"
(cd "$STAGE" && zip -q -r "$OUT/$ZIP" .)
rm -rf "$STAGE"
cd "$OUT"
touch SHA256SUMS
grep -v "  $ZIP\$" SHA256SUMS > SHA256SUMS.tmp || true
sha256sum "$ZIP" >> SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS
ls -l "$ZIP" SHA256SUMS && cat SHA256SUMS
