#!/bin/bash
# Add the campaigns run after the review follow-up as a fifth Zenodo zip,
# without rebuilding the other four (see build_archive.sh,
# build_followup.sh):
#
#   bash experiments/mi/zenodo/build_update.sh [OUT]
#
#   blade-mi-update.zip  closed loop on Qwen3-14B, temperature 1.1 on BBOB,
#     Bragg extension seeds (raw run logs and result tables)
# and appends its checksum to OUT/SHA256SUMS. Paths are relative to the
# repository root; text files are anonymised as in build_archive.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MI=experiments/mi
HOMEDIR=$(echo "$ROOT" | cut -d/ -f1-3)
NAME=$(basename "$HOMEDIR")
OUT=${1:-$HOMEDIR}
ZIP=blade-mi-update.zip
STAGE=$OUT/.zenodo-blade-mi-update-stage
rm -rf "$STAGE" && mkdir -p "$STAGE"
cd "$ROOT"
FILES=(
  $MI/exp05_steering/data/raw/llamea-q14b-mabbob200
  $MI/exp05_steering/results/llamea-q14b-mabbob200
  $MI/exp05_steering/data/raw/llamea-bbob-f20-temp11
  $MI/exp05_steering/results/llamea-bbob-f20-temp11
  $MI/exp05_steering/data/raw/llamea-bbob-f2-temp11
  $MI/exp05_steering/results/llamea-bbob-f2-temp11
  $MI/exp05_steering/data/raw/llamea-bbob-f9-temp11
  $MI/exp05_steering/results/llamea-bbob-f9-temp11
  $MI/exp05_steering/data/raw/llamea-bragg2-ext
  $MI/exp05_steering/results/llamea-bragg2-ext
  $MI/exp05_steering/results/llamea-bbob-temp11
  $MI/exp05_steering/results/llamea-bragg2-pooled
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
cat > "$STAGE/README_update.md" <<'MD'
# Campaigns added after the review follow-up (fifth archive)

Unzip in the repository root next to the other four archives. All are
LLaMEA runs of `exp05_steering/scripts/05_llamea.py`; per-campaign tables
(`runs.csv`, `solutions.csv`, `arms.csv`, ...) come from
`06_llamea_analyze.py`.

* `exp05_steering/{data/raw,results}/llamea-q14b-mabbob200`: closed loop
  on Qwen3-14B, MA-BBOB 5-D, 200 evaluations, seeds 600-623, arms control,
  exploit dial and fixed dial +0.25 (Sec. 6, Appendix).
  Tests: `25_q14b_analyze.py` (`q14b.md`, `q14b_tests.csv`).
* `exp05_steering/{data/raw,results}/llamea-bbob-f{20,2,9}-temp11`:
  temperature 1.1 without steering on BBOB f20, f2 and f9 (20-D, 100
  evaluations, seeds 500-509), paired with the BBOB campaigns of
  `blade-mi-results.zip` (Sec. 6, Appendix). Tests:
  `24_bbob_temp11_analyze.py` (`results/llamea-bbob-temp11`).
* `exp05_steering/{data/raw,results}/llamea-bragg2-ext`: 38 further seeds
  (422-459) of the steered loop on Bragg (control, adaptive, explore and
  exploit dial), pooled with `llamea-bragg2` for the Bragg results (Sec. 6,
  Appendix). Tests: `23_bragg2_pooled_analyze.py`
  (`results/llamea-bragg2-pooled`).
MD
(cd "$STAGE" && find . -type f -printf '%s\t%P\n' | sort -k2 > FILES_update.txt)
rm -f "$OUT/$ZIP"
(cd "$STAGE" && zip -q -r "$OUT/$ZIP" .)
rm -rf "$STAGE"
cd "$OUT"
touch SHA256SUMS
grep -v "  $ZIP\$" SHA256SUMS > SHA256SUMS.tmp || true
sha256sum "$ZIP" >> SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS
ls -l "$ZIP" SHA256SUMS && cat SHA256SUMS
