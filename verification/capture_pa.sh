#!/usr/bin/env bash
# Matched P+A control. Keep the standard dam defaults for all other users.
set -euo pipefail
exe=$1 root=$2 h=$3 dt=$4
test ! -e "$root"
"$exe" --case dam_break --dp "$h" --dt-max "$dt" --end .63 --steps 15000 --projection compatible \
  --field-period .025 --impact-audit --shift tensor --tensor-gain .005 --wall-shift guarded \
  --shift-time .0005 --shift-audit --remap kinetic --splash --filter 0 --surface verified \
  --predict-shift --adaptive-cap .04 --pressure-capture-from .385 --output "$root"
