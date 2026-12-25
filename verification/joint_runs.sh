#!/usr/bin/env bash
# All changes confined to the near-wall PPE stencil and its divergence.
set -euo pipefail
exe=$1 root=$2 problem=$3 dp=$4 dt=$5 end=$6
shift 6
mkdir -p "$root"
case "$problem" in
    dam_break) extra=(--field-period .025 --impact-audit --surface verified);;
    hydrostatic) extra=(--field-period .2 --surface verified);;
    *) exit 2;;
esac
for tag in "$@"; do
    wall=${tag%_*}; div=${tag#*_}
    test ! -e "$root/$tag"
    echo "start $tag $(date)"
    "$exe" --case "$problem" --dp "$dp" --dt-max "$dt" --end "$end" --steps 15000 --projection compatible \
      --shift tensor --tensor-gain .005 --wall-shift guarded --shift-time .0005 --predict-shift --adaptive-cap .04 \
      --shift-audit --splash --remap kinetic --filter 0 "${extra[@]}" --pressure-wall "$wall" --wall-divergence "$div" \
      --output "$root/$tag" > "$root/$tag.log" 2>&1 || {
        if [[ -f "$root/$tag/dynamic/failure.json" ]]; then cat "$root/$tag/dynamic/failure.json"
        else tail "$root/$tag.log"; exit 1; fi
    }
    tail -1 "$root/$tag/dynamic/steps.csv"|cut -c1-68
done
