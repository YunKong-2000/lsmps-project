#!/usr/bin/env bash
# Matched dam and hydrostatic runs; keep the original 16-step correction
# except in explicitly named solo control groups.
set -euo pipefail
exe=$1 root=$2 problem=$3 dp=$4 dt=$5 end=$6
shift 6
mkdir -p "$root"
case "$problem" in
    dam_break) extra=(--field-period .025 --impact-audit);;
    hydrostatic) extra=(--field-period .2);;
    *) exit 2;;
esac
for tag in "$@"; do
    test ! -e "$root/$tag"
    case "$tag" in
        ref) mode=(--projection compatible);;
        raw) mode=(--projection standard);;
        solo[0-9]*) mode=(--projection standard --adjoint-iters "${tag#solo}");;
        adj[0-9]*) mode=(--projection compatible --adjoint-iters "${tag#adj}");;
        *) exit 2;;
    esac
    echo "start $tag $(date)"
    "$exe" --case "$problem" --dp "$dp" --dt-max "$dt" --end "$end" --steps 15000 "${mode[@]}" \
      --shift tensor --tensor-gain .005 --wall-shift guarded --shift-time .0005 --predict-shift --adaptive-cap .04 \
      --shift-audit --splash --remap kinetic --filter 0 "${extra[@]}" --surface verified --pressure-wall wet \
      --wall-divergence independent --output "$root/$tag" > "$root/$tag.log" 2>&1 || {
        if [[ -f "$root/$tag/dynamic/failure.json" ]]; then cat "$root/$tag/dynamic/failure.json"
        else tail "$root/$tag.log"; exit 1; fi
    }
    tail -1 "$root/$tag/dynamic/steps.csv"|cut -c1-68
done
