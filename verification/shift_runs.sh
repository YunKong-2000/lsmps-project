#!/usr/bin/env bash
# Single sequential batch. CUDA_VISIBLE_DEVICES is set by the caller.
set -euo pipefail
exe=$1 root=$2 problem=$3 detector=$4 h=$5 dt=$6 end=$7
shift 7
case "$problem" in
    dam_break) common=(--field-period .025 --impact-audit);;
    hydrostatic) common=(--field-period .2);;
    *) exit 2;;
esac
case "$detector" in
    arc) common+=(--surface verified);;
    g30) common+=(--surface shibata --light-angle 30);;
    *) exit 2;;
esac
mkdir -p "$root"
for tag in "$@"; do
    dir="$root/$tag"
    if [[ -e "$dir" || -e "$dir.log" ]]; then echo "existing run $tag" >&2; exit 2; fi
    opt=()
    case "$tag" in
        base) opt=(--dynamic);;
        p) opt=(--predict-shift);;
        s) opt=(--slide-shift);;
        a) opt=(--adaptive-cap .04);;
        v) opt=(--volume-shift 1);;
        pa) opt=(--predict-shift --adaptive-cap .04);;
        pas) opt=(--predict-shift --adaptive-cap .04 --slide-shift);;
        pasv) opt=(--predict-shift --adaptive-cap .04 --slide-shift --volume-shift 1);;
        pasv25) opt=(--predict-shift --adaptive-cap .04 --slide-shift --volume-shift .25);;
        pa2) opt=(--predict-shift --adaptive-cap .02);;
        pa6) opt=(--predict-shift --adaptive-cap .06);;
        *) exit 2;;
    esac
    echo "start $tag $(date)"
    "$exe" --case "$problem" --dp "$h" --dt-max "$dt" --end "$end" --steps 15000 --projection compatible \
        --shift tensor --tensor-gain .005 --wall-shift guarded --shift-time .0005 --shift-audit \
        --remap kinetic --splash --filter 0 "${common[@]}" "${opt[@]}" --output "$dir" >"$dir.log" 2>&1 || {
        if [[ -e "$dir/dynamic/failure.json" ]]; then cat "$dir/dynamic/failure.json"
        else tail "$dir.log"; exit 1; fi
    }
    tail -1 "$dir/dynamic/steps.csv" |cut -c1-62
done
