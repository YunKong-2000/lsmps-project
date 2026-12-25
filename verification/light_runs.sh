#!/usr/bin/env bash
# Usage: bash verification/light_runs.sh SOLVER ROOT static|dam_break DP DT END TAG...
set -euo pipefail
exe=$1 root=$2 problem=$3 dp=$4 dt=$5 end=$6
shift 6
case "$problem" in
    dam_break) fixed=(--field-period "${FIELD_PERIOD:-.025}" --splash --filter 0 --shift-audit --remap kinetic
      --shift-time .0005 --impact-audit --shift tensor --tensor-gain .005 --wall-shift guarded);;
    static) problem=hydrostatic; fixed=(--field-period .2 --shift off);;
    *) exit 2;;
esac
mkdir -p "$root"
for tag in "$@"; do
    case "$tag" in
      verified) opt=(--surface verified);;
      paper) opt=(--surface shibata);;
      trained) opt=(--surface shibata --surface-range 1.8 --light-radius .4 --light-gap 30 --light-angle 45);;
      gap30) opt=(--surface shibata --light-gap 30 --light-angle 30);;
      r45) opt=(--surface shibata --light-radius .45 --light-angle 55);;
      g[0-9]*) opt=(--surface shibata --light-angle "${tag#g}");;
      n[0-9]*) opt=(--surface shibata --light-bins "${tag#n}" --light-angle 55);;
      *) echo "unknown run $tag" >&2; exit 2;;
    esac
    dir="$root/$tag"
    if [[ -e "$dir" || -e "$dir.log" ]]; then echo "existing run $tag" >&2; exit 2; fi
    echo "start $tag $(date)"
    "$exe" --case "$problem" --dp "$dp" --dt-max "$dt" --end "$end" --steps 12000 --projection compatible \
        "${fixed[@]}" "${opt[@]}" --output "$dir" >"$dir.log" 2>&1 || {
        if [[ -e "$dir/dynamic/failure.json" ]]; then cat "$dir/dynamic/failure.json"
        else tail "$dir.log"; exit 1; fi
    }
    tail -1 "$dir/dynamic/steps.csv" | cut -c1-55
done
