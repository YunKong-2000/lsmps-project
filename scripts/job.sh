#!/bin/bash
# Runs in the checked-out GitHub repository on the Linux server.
set -eu
base=$1
folder=$2
mode=$3
shift 3
export LSMPS_OUTPUT_DIR="$base/$folder"
umask 077
if [[ $mode == build ]]; then
    [[ -f CMakeLists.txt ]] || { echo '尚未找到 CMakeLists.txt，无法编译。' >&2; exit 2; }
elif [[ $mode != run || $# == 0 ]]; then
    echo '无效的任务参数' >&2
    exit 2
fi
mkdir -p "$(dirname "$LSMPS_OUTPUT_DIR")"
mkdir "$LSMPS_OUTPUT_DIR"
git rev-parse HEAD > "$LSMPS_OUTPUT_DIR/commit.txt"
nohup bash -c '
    set -e
    out=$LSMPS_OUTPUT_DIR
    finish() {
        code=$?
        printf "%d\n" "$code" > "$out/.exitcode"
        mv "$out/.exitcode" "$out/exitcode.txt"
    }
    trap finish EXIT
    mode=$1
    shift
    build=build
    options=()
    if [[ -x /usr/local/cuda-12.2/bin/nvcc ]]; then
        toolkit=/usr/local/cuda-12.2
        build=build/cuda122
        export LD_LIBRARY_PATH="$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        options+=(-DCMAKE_CUDA_COMPILER="$toolkit/bin/nvcc"
                  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++
                  -DCUDAToolkit_ROOT="$toolkit"
                  -DCMAKE_CUDA_ARCHITECTURES=80-real)
    fi
    if [[ $mode == build ]]; then
        cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release "${options[@]}"
        cmake --build "$build" --parallel 4
    else
        "$@"
    fi
' job "$mode" "$@" </dev/null >"$LSMPS_OUTPUT_DIR/$mode.log" 2>&1 &
echo "远程任务 PID $!  目录 $LSMPS_OUTPUT_DIR"
