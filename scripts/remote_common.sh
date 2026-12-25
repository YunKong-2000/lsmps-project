# Shared by the local commands. Compatible with macOS Bash 3.2 and openrsync.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fail() { echo "$*" >&2; exit 2; }
[[ -f "$root/remote.local" ]] || fail '请先将 remote.example 复制为 remote.local 并填写 SSH 别名和路径。'
source "$root/remote.local"
[[ $LSMPS_HOST =~ ^[A-Za-z0-9][A-Za-z0-9._@-]*$ ]] || fail 'SSH 别名无效'
for path in "$LSMPS_REPO" "$LSMPS_RESULTS"; do
    [[ $path =~ ^/[A-Za-z0-9_./-]+$ && $path != *..* && $path != / && $path != */ ]] || fail '请使用不含空格且不以 / 结尾的绝对路径'
done
[[ $LSMPS_INTERVAL =~ ^[1-9][0-9]*$ ]] || fail '同步间隔应为正整数秒'
ssh_cmd=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
sync_once() {
    local sub="" fields=no ppe=no arg dst
    for arg in "$@"; do
        case "$arg" in
            --fields) fields=yes ;;
            --ppe) ppe=yes ;;
            *) [[ -z $sub && $arg =~ ^[a-zA-Z0-9_][a-zA-Z0-9._/-]*$ && $arg != *..* ]] || fail '用法: [算例名或相对目录] [--fields] [--ppe]'
               sub="${arg%/}/" ;;
        esac
    done
    dst="$root/results/$sub"
    mkdir -p "$dst"
    local filters=('--exclude=.*' '--include=*/')
    if [[ $ppe == yes ]]; then
        filters+=('--include=*.mtx')
    else
        filters+=('--exclude=neighbors.csv' '--exclude=rhs.csv')
    fi
    for ext in log csv tsv json jsonl txt out err yaml yml; do
        filters+=("--include=*.$ext")
    done
    if [[ $fields == yes ]]; then
        filters+=('--include=pressure_steps.bin')
        for ext in vtp vtu vtk pvd pvtu pvtp; do filters+=("--include=*.$ext"); done
    fi
    # Pull only. No --delete, --inplace, symlinks, restart files, or code uploads.
    rsync -rtv --timeout=90 -e "${ssh_cmd[*]}" "${filters[@]}" '--exclude=*' \
        "$LSMPS_HOST:$LSMPS_RESULTS/$sub" "$dst"
}
start_job() {
    local mode=$1 name=$2 runid remote arg folder code
    shift 2
    [[ $name =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]] || fail '算例名只允许字母、数字、下划线和连字符'
    runid="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
    folder="$name/$runid"
    remote="cd '$LSMPS_REPO' && bash scripts/job.sh '$LSMPS_RESULTS' '$folder' '$mode'"
    local quote="'" escaped="'\\''"
    for arg in "$@"; do
        # Single-quote each remote argv element; never evaluate solver options.
        remote+=" '${arg//$quote/$escaped}'"
    done
    "${ssh_cmd[@]}" "$LSMPS_HOST" "$remote"
    echo "日志目录: $root/results/$folder"
    echo "按 Ctrl+C 只停止本地同步。恢复同步: ./scripts/watch_results.sh $folder"
    while :; do
        if sync_once "$folder" && [[ -f "$root/results/$folder/exitcode.txt" ]]; then
            # One last pass in case rsync listed the log before the final flush.
            sync_once "$folder"
            code=$(cat "$root/results/$folder/exitcode.txt")
            [[ $code =~ ^[0-9]+$ ]] || fail '远程退出码无效'
            echo "远程任务已结束，退出码 $code"
            return "$code"
        fi
        sleep "$LSMPS_INTERVAL"
    done
}
