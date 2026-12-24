#!/bin/bash
source "$(dirname "$0")/remote_common.sh"
[[ $# -ge 2 ]] || fail '用法: ./scripts/remote_run.sh 算例名 可执行程序 [参数...]'
start_job run "$@"
