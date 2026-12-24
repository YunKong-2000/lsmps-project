#!/bin/bash
source "$(dirname "$0")/remote_common.sh"
[[ $# == 0 ]] || fail '用法: ./scripts/remote_build.sh'
start_job build _build
