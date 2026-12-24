#!/bin/bash
source "$(dirname "$0")/remote_common.sh"
echo "每 ${LSMPS_INTERVAL} 秒从 $LSMPS_HOST 拉取结果，按 Ctrl+C 停止。"
while :; do
    sync_once "$@" || echo '本次未完成，下轮自动重试。' >&2
    sleep "$LSMPS_INTERVAL"
done
