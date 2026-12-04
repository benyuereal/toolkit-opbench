#!/usr/bin/env bash
# 并行起多臂：每个臂绑一张不同的空闲卡，**同时**开始。
#
# 为什么要有它：串行跑会等「臂数 × 预算」，而且后面的臂要等前面腾卡。
# 业主多次强调「opbench 都是几个臂同时开始」（2026-12-01）。
#
# 用法：
#   bash harness/launch_arms.sh --task gemm-fp8-l1 --arms A,C,D --budget 1800
#
# 约束（harness 自己也会检查，这里先把话说在前面）：
#   - 三臂同 budget、同任务文本；
#   - 同一个 OPBENCH_ENV，且该文件对臂用户（opb_a/opb_c/opb_d）**可读**；
#   - 每臂一张独立的卡（OPBENCH_DEVICE），否则并行会互相抢。
set -euo pipefail

OPB_ROOT="${OPBENCH_ROOT:-/workspace/claude-session}"
TASK=""; ARMS="A,C,D"; BUDGET=1800; ENV_FILE="${OPBENCH_ENV:-$OPB_ROOT/opbench.env}"
while [ $# -gt 0 ]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --budget) BUDGET="$2"; shift 2 ;;
    --env) ENV_FILE="$2"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
[ -n "$TASK" ] || { echo "缺 --task" >&2; exit 2; }
[ -r "$ENV_FILE" ] || { echo "env 文件不可读：$ENV_FILE" >&2; exit 2; }

IFS=',' read -r -a arm_list <<< "$ARMS"
n=${#arm_list[@]}

# 挑 n 张空闲卡（HCU<20%），没有就退化为前 n 张并提示
mapfile -t idle < <(hy-smi 2>/dev/null | awk 'NR>4 && NF>=7 {v=$7; sub("%","",v); if (v+0 < 20) print $1}')
if [ "${#idle[@]}" -lt "$n" ]; then
  echo "⚠ 只有 ${#idle[@]} 张卡 <20%，要 $n 张 —— 仍并行起，但可能有争抢" >&2
  mapfile -t idle < <(seq 0 $((n - 1)))
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
pids=(); logs=()
for i in "${!arm_list[@]}"; do
  arm="${arm_list[$i]}"; dev="${idle[$i]}"
  log="/tmp/opb_${TASK}_${arm}.log"
  echo "▶ arm $arm → GPU$dev（日志 $log）"
  OPBENCH_ENV="$ENV_FILE" OPBENCH_DEVICE="$dev" \
    python3 "$root/harness/launch.py" --task "$TASK" --arm "$arm" --budget "$BUDGET" \
    > "$log" 2>&1 &
  pids+=($!); logs+=("$log")
done

echo "已同时启动 $n 个臂；等待全部结束…"
rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "✓ ${arm_list[$i]} 结束（${logs[$i]}）"
  else
    echo "✗ ${arm_list[$i]} 失败（${logs[$i]}）"; rc=1
  fi
done
exit $rc
