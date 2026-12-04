#!/bin/bash
cd /workspace/toolkit-opbench || exit 1
# 跑批根：环境变量优先，默认独立盘（/tmp 是根盘，2026-12-03 满了 98%）
OPB_ROOT="${OPBENCH_ROOT:-/workspace/claude-session}"
RUNS_ROOT_DIR="${OPBENCH_ISOLATED_ROOT:-$OPB_ROOT/runs}"
export OPBENCH_ENV=/workspace/opendesign-sk.env
LOG=runs/fix_A_$(date +%m%d_%H%M).log
echo "[fix] waiting for main batch to finish..." >> "$LOG"
while tmux has-session -t opbench 2>/dev/null; do sleep 30; done
echo "[fix] main done at $(date)" >> "$LOG"
for t in mla-sparse-l1 norm-fused-add-rmsnorm-l1 moe-gating-l1; do
  d="$RUNS_ROOT_DIR/arm-A/$t/attempt-1"
  if [ -f "$d/results/bench_std.json" ]; then
    echo "[fix][skip] $t/A 已有 bench_std" >> "$LOG"; continue
  fi
  echo "[fix][run] $t/A $(date +%H:%M:%S)" >> "$LOG"
  # ⚠️ 2026-12-03：原句 `rm -rf "$RUNS_ROOT_DIR/arm-A/$t/attempt-"*` 是
  # 事故 1 的同形命令（删 runs 下的 attempt 目录，1879 文件永久丢失）。
  # 已拆除：改为**显式列出**要清理的目录 + 二次确认，不再用通配符 rm -rf。
  for _d in "$RUNS_ROOT_DIR/arm-A/$t"/attempt-*; do
    [ -d "$_d" ] || continue
    echo "  [手动确认] 要清理旧 attempt：$_d"
    echo "  （出于安全，本脚本不再自动删除；确认后手工 rm -rf 该路径）"
  done
  python3 -u -m harness.launch --task "$t" --arm A --budget 1800 --max-usd 5.0 >> "$LOG" 2>&1
  if [ -f "$d/results/bench_std.json" ]; then
    echo "[fix][OK] $t/A $(date +%H:%M:%S)" >> "$LOG"
  else
    echo "[fix][MISS] $t/A $(date +%H:%M:%S)" >> "$LOG"
  fi
done
echo "[fix] ALL DONE $(date)" >> "$LOG"
