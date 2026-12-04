#!/bin/bash
# 一次性/每次开跑前：让 C 臂的 ops 插件**真的被加载**。
#
# 背景（2026-11-29 实测）：c.py 只往 .claude/settings.local.json 写了
# enabledPlugins，但 opb_c 的 ~/.claude.json 里没有 marketplace 注册，
# 且 marketplace.json 在 skill/ 之外的仓库根 —— 插件从未加载，C 臂全程
# 按裸 CC 干，审计判 invalid:no_loop_evidence（三题 C 全废）。
#
# 做法：把知识库快照到固定路径 → 以 opb_c 身份注册 marketplace + 安装插件。
# 快照属主必须是 opb_c：agent 要往里写 .artifacts / runs。
set -e
SRC=${1:-/workspace/tookit-skills}
OPB_ROOT="${OPBENCH_ROOT:-/workspace/claude-session}"
DST=${2:-$OPB_ROOT/skill-cache}
CLAUDE=${CLAUDE_BIN:-/opt/opbench-node/bin/claude}

rsync -a --exclude '.git' --exclude '.artifacts' --exclude '__pycache__' \
      "$SRC/" "$DST/"
chown -R opb_c:opb_c "$DST"

su - opb_c -c "$CLAUDE plugin marketplace add $DST" || true
su - opb_c -c "$CLAUDE plugin install ops@dcu-toolkit-marketplace" || true
su - opb_c -c "$CLAUDE plugin list" | grep -A1 'ops@' || {
  echo "✗ 插件未安装成功" >&2; exit 1; }
echo "✓ C 臂插件已就绪：$DST"
