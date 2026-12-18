# HARNESS-ENV：把 v2 开关（`OPS_V2`）传进 C 臂

> **2026-12-18 注：本文写于 2026-12-06。** 之后 tookit-skills 改名并迁到 `src/bearkernel`，跑批根从 `/tmp/opbench-run` 迁到 `/workspace/claude-session/runs`（`harness/paths.py`）。文中 `/tmp/...` 路径为当时事实，现状以 `docs/ARCHITECTURE.md` 为准。

> 任务：attempt-67 需要 `OPS_V2=prompt`（或 `next`/`shadow`，见
> `V2-WIRING-PLAN.md`——该文件不在本仓库）让被测 agent 拿到 v2 prompt/next 输出。
> 本文记录：为什么旧链路传不进去、加了什么最小机制、怎么验证、attempt-67 怎么用。
>
> 改动范围：只动 harness（`harness/launch.py` + 新测试 + 本文档），不改 tookit-skills。

## 1. 结论（TL;DR）

- **旧状态：传不进去。** C 臂带独立用户，走 `su - opb_c -c "<cmd>"`；登录 shell
  **重置环境**，`subprocess.Popen(env=...)` 的变量到不了被测进程。在启动方
  `export OPS_V2=prompt` 也没用。
- **新机制：** `--arm-env K=V`（可重复）/ `OPBENCH_ARM_ENV="K=V ..."`，
  **默认空、向后兼容**；su 路径在子 shell 里显式 `export`，非 su 路径走 `env=`；
  生效值写进 `meta.json` 的 `arm_env` / `arm_env_transport`。
- attempt-67 用法（单臂 C）：

  ```bash
  # 方式 A：直接起单臂
  python3 harness/launch.py --task moe-layer-l1-opt --arm C --budget 2400 \
      --arm-env OPS_V2=prompt

  # 方式 B：launch_arms.sh（OPBENCH_ARM_ENV 会被子进程继承）
  OPBENCH_ARM_ENV="OPS_V2=prompt" \
      bash harness/launch_arms.sh --task moe-layer-l1-opt --arms C --budget 2400
  ```

  attempt 结束后在 `meta.json` 里核对：`"arm_env": {"OPS_V2": "prompt"}`、
  `"arm_env_transport": "su-export"`；agent 侧可让它执行 `printenv OPS_V2` 自证。

## 2. 问题与实测证据（2026-12-06）

`harness/launch.py::_execute_once()` 原来的环境注入只有两种：

1. 非 su 路径：`env = os.environ.copy() + _load_env() + 内部 pin`，`Popen(env=env)`；
2. su 路径（A/C/D 臂带独立用户）：登录 shell 会丢 `env=`，所以只把
   **绑卡 / 预算截止 / 遥测 / DTK** 这几类在子 shell 里再 `export` 一次
   （代码注释里写得很清楚：`OPBENCH_DEADLINE_TS` 到不了被测进程）。

`OPS_V2` 不在任何一份显式清单里 → 走 su 的臂拿不到。用 `printenv` 替身走
**真实** `_execute_once`（不跑 GPU/真臂）实测：

| 场景 | 启动方环境 | 结果 |
|---|---|---|
| C 臂（`su - opb_c`） | `OPS_V2=prompt`（仅 ambient） | **`OPS_V2=<unset>`** ← 病根 |
| B 臂（无 su） | `OPS_V2=prompt`（ambient） | `OPS_V2=prompt` |

同一份 `env=`，B 臂可见、C 臂不可见 —— 差异只来自 `su` 登录 shell，不是环境没设。

> 复现脚本（容器内，需 root + opb_c 用户）：把 `claude` 命令换成
> `sh -c 'printenv OPS_V2'` 传入 `_execute_once(..., arm_env=...)`，
> 读 attempt cwd 里的 `_stdout.jsonl`。该路径已被
> `tests/test_arm_env.py::test_su_export_path_visible` 固化为回归测试。

## 3. 机制（最小、默认空、可审计）

### 3.1 输入

| 入口 | 写法 | 说明 |
|---|---|---|
| CLI | `--arm-env K=V`（可重复） | 值里可带空格（整个参数加引号） |
| 环境变量 | `OPBENCH_ARM_ENV="K=V K2=V2"` | 空白或逗号分隔；适合 `launch_arms.sh` 透传 |
| 优先级 | `--arm-env` > `OPBENCH_ARM_ENV` | 同名 key 后者覆盖前者，其余合并 |
| 默认 | 两者都不给 | `ARM_ENV == {}` → **不注入任何额外 env**，行为与改动前逐字节一致 |

校验（启动即失败，不静默忽略）：

- 格式必须是 `K=V`，key 只允许 `[A-Za-z_][A-Za-z0-9_]*`；
- **保留 key 拒绝**（7 类，覆盖会静默破坏实验语义，现象还像"模型不行"）：
  `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` / `OPS_GPU`（一臂一卡）、
  `OPBENCH_DEADLINE_TS` / `OPBENCH_BUDGET_S`（预算截止）、
  `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_API_KEY`（鉴权来源，
  由 `ENV_FILE` 专管）、`LD_PRELOAD` / `LD_LIBRARY_PATH` / `PATH`（DTK 登录环境）。

### 3.2 注入路径（两条都要，这是本次修复的核心）

`harness/launch.py::_execute_once()`：

1. **非 su**：`env.update(extra_env)` 后走 `Popen(env=env)`；
   `_load_env()`（ENV_FILE）先合并、额外 env 覆盖它，内部 pin（遥测/预算/绑卡）最后覆盖；
2. **su**：`_arm_env_exports()` 生成 `export K=V ... && ` 拼进子 shell 命令
   （位置在 `_quiet`/`_pin` 之后、被测命令之前）。值经 `shlex.quote`，
   避免空格/`;` 在登录 shell 里被重新解释；
3. **不改 `os.environ`**：额外 env 只进被测子进程，不泄漏到执行器自身、
   别的臂、以及 `_engine_recheck` 等拿 `os.environ` 的复测脚本。

### 3.3 记录（meta.json）

`record["arm_env"]` 与 `record["arm_env_transport"]` 在**所有返回路径**写入
（正常跑完、GPU 锁被占、`--dry-run`）：

```json
{
  "arm_env": {"OPS_V2": "prompt"},
  "arm_env_transport": "su-export"
}
```

- 空也显式记 `{"arm_env": {}, "arm_env_transport": ""}`：「没加」和「加了但为空」在审计时不是一回事。
- `arm_env_transport`：`su-export`（C/A/D 臂真实路径）/ `subprocess-env`（B 臂）/ `""`（未注入）。
- harness stdout 另打一行 `[arm-env] <task>/<arm>: OPS_V2=prompt`（进 launch 日志）。

## 4. 测试

新增 `tests/test_arm_env.py`（18 例，容器内全量跑绿）：

| 组 | 钉住的契约 |
|---|---|
| 解析 | 默认空；`OPBENCH_ARM_ENV` 空白/逗号两种写法；`--arm-env` 覆盖同名；空值；非法 key/缺 `=` 报错 |
| 保留 key | 7 类执行器管辖 key 一律 `ValueError`（不许静默覆盖） |
| 导出 | `_arm_env_exports` 形状 + `shlex.quote`（空格/分号不被 shell 拆开） |
| 不泄漏 | `set_arm_env` 不改 `os.environ`；一次注入后下一次进程看不到 |
| 传输 | 无 su 走 `env=` 可见；**su 真实路径** `/tmp` 下用 printenv 验证 `su-export` 可见（root + opb_c 才跑，否则 skip） |
| CLI | `--arm-env` 生效、非法值 exit 2、`OPBENCH_ARM_ENV` 被 main 读入 |
| 续跑 | `_execute` 每轮都把 `arm_env` 传给 `_execute_once`（不是只第一轮生效）|

验证数字：

- `python3 -m pytest tests/test_arm_env.py -q` → **18 passed / 14 subtests**
- `python3 -m pytest tests -q` → **477 passed, 2 skipped**（基线 459 passed + 18 新增，无回归）

## 5. attempt-67 用法与验收

```bash
# 起跑（单臂 C；如果走 launch_arms.sh 用 OPBENCH_ARM_ENV）
python3 harness/launch.py --task moe-layer-l1-opt --arm C --budget 2400 \
    --arm-env OPS_V2=prompt
```

验收三步：

1. **meta**：`/tmp/opbench-run/arm-C/moe-layer-l1-opt/attempt-N/meta.json`
   里 `arm_env == {"OPS_V2": "prompt"}` 且 `arm_env_transport == "su-export"`；
2. **agent 侧**：会话日志里 agent 执行 `printenv OPS_V2` 应输出 `prompt`
   （或 v2 prompt 段真的出现在它拿到的上下文里）；
3. **行为差分**：`OPS_V2=prompt` 时 `stage_prompt` 的 v2 附加段出现
   （W2 已实现：默认输出逐字节不变，仅显式 `OPS_V2=prompt` 追加）。

## 6. 边界与不做

- **不做按臂过滤**：`--arm-env` 作用于本次调用跑的臂。三臂对照跑 suite 时若给
  该 flag，三臂都会拿到（同条件）；attempt-67 只跑 C 臂，无公平性问题。
- **不做持久化**：不写 `/etc/profile.d`、不改臂用户的 shell 配置、不改 `ENV_FILE`
  （后者由凭证 owner 管，见 `_materialize_env_for_user` 的权限模型）。
- **不支持多值爆炸**：只传简单 `K=V`；结构化配置请走文件（v2 的开关都是单值）。
- **老版本兼容**：不传新参数时，命令、meta 里除新增的 `arm_env` 字段外与原实现一致；
  新增字段只增不改，`collect/score/report` 不消费它。
