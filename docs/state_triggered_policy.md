# 状态触发策略改造计划（state-triggered policy）

> 分支：`state-triggered-policy`，基于 `master@fe71594`（Freeze Nr3D paper ablation protocol and reuse main-run predictions）
> 工作树：`/Users/luocl/Desktop/EviGround-stp`（独立 worktree，原工作区 `codex/reproduce-seeground-scanrefer` 及其未提交修改不受影响）
> 回滚：`git worktree remove /Users/luocl/Desktop/EviGround-stp`（分支保留）

下文的 E2 指关闭退火的对照组。冻结的 Nr3D runner 将该组编号为 `E4`，其中 `E2` 指关闭测量。runner 沿用冻结编号。

## 1. 目标、非目标与硬约束

**目标**：用“证据状态触发”替代线性 λ_t，回答审稿人“权重只写在提示词里、无法证明影响动作”的质疑。

**非目标**：不改 DAG/Monitor 语义，不改 inspect/measure 工具，不改渲染管线，不改解析器。

**硬约束（E2 可复用的前提）**：

1. E2（`EVIGROUND_POLICY_ANNEALING_ENABLED=0`）的 **system prompt、user state、action schema、可用动作集**必须与 master 逐字节一致；
2. 任何新逻辑只能出现在 `if mode == "state":` 分支内，不得改动 `if annealing:` 与 `if paper and not annealing:` 的现有行；
3. 所有新增函数参数默认值必须是 `None`/`False`，不改变现有调用点的行为；
4. 新增 trace 字段可以（trace 不进 prompt）。只有 `state` 模式可以在发送给模型的状态中加入策略字段。

## 2. 兼容层：三模式开关

`src/eviground/grounding/settings.py`：

```python
def policy_mode():
    raw = os.getenv("EVIGROUND_POLICY_MODE", "").strip().lower()
    if raw in ("", "auto"):
        return "linear" if policy_annealing_enabled() else "off"
    if raw not in ("off", "linear", "state"):
        raise ValueError("EVIGROUND_POLICY_MODE must be off, linear or state")
    return raw
```

| 模式 | 对应配置 | 代码路径 |
|---|---|---|
| `off` | E2 | 与 master 完全一致（不 import state_policy） |
| `linear` | E0 | 现有 `annealing.py`，一行不改 |
| `state` | ST（新） | 新模块 |

`EVIGROUND_POLICY_ANNEALING_ENABLED` 保留，作为 `linear` 的别名（`auto` 时映射），现有脚本无需修改。

## 3. 新模块：`src/eviground/grounding/state_policy.py`

### 3.1 状态特征

| 特征 | 来源 |
|---|---|
| `progress = step/(T-1)` | 现有 `step`、`decision_limit` |
| `n_active` | `state["active_target_ids"]`（monitor.context） |
| `n_ready` / `n_pending` | `state["ready_node_ids"]`、`task_dag.nodes` |
| `coverage` | completed nodes / total nodes |
| `conflict` | `discarded_exclusions` 非空，或上轮 `monitor.history[-1]` 有重开/恢复 |
| `stagnant` | 复用现有 `stagnant` 计数器（`EVIGROUND_STAGNATION_ROUNDS`，默认 3） |
| `remaining_tools` | 现有 `remaining_tools` |
| `repeated` | 现有 `action_no_repeat` 的重复签名集合非空 |
| `top1_inspected` | `required_inspections` 与 `inspected` 的差集为空 |

> v1 不做“分数 margin”（当前 state 里没有统一的候选支持度）；用 `n_active` 与 `n_ready` 代理，v2 再引入条件满足数之差。

### 3.2 触发规则（按优先级）

| 优先级 | 条件 | 模式 `mode` | 动作约束 |
|---|---|---|---|
| 1 | `conflict` | `REVISE` | 允许重开节点、恢复候选、重核依赖条件；允许 `finish` |
| 2 | `n_active == 1 and coverage == 1 and top1_inspected` | `FINISH` | 仅 `finish` |
| 3 | `n_active <= 2 or n_ready > 0` | `VERIFY` | 取证限于 active 目标、未决条件及其依赖的相关对象；可提交 `finish` 交由现有 Monitor 核验 |
| 4 | `n_active > 2 and coverage < γ` | `EXPLORE` | 全开 |
| 5 | `stagnant >= k or remaining_tools == 0` | `FINALIZE` | 仅 `finish`，返回 null 允许 |

默认：`VERIFY`（不确定时偏向核验）。

每轮仍受现有预算和停滞守卫约束。守卫触发时，schema 和运行时只接受 `finish`，即使本轮命中更高优先级的状态规则。

阈值：`γ = EVIGROUND_STATE_COVERAGE`（默认 0.6）、`k = EVIGROUND_STAGNATION_ROUNDS`（现有，3）；`T` 仍由 `EVIGROUND_MAX_DECISION_ROUNDS` 控制（现有，19）。

### 3.3 接口

```python
MODES = ("REVISE", "FINISH", "VERIFY", "EXPLORE", "FINALIZE")

def features(state, monitor, step, decision_limit, remaining_tools, stagnant): ...
def choose(f): ...                    # 返回 (mode, trigger_name)
def guidance(mode): ...               # 替换 λ 的一段文字
def allowed_actions(mode, available): ...
def allowed_focus_ids(mode, state): ...  # VERIFY 用；其他返回 None
```

## 4. 主循环改动（`src/eviground/grounding/react.py`）

锚点：`annealing = policy_annealing_enabled()`（~L755）。

```python
mode = policy_mode()
annealing = mode == "linear"
state_policy = mode == "state"
trace["policy_mode"] = mode
trace["state_policy_history"] = []
```

`if annealing:` 块**保持原样**，在其后新增：

```python
elif state_policy:
    feats = state_policy_features(state, monitor, step, decision_limit,
                                  remaining_tools, stagnant if paper else 0)
    mode_name, trigger = state_policy_choose(feats)
    trace["state_policy_history"].append(
        {"step": step, "mode": mode_name, "trigger": trigger, **feats})
    state["state_policy"] = {"mode": mode_name, "trigger": trigger}   # 仅该分支
    round_instructions += state_policy_guidance(mode_name)
    if mode_name in ("FINISH", "FINALIZE"):
        finish_only = True
    allowed_here = state_policy_allowed(mode_name, available)
```

`finish_only` 的现有处理（`action_schema["properties"]["action"] = enum("finish")`）保持不变，state 模式只是更早把它置真。

`action_schema` 限制：复用 `constrained_action_schema(action_schema, allowed_here if state_policy else available, ...)`；新增可选参数 `allowed_focus_ids=None`，仅 state 模式传入，默认不改变任何现有调用。

> 关键：`state["state_policy"]` 只在 state 分支写入；`off`/`linear` 的 `model_state` 与 master 完全一致。

## 5. 日志（不进 prompt）

`trace` 新增：

- `policy_mode`、`state_policy_history`（step/mode/trigger/features）；
- `blocked_requests`（已返回且被 state 掩码拒绝的动作，包括越界的 `focus_ids` 和测量 `frame` 对象）；
- `mode_counts`（各模式出现次数）。

这些字段只写 trace，不写 `state`/`model_state`。

## 6. E2 可复用验证（三道门）

**Gate A — 结构**：`git diff master -- src/eviground/grounding/react.py` 人工审查，确认共享行未改，只新增 `elif state_policy:` 分支。

**Gate B — 请求指纹**：取 5 条查询，用 E2 配置分别跑 master 与新分支，比较每次 `react_decision` 的 `round_instructions` + `model_state` JSON + `action_schema` 的 SHA256，必须完全相同。

**Gate C — 结果一致**：20 条查询、温度 0，比较 `predictions.json`，逐条相同。

三道门通过 → E2 的 1,500 条结果可复用，论文注明 “same code version, constant-guidance configuration”。任何一道失败 → E2 必须重跑。

## 7. 脚本与配置

`scripts/run_nr3d_paper_ablation.py` 的 `CONDITIONS` 增加 `ST`，用 `--condition ST` 单独选择。新增组合使用新的研究目录，以保留原实验冻结的文件。

```python
"ST": {"name": "state-triggered policy", "annealing": False, "monitor": True,
       "inspect": True, "measure": True, "top_k": 5, "guard": True,
       "policy_mode": "state"},
```

`env.update` 中增加 `"EVIGROUND_POLICY_MODE": variant.get("policy_mode", "auto")`；现有 E0–E3 的 `annealing` 字段不变，`auto` 会映射为 `linear`/`off`。

`scripts/run_state_policy_smoke.py` 抽取相同的 20 条查询，运行 `fe71594` 关闭退火、当前关闭退火、当前线性退火和 ST，输出每轮请求指纹及 `gate_report.json`。输出目录可用 `--prepare-only` 先检查数据和配置，不调用模型。实际推理读取 `EVIGROUND_API_KEY`，未设置时交互输入。

```bash
python scripts/run_state_policy_smoke.py --scenes "$SCENES" --predictions "$EXPORT" \
  --output "$SMOKE_OUTPUT" --model "$MODEL" --base-url "$BASE_URL" --prepare-only
```

## 8. 实验矩阵与判定

| 阶段 | 配置 | 规模 | 目的 |
|---|---|---|---|
| Smoke | ST / E0 / E2 | 20 | 跑通、Gate B/C |
| 主对照 | E2（复用）/ E0（重跑）/ ST | 1,500 | 策略对比 |
| 分析 | ST | 1,500 | mode 分布、首次 finish 轮次、掩码拒绝率 |
| 全量 | ST | 7,805（+ScanRefer） | 仅当 ST ≥ E0 + 2pp |

指标：Accuracy、Easy/Hard/Dep/Indep、平均轮数、工具调用、token、弃答率、`blocked_requests`。

判定：ST 比 E0 高 **≥2pp** 才投入全量重跑；否则把 ST 作为分析章节，主方法保留线性退火（62.18 不变）。

## 9. 提交计划（小步）

1. `settings.py` + `state_policy.py`（纯新增，无调用）+ 单元测试；
2. `react.py` 接线（新增分支，不改共享行）；
3. `constrained_action_schema` 增加 `allowed_focus_ids=None`；
4. 测试：`tests/test_state_policy.py`、`tests/test_e2_prompt_fingerprint.py`；
5. 脚本与文档；
6. Gate A/B/C 通过后合并到 `dev`。

## 10. 风险

- **阈值过拟合**：γ、k 在 dev 的 300 条上标定后冻结，不碰 1,500 评测集；
- **掩码过严**：`REVISE/VERIFY` 可能误禁必要动作 → 记录 `blocked_requests`，必要时回退为 `finish`/null；
- **E2 路径污染**：Gate A/B 必须过，否则复用不成立；
- **与 TAB 的区分**：TAB 的 Dynamic Adjustment 由**工具失败**触发、作用于执行层；本策略由**证据状态**触发、作用于决策层（重开任务、恢复候选、改选目标），论文中按此表述。
