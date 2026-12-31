# 选手接口

十二个示例都使用 `interception` 赛道。参赛程序控制红方，蓝方按本题对手配置运行。读取 `observation.observer_faction_id` 和 `observation.controlled_entity_ids` 确认当前请求授予的控制范围。

## 线上 HTTP 联调与比赛

评测端先用 `GET /healthz` 探活，再用 `POST /reset` 取得首拍动作，后续每拍发送 `POST /act`。收到 `POST /close` 后，示例会清理本局状态并等待下一局。

**`/reset` 和 `/act` 成功时返回 HTTP 200，JSON 顶层只能有 `protocol` 和 `batch`。** 没有新动作时返回以下内容。

```json
{
  "protocol": "openmd-competition@0.1",
  "batch": null
}
```

有动作时，将 `null` 换成当前拍的合法动作对象。即使内部调用 Delta 大模型，或 `/healthz` 显示启动配置为 `api`，线上动作回复也只发这两个字段。附加 `usage`（包括 `null` 或全零用量）、`debug` 等字段会导致 `invalid_response`。详见 [HTTP 示例与排查步骤](../examples/serve_agent_random/README.md)。

## 本地 JSONL 评测

本地运行 `run.py evaluate` 时，参赛程序通过 UTF-8 JSONL 通信。每次从 stdin 读一行请求，向 stdout 写一行回复并立即刷新。调试信息写 stderr。

| 请求 | 处理 |
| --- | --- |
| `reset` | 读取 `public_brief`、`observation` 与 `last_receipt`，初始化状态并返回首步动作。 |
| `act` | 根据当前 `observation` 和上步 `last_receipt` 返回本步动作。 |
| `close` | 退出程序。 |

本地 CPU 组的动作回复只包含 `protocol` 和 `batch`。本地 API 组（提交清单中 `resource_group=api`）的每次 `reset`、`act` 回复还必须包含累计 `usage`，其中 `calls`、`input_tokens`、`output_tokens` 和 `cost_usd` 均不得回退。即使没有新动作，也要保留累计用量。具体校验见 [transport.py](../omd_competition/transport.py)。

## 动作与观测

两种接口都用 `batch: null` 表示本步没有新动作。指令的会话身份、阵营、控制器和观察 tick 应来自当前请求，可参考 [navigation_batch](../omd_competition/agent.py) 的构造。开局的 `public_brief` 提供选手有权限读取的任务、己方装备、地图、能量与计分信息。规则基线使用这些请求的数据做决策。

## 本地提交示例

```text
python examples/create_submission.py
python run.py evaluate --scenario IE-01-SINGLE-TARGET --submission examples/submission.json --output local-results/ie01-submission
```

生成的 `submission.json` 声明了 `team_id`、`track`、`resource_group`、`protocol`、`entrypoint` 与 `artifacts`。`entrypoint` 是可执行命令的参数数组，`artifacts` 以相对于清单目录的文件名为键、SHA-256 为值。更新程序后同步更新摘要。

[minimal_agent.py](../examples/minimal_agent.py) 演示空动作响应。[IE-15 参考程序](../examples/buoy_identify_reference.py) 和 [IE-16 参考程序](../examples/fog_identify_reference.py) 共用[轨迹判断程序](../examples/autonomous_surface_reference.py)，演示如何把规则基线接到同一个 JSONL 接口。动作结构见 [引擎接口类型](../engine/source_codes/openmdbench/schemas/interface_v2.py)。
