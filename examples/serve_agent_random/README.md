# Serve Agent 随机策略示例

这个示例在 CPU 沙箱里运行，用 Python 标准库接收评测端的 HTTP 请求。场景允许 `hold` 且观测中有可控单位时，策略随机选择不发新指令，或对一个随机选中的可控单位发出保持指令。相同请求得到相同选择，方便复测。启动示例无需模型 API Key。

**线上联调和比赛的 `/reset`、`/act` 成功响应只允许 `protocol` 和 `batch` 两个顶层字段。** 无新动作时返回 HTTP 200 和以下 JSON。有动作时，将 `null` 换成当前拍的合法动作对象。

```json
{
  "protocol": "openmd-competition@0.1",
  "batch": null
}
```

即使策略内部调用 Delta 大模型，也请把用量留在服务内部或本地日志中。线上回包带有 `usage`（包括 `null` 或全零用量）或 `debug` 等额外字段都会被拒收。本地 JSONL 评测的 API 组仍须逐拍返回累计 `usage`。

## 旧版如何处理

| 当前情况 | 建议 |
| --- | --- |
| 已通过联调且运行正常 | 无需升级或重新部署。若配置了自动拉取最新版，请先在测试环境验证。 |
| 原版示例设为 `api`，回复中多出 `usage` | 无对局时取消 `OPENMD_RESOURCE_GROUP` 或改为 `cpu`，重启后复测。也可更新示例。 |
| 使用自研服务或已改写策略 | 保留本队策略，只合并下方的 HTTP 回包处理。已只返回两个字段的服务无需改动。 |
| 统计工具依赖旧 HTTP 回包中的 `usage` | 新版 HTTP 动作回复不再提供该字段。升级前请改为读取内部策略结果或本地日志。 |

## 启动和映射端口

解压部署包后，使用 Delta 账号从赛事镜像 `yjb-competition:latest` 创建 CPU 沙箱。把 `serve_agent_random/serve_agent.py` 上传到沙箱，再在脚本所在目录运行。部署包可以独立使用，无需 GitLab 账号。

```sh
python3 -u serve_agent.py
```

默认监听 `0.0.0.0:8700`，可用 `OPENMD_AGENT_HOST` 和 `OPENMD_AGENT_PORT` 调整。新版兼容原有的 `OPENMD_RESOURCE_GROUP`，未设置时默认为 `cpu`，设为 `api` 也能启动。启动日志和 `GET /healthz` 中的 `resource_group` 表示启动配置，两种配置的线上动作回包都只有上述两个字段。

使用 Delta CLI 时，在已登录的终端进入 `serve_agent_random` 的父目录，再执行下面的命令。先把变量改成实际沙箱 ID。

```sh
SANDBOX_ID="填入实际沙箱ID"
delta-cli sandbox upload "$SANDBOX_ID" --source ./serve_agent_random --target /workspace/serve_agent_random
delta-cli sandbox run-bg "$SANDBOX_ID" --command 'cd /workspace/serve_agent_random && python3 -u serve_agent.py' --timeout 3600
delta-cli sandbox expose "$SANDBOX_ID" --port 8700
```

复制端口映射返回的完整 `public_url`，用本队账号在官网发起赛前连通性测试。报告显示「通过」和 60 次有效回复后，可按赛事通知提交该地址用于正式评测。正式评测期间请保持服务和公网映射在线，并确保沙箱和后台命令的运行时长覆盖计划中的对局。

## 替换自己的策略

初始简报决定动作是否可用。替换 `random_batch()` 时，每拍只调用一次策略，返回动作对象或 `None`。例如，已在 `reset` 时初始化的 Hybrid 策略可这样取出动作。

```python
strategy_reply = commander.act(observation)
return strategy_reply["batch"]
```

LLM＋运筹策略的 `GameAgent.act(request)` 需要完整请求（包括 `observation` 和 `last_receipt`），接入时请把当前请求传给策略，同样只取 `strategy_reply["batch"]`。如果直接返回整个策略结果，`respond_to()` 会把它再包进一层 `batch`。

合并到旧版时，在 `Handler.do_POST()` 的请求校验和异常处理之后，用以下代码替换原来的 `self.reply(200, response)`。保留上方已有的 `respond_to(body, kind, resource_group)` 调用。新字典只用于发送，原始策略结果仍可用于内部统计。

```python
if kind in ("reset", "act"):
    response = {
        "protocol": response["protocol"],
        "batch": response["batch"],
    }
self.reply(200, response)
```

请保留通用的 `Handler.reply()` 实现，以免影响 `/healthz`、`/close` 和错误响应。

## 排查 invalid_response

1. 先用 `GET /healthz` 确认服务可达，再检查对外地址上 `/reset` 和 `/act` 的实际 HTTP 状态码和响应正文。仅探活成功或收到 HTTP 200，仍可能出现 60 拍有效回复为 0。
2. 确认两个接口的成功响应都只有 `protocol` 和 `batch`，协议值为 `openmd-competition@0.1`。检查自定义中间件是否又添加了 `usage`、`debug` 等字段。
3. 确认空动作是 JSON 的 `null`，有动作时 `batch` 直接包含当前拍的合法动作，且会话、阵营和拍号与当前请求一致。
4. 用服务日志里的局 ID 和拍号核对官网报告。修复后重新联调，确认 1 次 `/reset` 和 59 次 `/act` 均有效、`/close` 成功，且官网显示「通过」。

每个服务实例适合逐局运行。`/close` 清理本局状态后，服务可以接受下一局。更多细节见[参赛接口说明](https://github.com/yijingbei/demo-of-Yijingbei-Competition-/blob/main/docs/participant-guide.md)。
