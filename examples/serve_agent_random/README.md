# Serve Agent 随机策略示例

这个示例在 CPU 沙箱里运行，用 Python 标准库接收评测端的 HTTP 请求。场景允许 `hold` 且观测中有可控单位时，策略随机选择不发新指令，或对一个随机选中的可控单位发出保持指令。相同请求得到相同选择，方便复测。启动示例无需模型 API Key。

## 启动和映射端口

解压部署包后，使用 Delta 账号从赛事镜像 `yjb-competition:latest` 创建 CPU 沙箱。把 `serve_agent_random/serve_agent.py` 上传到沙箱，再在脚本所在目录运行。部署包可以独立使用，无需 GitLab 账号。

```sh
python3 -u serve_agent.py
```

默认监听 `0.0.0.0:8700`。使用 Delta CLI 时，在已登录的终端进入 `serve_agent_random` 的父目录，再执行下面的命令。先把变量改成实际沙箱 ID。

```sh
SANDBOX_ID="填入实际沙箱ID"
delta-cli sandbox upload "$SANDBOX_ID" --source ./serve_agent_random --target /workspace/serve_agent_random
delta-cli sandbox run-bg "$SANDBOX_ID" --command 'cd /workspace/serve_agent_random && python3 -u serve_agent.py' --timeout 3600
delta-cli sandbox expose "$SANDBOX_ID" --port 8700
```

复制端口映射返回的完整 `public_url`，用本队账号在官网发起赛前连通性测试。报告显示「通过」和 60 次有效回复后，可按赛事通知提交该地址用于正式评测。正式评测期间请保持服务和公网映射在线，并确保沙箱和后台命令的运行时长覆盖计划中的对局。

## 替换自己的策略

服务实现 `/healthz`、`/reset`、`/act` 和 `/close`。初始简报决定动作是否可用，每拍动作只依赖该拍的授权观测。默认配置用在 CPU 组。替换 `random_batch()` 即可保留 HTTP 服务和日志，接入自己的策略。

每个服务实例适合逐局运行。结束后可接受下一局。日志包含局 ID、拍号和动作类型，可与评测报告核对。接口格式见[参赛接口说明](https://github.com/yijingbei/demo-of-Yijingbei-Competition-/blob/main/docs/participant-guide.md)。
