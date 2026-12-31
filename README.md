# Yijingbei Competition 选手示例

这是一个可独立运行的竞赛示例仓库，包含十二个拦截交战仿真场景、OpenMDBench 引擎、参赛程序接口、规则与 Hybrid 参考方法，以及离线可视化回放。选手可以先看对局，再在同一场景下运行基线，最后通过同一接口接入自己的程序。

每局由选手程序控制红方，蓝方使用场景自带的对手策略。评测器逐 tick 向选手程序发送授权观测和上步回执，接收动作，再交由引擎推进世界、判定任务并计分。

- [看六场规则基线回放](visualization/demo-replay.html) · [看六场 Hybrid 回放](visualization/hybrid-replay.html)
- [安装和运行](#安装和运行) · [仓库结构](#仓库结构) · [选手接口](docs/participant-guide.md) · [Delta 使用指南](docs/delta-llm-api.md)

## 示例场景

本轮新增 **IE-06 真假威胁与诱导攻击**、**IE-10 双轴钳形夹击** 和 **IE-16 海雾中的持续识别与防护**。可直接使用[运行示例](#安装和运行)中的命令试跑。

- **IE-06** 需要区分武装佯攻和主攻。
- **IE-10** 的任务简报标题为“远海扇形夹击（4架无人机、4艘无人船）”。运行时使用 `IE-10-DUAL-AXIS-PINCER`。原有的 `IE-S10-TWO-AXIS` 是另一道题。
- **IE-16** 需要在海雾中持续跟踪并判断接触目标。场景在第 600 秒起雾，第 1100 秒恢复晴朗。

| 场景 ID | 场景 | 规则基线 | Hybrid |
| --- | --- | --- | --- |
| [`IE-01-SINGLE-TARGET`][ie01] | 双向协同拦截 | 支持 | 支持 |
| [`IE-02-DUAL-THREAT`][ie02] | 双威胁防御 | 支持 | 支持 |
| [`IE-03-SURFACE-RAID`][ie03] | 水面突袭 | 支持 | 支持 |
| [`IE-05-MULTI-AXIS`][ie05] | 多方向接近 | 支持 | 支持 |
| [`IE-06-DECOY-MIXED`][ie06] | 真假威胁与诱导攻击 | 支持 | 支持 |
| [`IE-10-DUAL-AXIS-PINCER`][ie10] | 双轴钳形夹击 | 支持 | 支持 |
| [`IE-13-DEEP-STRIKE`][ie13] | 纵深双目标突击 | 支持 | 支持 |
| [`IE-S1-FEINT`][s1] | 声东击西 | 支持 | 支持 |
| [`IE-S2-LURE`][s2] | 调虎离山 | 支持 | 支持 |
| [`IE-S10-TWO-AXIS`][s10] | 双轴同时施压 | 支持 | 支持 |
| [`IE-15-BUOY-IDENTIFICATION`][ie15] | 浮标阵中的水面威胁识别 | 专用轨迹判断 | 共用 Hybrid · DeepSeek |
| [`IE-16-FOG-REIDENTIFICATION`][ie16] | 海雾中的持续识别与防护 | 专用轨迹判断 | 共用 Hybrid |

[ie01]: scenarios/ie/ie-01-single-target/public_brief.json
[ie02]: scenarios/ie/ie-02-dual-threat/public_brief.json
[ie03]: scenarios/ie/ie-03-surface-raid/public_brief.json
[ie05]: scenarios/ie/ie-05-multi-axis/public_brief.json
[ie06]: scenarios/ie/ie-06-decoy-mixed/public_brief.json
[ie10]: scenarios/ie/ie-10-dual-axis-pincer/public_brief.json
[ie13]: scenarios/ie/ie-13-deep-strike/public_brief.json
[s1]: scenarios/ie/ie-s1-feint/public_brief.json
[s2]: scenarios/ie/ie-s2-lure/public_brief.json
[s10]: scenarios/ie/ie-s10-two-axis/public_brief.json
[ie15]: scenarios/ie/ie-15-buoy-identification/public_brief.json
[ie16]: scenarios/ie/ie-16-fog-reidentification/public_brief.json

点击场景 ID 可读任务简报，查看保护目标、己方装备、公开波次和任务规则。CLI 接受的完整场景 ID 以 [场景清单](scenarios/suite.json) 为准。

## 已有方法

### 规则基线

十二个场景均支持下列五种模式。IE-15 和 IE-16 共用轨迹判断分支，其余十个场景使用常规拦截分支。[基线入口](omd_competition/agent.py) · [常规规划器](omd_competition/intercept_planner.py) · [轨迹判断策略](omd_competition/buoy_baselines.py)

| 模式 | 常规拦截 | IE-15 和 IE-16 轨迹判断 |
| --- | --- | --- |
| `idle` | 不主动发出动作，作为对照 | 不主动巡查或交战 |
| `naive` | 按简单接触优先级行动，结合基础避碰规则 | 优先就近处理观察到的接触 |
| `coordinated` | 对编队分配接触，采用协调距离和航向规则 | 优先选择有接近风险且尝试较少的轨迹，采用固定重试间隔 |
| `greedy` | 使用空域规划器处理当前观测 | 优先处理满足最短轨迹要求的近距离接触 |
| `adaptive` | 结合接触更新、区域巡查、公开波次与余量做动态分配 | 根据接近速度和到达保护目标的时间估计排序，并根据回执和预计在途时间更新决策 |

`run.py evaluate` 默认使用 `coordinated`。仓库里的规则回放录制使用 `adaptive`。

### Hybrid 基线

十二个场景共用同一套 Hybrid 提示词、规划指令、`adaptive` 执行器和回退机制。模型每 30 tick 规划一次，执行器每 tick 生成动作。回放合集中的 IE01、IE05、IE13、S2 和 S10 实录使用 **Qwen3.8-27B**，IE15 实录通过 Delta Router 使用 **DeepSeek-V4-Flash**。模型请求使用 OpenAI 兼容的 Chat Completions 接口，调用证据写到本地结果目录。[运行入口](run_hybrid.py) · [常规配置](configs/hybrid.example.json) · [IE15 配置](configs/hybrid.ie15.deepseek.example.json) · [使用说明](docs/hybrid-baseline.md)

### LLM＋运筹策略

提供独立的 LLM＋运筹执行方法：LLM生成单位任务与交战约束，数学优化器逐tick计算分配和动作。包含输出校验、临时故障续行和整局调用预算控制，不使用规则基线作为动作回退。[运行入口](run_llm_or.py) · [示例配置](configs/llm-or.example.json) · [方法与运行说明](docs/llm-or-strategy.md)

### 自定义参赛程序

本地评测用 UTF-8 JSONL 处理 `reset`、`act`、`close`。本地 API 组仍须随每次动作回复提供累计 `usage`。可先用最小程序验证接口，再参考 IE-15 和 IE-16 的轨迹判断程序替换决策逻辑。[选手接口](docs/participant-guide.md) · [最小程序](examples/minimal_agent.py) · [IE-15 参考程序](examples/buoy_identify_reference.py) · [IE-16 参考程序](examples/fog_identify_reference.py)

### HTTP 随机策略示例

**线上联调和比赛时，`/reset`、`/act` 的 HTTP 200 响应只能包含 `protocol` 和 `batch` 两个顶层字段。** 即使策略调用 Delta 大模型，也不要附带 `usage` 或 `debug`。没有新动作时返回 `{"protocol":"openmd-competition@0.1","batch":null}`。

已通过联调且服务运行正常的队伍无需升级或重新部署。旧版出现 `invalid_response` 时，请先[检查实际回包及启动配置](examples/serve_agent_random/README.md#排查-invalid_response)。本地 JSONL 的用量统计和校验保持不变。

示例用 Python 标准库提供 `/healthz`、`/reset`、`/act` 和 `/close`，可在 CPU 沙箱运行，无需模型 API Key。当场景允许 `hold` 且观测中有可控单位时，示例在不发新指令和让一个可控单位保持之间随机选择。相同请求会得到相同选择。

在仓库根目录运行以下命令启动服务。

```sh
python3 -u examples/serve_agent_random/serve_agent.py
```

服务默认监听 `0.0.0.0:8700`。在 Delta 创建 CPU 沙箱后，上传 `examples/serve_agent_random/` 并启动脚本，映射端口 `8700`，再用返回的 `public_url` 在赛事官网发起连通性测试。上传命令、端口映射和替换策略的步骤见[完整部署说明](examples/serve_agent_random/README.md)。

## 仓库结构

```text
.
├── run.py                       # 查看场景、评测规则基线或参赛程序
├── run_hybrid.py                # 运行 LLM + adaptive 基线
├── run_llm_or.py                # 运行 LLM + 运筹策略
├── replay.py                    # 把本地结果导出为离线回放
├── check_environment.py         # 检查解释器和依赖
├── requirements-lock.txt        # 固定的 CPU 运行依赖
├── configs/                     # Hybrid 模型服务示例配置
├── scenarios/
│   ├── suite.json               # 场景 ID、目录和资产目录的索引
│   ├── ie/                      # 十二个场景包
│   └── catalog/                 # 这些场景使用的平台、地图和其他资源
├── omd_competition/             # 策略、评测、选手协议和引擎接入
├── engine/
│   ├── source_codes/            # OpenMDBench 引擎及动力学依赖
│   └── patches/                 # 随包引擎补丁及其来源记录
├── plugins/html_replay/         # 逐帧记录、离线导出与播放器源码
├── visualization/               # 规则和 Hybrid 的现成回放
├── examples/                    # 最小 Agent、HTTP 服务、提交清单和轨迹判断参考程序
└── docs/                        # 选手接口和 Hybrid 运行说明
```

每个场景目录包含三个入口文件。读题先看 `public_brief.json`，查引擎参数看 `scenario.yaml`，查对手行为看 `opponent.json`。

| 要找什么 | 从这里进入 |
| --- | --- |
| 场景加载、对局运行和评分结果 | [runtime.py](omd_competition/runtime.py) · [evaluate.py](omd_competition/evaluate.py) |
| 自己的程序如何读观测与交动作 | [participant_brief.py](omd_competition/participant_brief.py) · [transport.py](omd_competition/transport.py) |
| 写规则基线或理解轨迹判断 | [agent.py](omd_competition/agent.py) · [intercept_planner.py](omd_competition/intercept_planner.py) · [buoy_baselines.py](omd_competition/buoy_baselines.py) |
| 查看 Hybrid 的规划与请求 | [hybrid_agent.py](omd_competition/hybrid_agent.py) · [hybrid_llm_client.py](omd_competition/hybrid_llm_client.py) |
| 定位回放记录和网页展示 | [回放插件](plugins/html_replay/README.md) · [player.js](plugins/html_replay/player.js) |

更多模块的职责和调用关系见 [代码导航](omd_competition/README.md)。

## 安装和运行

云端比赛镜像与模型 API 的使用方法见 [Delta 使用指南](docs/delta-llm-api.md)。

推荐 Python 3.11，仿真和规则基线可在 CPU 上运行。克隆或下载仓库后，在仓库根目录执行：

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe check_environment.py
.venv\Scripts\python.exe run.py suite
```

Linux 可用 `python3.11 -m venv .venv` 创建环境，后续命令换成 `.venv/bin/python`。

以下三条命令分别运行本轮新增的三个场景。任选一条即可运行规则基线并生成离线回放。

```powershell
.venv\Scripts\python.exe run.py evaluate --scenario IE-06-DECOY-MIXED --mode adaptive --seed 2026102302 --output local-results/ie06-rule --replay-format html
.venv\Scripts\python.exe run.py evaluate --scenario IE-10-DUAL-AXIS-PINCER --mode adaptive --seed 2026102302 --output local-results/ie10-rule --replay-format html
.venv\Scripts\python.exe run.py evaluate --scenario IE-16-FOG-REIDENTIFICATION --mode adaptive --seed 2026111201 --output local-results/ie16-rule --replay-format html
```

启动模型服务并核对配置后，可用同一种子运行 IE-06 的 Hybrid 基线。

```powershell
.venv\Scripts\python.exe run_hybrid.py --config configs/hybrid.example.json --scenario IE-06-DECOY-MIXED --seed 2026102302 --output local-results/ie06-hybrid --replay-format html
```

要切换场景，请将 `--scenario` 改为表中的完整场景 ID，并为每次实验指定新的 `--output` 路径。对比不同方法时请保持场景和 `--seed` 一致。

`result.json` 中的 `status` 是运行状态，`task_success` 是任务是否成功，`utility` 是得分。`replay.html` 可以直接离线打开。

## 看回放

下面两份回放合集各收录六个场景。IE-02、IE-03、IE-06、IE-10、IE-16 和 IE-S1 的回放需在本地生成。按上面的命令运行相应场景后，打开输出目录中的 `replay.html`。

从 GitHub 下载 HTML 原文件，在 Chrome 或 Edge 里打开，从下拉菜单切换场景。播放器使用内嵌录制数据，观看时无需启动仿真或模型服务。

| 回放入口 | 收录范围 | 录制来源 |
| --- | --- | --- |
| [规则基线](visualization/demo-replay.html) | 六场 | IE01、IE05、IE13 为原有能耗版实录，种子 `2026102302`。S2、S10 为历史实录，种子 `2026102801`。IE15 录于无人机能耗对齐之前，种子 `2026111201`。 |
| [Hybrid 基线](visualization/hybrid-replay.html) | 六场 | IE01、IE05、IE13 的种子为 `2026102302`，有模型调用核验记录。S2、S10 的种子为 `2026102801`，模型来自原回放策略声明。IE15 为共用 Hybrid 方法的 DeepSeek-V4-Flash 实跑，种子为 `2026111201`。 |

两份合集都保留各局录制时的运行时摘要。用当前配置重新实验后，可以通过[回放插件](plugins/html_replay/README.md)把本地结果导出到新的 HTML：

```powershell
.venv\Scripts\python.exe replay.py local-results/ie06-rule local-results/ie06-hybrid -o local-results/ie06-comparison.html
```
