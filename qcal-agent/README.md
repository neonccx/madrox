# Madrox

本机启动器默认进入本地lqcs真机入口（启动不采集），使用实际十阶段协议；详见[本地真机配置与操作](docs/LOCAL_LQCS.md)。

2026-10-20：默认IQ验收改为 `lab-working-v1`（平均判别率≥90%、F0/F1各≥80%、SNR≥1.8）。原严格条件仍可对照，连续两批独立IQ和前置阶段要求保留；详见[IQ验收条件](docs/IQ_ACCEPTANCE.md)。

2026-10-16：真机`/run all`使用新的十阶段基础路线：
`s21 → zpa2d → spectroscopy → IQ初测 → piamp → ramsey_df → s21_df → 独立IQ复测 → T1 → Echo T2`。
XEB/power2d可选。路线、参数版本和训练字段见[单比特流程说明](docs/SINGLE_QUBIT_WORKFLOW.md)。
下面涉及模拟器验收门槛的段落描述独立的合成后端，不代表真机的最终验收。

Madrox 是面向超导量子单比特自动校准的本地运行程序，包含：

- 可审计的 Agent 状态机、严格工具协议、预算和回滚；
- 可由物理模拟器切换到注册实验室适配器的采集与分析层；
- S21、Power2D、ZPA2D、能谱、Rabi、Ramsey、T1、Echo、IQraw 和单比特 XEB；
- 内容寻址原始数据、拟合质量门控和留出 IQ shot 验收。

真实量子计算机数据采集、人工标注、数据集划分和 DeepSeek V4.1 Flash
微调代码位于相邻的 `training-deepseek-v4.1-flash/`（5090 上现有目录名为
`training-deepseek-v4.1-Flash/`），不再放在本项目。

## 安全与科研边界

默认运行的是物理启发模拟器，不会连接真实仪器。语言模型只选择注册实验和有界参数，不拟合原始数组、不执行任意 Python/Shell，也不能绕过控制器判定成功。Agent 真机接入通过 `RegisteredHardwareBackend` 显式注册每个采集函数，并要求逐次操作确认；部署时仍须补齐设备通道映射、硬件限幅、斜率限制、急停、独占锁和监督干跑证据。

当前 `qmagent` 的单比特 XEB 是保真度衰减代理实验，不能当作 Google 多比特随机线路采样或真机门保真度证据。IQraw 的名义 |0⟩ 误判比例不能单独推断热布居或有效温度。当前没有实现耦合器、`generate_coupler` 或双比特门；ZPA2D 是单比特 Z/磁通偏置与读出频率二维扫描，不依赖耦合器。

当前可行性与待补证据见 [项目评估](docs/FEASIBILITY_REVIEW.md)。

## 本地运行

```bash
conda env create -f environment.yml -p ./.conda-env
conda activate ./.conda-env
python -m pip install -e . --no-build-isolation
pytest -q
qm-agent run --policy reference --backend physical --output-dir runs/reference-demo
```

这里的 `run` 只做模拟闭环测试。真正的模型训练在相邻训练项目中执行。

## 目录

- `src/qmagent/`：Agent、协议、控制器、物理模拟和报告。
- `tests/`：Agent、测控和 API 协议测试。
- `docs/`：架构、真机接入和评测边界。

## Mac Agent 连接模型服务器

Agent、校准会话、实验后端和报告都在 Mac 本地运行。推荐让服务器以
OpenAI 兼容格式提供模型服务；本地只保存模型名、Base URL 和 API 密钥的
环境变量名：

```bash
export QCAL_MODEL_API_KEY='由模型服务分配的密钥'  # 本地无鉴权服务可省略
qm-agent configure \
  --policy api \
  --model gpt-6-astra \
  --base-url http://127.0.0.1:8000/v1 \
  --api-provider openai \
  --max-new-tokens 8192 \
  --api-key-env QCAL_MODEL_API_KEY
qm-agent shell
```

密钥可通过环境变量设置，也可手动在本机 `config.json` 增加 `"api_key": "你的密钥"`。
文件需要 `chmod 600`，仅当前用户可读写。每个新终端启动 Agent 时自动读取，
无需重复 export；已有环境变量优先于配置文件。密钥不会写入会话、报告或训练数据。
`qm-agent configure` 在同一地址下修改其他设置时保留密钥；改服务地址时不沿用旧密钥。
服务器具体怎样加载 4-bit 基座和
LoRA、怎样启动 vLLM/其他推理服务，属于服务器部署层，不在本地 Agent 内。

`qcal-agent.command` 只启动本地 Agent；不再建立 SSH 模型通道。模型服务部署完成前，
可用 `reference` 模式测试控制器和模拟实验，但它不是语言模型。

模型名和 Base URL 必须替换成服务实际提供的值。校准时请求
`submit_calibration_decision`，只接受一个标准 `tool_calls`；聊天操作使用
`propose_operation`，仍由终端确认执行。普通文字、未知工具、多个决策和截断参数不能执行。

原生 Anthropic 服务配置 `--api-provider anthropic`，Base URL 填 API 根路径
（如 `https://api.anthropic.com/v1`）。适配器把 `tool_use.input` 转为相同决策；
原生 Anthropic 聊天当前采用非流式请求。新模型沿用已有协议时只需要改配置。
OpenAI 请求默认使用 `max_completion_tokens`；服务仅支持旧字段时配置
`--token-limit-parameter max_tokens`。不强制 temperature，避免推理模型拒绝请求。

六字段 JSON Schema、训练工具定义和标签校验统一在 `src/qmagent/training_contract.py`。
参数保留稀疏字典，采用非 strict 工具声明并执行本地严格校验；服务端不保证参数正确。
协议更新后请新建 session；旧 session 的源码哈希不匹配，不能混合恢复。

若代理只支持普通聊天/JSON 而不返回标准 `tool_calls`，显式配置
`--decision-format json`。校准使用 `response_format: json_object`，将
`content` 解析为相同六字段决策并执行相同校验；不会将自然语言猜测为动作。
该模式聊天仅解释，操作通过 `/run`、`/step`、`/goal` 或控制器识别的明确意图执行。
数据集仍保持标准工具调用格式；模型评测需记录使用的 decision_format。

全流程决策同时提供控制器阶段验收条件和测得的参数目标。例如 Power2D
必须使用选定功率处的读出频率，而不是低功率平台频率。模型提出不满足
前置条件或参数边界的动作时，控制器反馈拒绝原因，最多允许三次提案；
修正提案不执行实验、不提交参数，也不绕过验收。三次均失败则明确停止。
拟合不可靠时仍需重测或请求人工复核，不能保证任意模型在预算内完成。

决策 JSON 上限为 256 KiB（按 UTF-8 字节计算），判断说明最多 65,536
个字符；工具调用和 JSON 模式使用相同限制。长说明不会再被原来的
16 KiB/2,000 字符限制拒绝。空响应、非文本、无效 JSON、内容过长及
输出截断分别报告，不将空响应误称为长度错误。模型输出 token 预算是
另一项独立限制；已截断的 JSON 不能靠扩大解析上限恢复。

短暂断连或 HTTP 429/502/503/504 与格式修正共用每次决策最多三次提案预算；
认证错误不自动重试。失败的请求诊断也写入会话日志。若当前会话进入
`policy_error` 或 `invalid_action`，使用 `/retry` 保留参数、观测、阶段和
预算并重新启用规划，再 `/plan` 或确认 `/run all`。`/retry` 本身不请求
模型、不执行实验，也不能重新打开已完成、硬件复核或测量失败的会话。
更新代码后必须新建会话，不自动迁移旧源码/旧模型配置的实验记录。

实际模型名应以服务端提供的标识为准，不将别名当作具体型号。本次网关
检查确认 `gpt-6` 与 `gpt-6-astra` 分别列出；明确 Astra 路由通过原生工具
调用和模拟闭环测试。调查证据、架构边界和限制见
[模型接口调查记录](docs/MODEL_API_AUDIT.md)。

# LQCloud real-device collection

For human-supervised MQ02 acquisition, run `qm-agent cloud` in an environment
with the optional `cloud` dependencies, then `/new MQ02_Q0`. The same target in
the normal terminal's `/new` command enters this explicitly labelled cloud mode.
Raw IQ, per-point job IDs, human reviews and training JSON are archived under
`/Users/neon/bishe/lqcloud/sessions/`. A repository-local launcher is available at
`/Users/neon/bishe/lqcloud/start_agent.py` for the already installed lqcloud env.
See `/Users/neon/bishe/lqcloud/WORKFLOW.md` for units, budgets, recovery and the
physical validation status. This is a manual-label acquisition path; the model
does not choose human labels and a human finish is not a hardware fidelity claim.
