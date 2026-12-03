# Madrox

Madrox 是用于超导量子比特校准的本地工具。浏览器界面提供对话、比特选择、实验执行和结果查看。首次使用可以在 SIM-5 模拟芯片上运行 S21 和量子线路。

## 下载运行

1. 从 [Releases](../../releases) 下载 `madrox-v0.1.0.zip`，解压到可写目录。
2. 安装 Conda。macOS 下双击 `start-madrox.command`，也可以在解压目录运行 `bash start-madrox.command`。
3. 首次启动会在项目内创建独立的 Python 3.12 Conda 环境并安装依赖，随后打开 [Madrox](http://127.0.0.1:8769/)。后续启动复用已有环境。
4. 在芯片图选 `q0`，点击 `s21`，再发送生成的指令。也可以打开「量子线路」运行 H 门模板。

如果 8769 端口已被占用，可运行 `bash start-madrox.command --port 8771`。按 Ctrl+C 退出服务。

## 配置模型

已有 OpenAI 兼容推理服务时，用服务提供的模型 ID、Base URL 和 API Key 替换下面的示例。在 macOS 默认的 zsh 终端中：

```zsh
read -rs 'QCAL_MODEL_API_KEY?模型 API Key：'
echo
export QCAL_MODEL_API_KEY

bash start-madrox.command configure \
  --policy api --api-provider openai \
  --model '模型 ID' --base-url 'https://你的服务/v1' \
  --api-key-env QCAL_MODEL_API_KEY

bash start-madrox.command
```

思考强度由模型服务决定，可在 Madrox 输入区选择档位。无模型时仍可通过明确指令运行支持的模拟实验。

## 源码与真机接入

- `qcal-agent/` 负责决策、工作流、终端和本地网页服务。
- `qcal-control/` 提供实验接口、测控、线路校验与分析。
- `qcal-web/frontend/` 存放浏览器界面。
- `configs/` 提供模拟拓扑和 LQCS 配置模板。

需要终端时运行 `bash start-madrox.command --cli`。该入口会尝试探测当前 LQCS 样品，探测失败时使用模拟器。实验室应提供对应的测控 SDK、样品和采集参数配置。参见 [LQCS 接入](qcal-agent/docs/LOCAL_LQCS.md#换样品时的启动检测)。仓库仅包含示例配置。模型权重由独立的推理服务加载。
