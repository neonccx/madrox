# 本地 lqcs 真机 Agent

双击 `D:\aaa\bishe\qcal-agent\start-agent.cmd`，默认进入 **Madrox**。启动只显示当前会话，不采集；`/run`、`/auto`是明确的真实仪器执行命令。原模拟终端可用 `start-agent.ps1 -Mode shell`，模拟闭环可用 `-Mode simulation`，不会伪装为本地真机。

当前固定目标为N36C10/q1_1，样品路径沿用已确认20261019_LQ。配置在 `D:\aaa\bishe\local_agent.json`，测控授权范围在 `lab_config.json`。所有新增代码仍位于aaa目录；D:/lq和已安装厂商驱动不修改。

## 查看和开始

```text
/status
/new
/plan s21
/run s21
```

本轮旧会话已结束，需`/new`才能重新开展完整校准。新会话复制旧快照及已接受参数作为种子，但所有阶段重新测量，不将旧结果当作新验收。优先使用缓存接线与参数，不在每个实验前反复读取Registry。`/plan`只构造计划；实际提交保持逐点NPZ、坐标、哈希、进度、任务标识、图和分析，任务异常不自动重发。

## 模型与人工决策

```text
/key
/model
/accept-model
```

`/key`隐藏输入密钥，只保存进程环境。模型地址和名称复用置顶配置项目的 `.qcal-home/config.json`；以后换微调模型时修改这里的model/base_url，服务需要支持OpenAI兼容chat/completions工具调用。

`/model`只生成提案，不执行下一实验或写参数。`/accept-model`检查原始数据和路线哈希、防止旧提案误用，然后采用六字段决策。模型结果记为model并保存到`dataset_model`；不会自动进入人工训练目录。人工可将六字段标签保存为文件后用`/review 路径`提交，写入`dateset`。物理协议允许s21_df、实际频率/幅度及真实扫描字段，不经过模拟器controller_action或模拟参数范围。

需要模型连续驱动时，可用 `/auto 1` 等有界命令。它先检查模型配置和密钥，再允许采集；每次采集后分析、给模型上下文、验证提案、提交带来源的决策。最多30次实验、单工具8次、每实验250点，每点1000shots；预算耗尽、待恢复任务、模型失败或无效提案均停止，不静默回退模拟器。`/auto N`最多执行N次，有待标注实验时会先处理它。

## 本地范围

读出频率7.09～7.12GHz、驱动频率4.7～5.4GHz，配置默认范围覆盖本轮已有设置；这些是当前实验入口限制，不是板卡通用规格。ReadIn.zpa允许±1.5平台幅度，不是持续bias_z，也不是伏特。π/π/2扫描幅度上限1.8。T1/Ramsey/Echo延迟≤90μs，未验证的长延迟分块不启用。XEB、power2d没有验证过的本地执行映射，明确拒绝。

空扫描JSON使用已配置默认值：宽能谱4.7～5.4GHz、ZPA10×21点、Ramsey0～3μs四相位41延迟、双态读出101频率、T1 0～80μs161延迟、Echo0～20μs161延迟。用户或模型给出的扫描字段覆盖对应默认项。计划在实际提交前完整检查。

更新仅应用到后续请求的本地参数副本，不写共享Registry。模型频率修正不得绕过Ramsey符号核对。FINISH仅代表已覆盖本轮路线，保存的calibration_verified仍为false；不等于独立物理门质量验收。IQ使用lab-working-v1，旧报告继续保留原有thresholds。

## 自检（不采集）

```powershell
cd D:\aaa\bishe\qcal-agent
.\start-agent.ps1 -Mode local-doctor
..\.venv\Scripts\python.exe -X utf8 -m qmagent local --doctor --connect --compile-check
```

第一条检查配置和当前会话。第二条只读连接既有Ray服务，核对DataVault、Hardware Manager、Uwave Server、LQ Board Server及运行锁，并编译默认实验的代表点；不提交仪器任务，不查询新的样品Registry。

数据路径：`D:/aaa/bishe/data/<session>`为实验归档；人工训练交付由export_completed_session.py写入独立`training_data/<session>`。模型数据不自动混入人工训练JSONL。启动时保留已结束的旧会话，不会自动开启新扫描。

## 换样品时的启动检测

Madrox 网页 与自然语言终端共用启动检测。若测控连接不可用，两者使用
`configs/simulator.json` 中的 SIM-5 拓扑。真机拓扑取自当前样品 Registry
中的 transmon 与耦合器 `qc_swap`，不读取历史拓扑快照。

如果测控端维护一个随样品切换更新的 Registry 键，可在
`configs/lq-interface.json` 中加上以下字段。路径和键名需按现场实际值填写：

```json
"active_sample_registry": {
  "path": ["", "实验室在 Registry 中保存样品指针的目录"],
  "key": "实验室使用的当前样品键名"
}
```

该键的值应为完整的 Registry 样品路径数组，例如
`["", "LQ", "设备目录", "样品目录"]`。Agent 启动时只读查询该键。没有配置
该字段时，按 `sample_path` 连接。发现另一个样品后可以查看拓扑，授权采集需
分别为目标样品设置接口、实验参数限制和芯片配置。Registry 中列出的比特是
已发现器件，连接探测不运行实验。

## 思考强度

在 Madrox 网页 顶栏选择默认、低、中或高，也可以在本地终端使用
`/effort default|low|medium|high`。配置保存在 Agent 的 `config.json`，
从后续请求生效。OpenAI 兼容接口的非默认档发送 `reasoning_effort`。
具体档位由模型服务决定。原生 Anthropic 接口在此版本使用默认档。
