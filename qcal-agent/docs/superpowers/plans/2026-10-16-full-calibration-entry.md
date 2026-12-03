# 独立单比特全流程入口实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新建`/Users/neon/bishe/lqcloud/full_calibration.py`，按已确认路线创建新会话，不用旧`/run all`冒充新流程。

**Architecture:** 新入口只负责命令行和启动。阶段引擎、读出精调、模型决策和持久化传输分文件实现，复用现有采集、IQ分析与绘图。旧模拟器和历史会话不改变；必需能力未齐时只允许离线预检。

**Tech Stack:** Python 3.12、lqcloud 0.5.1、NumPy/SciPy、Matplotlib、现有OpenAI兼容API客户端。

**Spec:** `docs/superpowers/specs/2026-10-16-single-qubit-workflow-design.md`

## Global Constraints

- 九类实验、十个阶段；IQ初测与复测分别采集，power2d和XEB可选。
- 全部频率使用Hz；不把SDK幅度当作dBm或伏特。
- 暂用参数可继续；最终验收没有配置时不宣称独立验证通过。
- 不覆盖旧数据；每个POST前保存稳定幂等键和payload摘要，不盲目重发未知任务。
- 当前会话有两个状态不明提交；新入口默认仅预检，显式执行才创建新付费尝试，不“自动恢复”这两个未知点。
- 本计划不提交Git或真机；代码实现与收费运行须分别验证。

## Review Focus

- 同一`iqraw`工具重复出现时，阶段身份不可混淆：任务1测试。
- 读出精调不能挑选同一批数据后再冒充独立验收：任务2测试。
- 409/404后请求可能已执行，不得换新键重复提交：任务3测试。
- 低质量参考不应阻止能谱自举，但不能伪造人口：任务2测试。
- 模型跳阶段、返回空值、参数越界不能触发未授权硬件操作：任务4测试。

---

### Task 1: 显式阶段引擎

**Files:**
- Create: `src/qmagent/full_route.py`
- Test: `tests/test_full_route.py`

**Interfaces:**
- Consumes: 已确认的十个stage_id及参数依赖设计。
- Produces: `StageSpec(stage_id, tool)`、`ROUTE`、`RouteState.next_stage()`、`RouteState.record_attempt(...)`、`RouteState.invalidate(changed_parameters, zpa_scope)`。

- [ ] 写失败测试：`len(ROUTE)==10`；两个`iqraw`的stage_id分别为`iq_initial`和`iq_validation`；同一批次不能填两者。
- [ ] 运行`python -m pytest tests/test_full_route.py -q`，确认实现缺失导致失败。
- [ ] 实现固定主路线与依赖版本；允许本阶段重复及明确的上游回退，禁止跳过尚未处理的必做阶段。
- [ ] 测试ZPA不同作用域的失效范围、无参数更新继续、当前答案不进入当前观测、提前FINISH被拒绝。
- [ ] 运行上述测试通过；不自动提交Git。

### Task 2: 完整实验语义与读出精调

**Files:**
- Create: `src/qmagent/readout_refinement.py`
- Modify: `src/qmagent/cloud_acquisition.py`、`src/qmagent/cloud_analysis.py`、`src/qmagent/cloud_results.py`
- Test: `tests/test_readout_refinement.py`

**Interfaces:**
- Consumes: 当前比特参数、频率扫描、原始IQ。
- Produces: `build_readout_refinement(qubit, scan)`、`analyze_readout_refinement(records, arrays)`、`plot_readout_refinement(...)`。
- `sq.s21_df`只注册在真机工具集合和对应模型schema中，不要求模拟器支持它。

- [ ] 写失败测试：21频率产生42个名义0/1采点，pair_id、频率和prepared_state齐全；所有序列可离线序列化。
- [ ] 写失败测试：中心距离、噪声与留出分类指标正确；只有0态响应不能完成该实验；不完整配对保持缺失标记。
- [ ] 运行`python -m pytest tests/test_readout_refinement.py -q`确认失败。
- [ ] 实现成对扫描和独立绘图；选择稳定区间而非最大单点噪声；后续IQ复测必须使用新数据。
- [ ] 改造能谱：参考不可用时仍能分析原始复数响应，不伪造激发概率。
- [ ] 记录每点实际使用的qubit参数和偏置作用域，核对扫描频率与ADC解调配置是否同步；不把未证实的解调伪峰作为物理谐振。
- [ ] 验证Ramsey修正符号前禁止自动改驱动频率，允许报告部分完成并保留原参数。
- [ ] 运行任务测试与现有`test_cloud*.py`回归通过。

### Task 3: 持久化提交与恢复

**Files:**
- Create: `src/qmagent/durable_cloud.py`
- Modify: `src/qmagent/cloud_session.py`（添加采集绑定与分析扩展点，默认行为保持不变）
- Test: `tests/test_durable_cloud.py`

**Interfaces:**
- Consumes: 已构建序列、每点实际参数、shots、点目录和SDK认证会话。
- Produces: `DurableSequenceBackend.bind_point(...)`、`run_sequence(...)`，返回兼容`job_id/result`的对象。

- [ ] 写失败测试：POST调用发生前，磁盘已有point_id、幂等键、payload摘要；不包含API密钥。
- [ ] 写失败测试：409后同点不换键；404可只读尝试标准状态端点；未知结果不重发；已有IQ摘要变化时停止。
- [ ] 运行`python -m pytest tests/test_durable_cloud.py -q`确认失败。
- [ ] 按本地已核实SDK载荷结构实现单点提交适配层；不杜撰批量波形端点，不启用隐式参数过期重提。
- [ ] 请求状态与原始响应持久化；有界等待、同键恢复与过期键处理均需明确；不知道服务器幂等保留期时禁止无限期自动重放。
- [ ] 测试超时、返回前断线、重启和结果已完成；确认没有隐藏重复任务或费用清零。

### Task 4: 模型协议、新入口与新会话

**Files:**
- Create: `src/qmagent/full_route_policy.py`、`src/qmagent/full_route_cli.py`
- Create: `/Users/neon/bishe/lqcloud/full_calibration.py`
- Test: `tests/test_full_route_runner.py`

**Interfaces:**
- Consumes: `RouteState`、实验注册表、持久化传输、现有`ApiPolicy`和六字段决策格式。
- Produces: `main(argv=None)`；默认只输出离线计划，`--execute --target MQ02_Q0`显式执行；每次新建带时间和目标的新会话。
- 复用模型客户端，不复制认证实现；只在真机schema中新增`s21_df`。

- [ ] 写失败测试：完整假后端走过十阶段，两个IQ使用不同任务；不得用S21峰代替读出精调。
- [ ] 写失败测试：非法next_tool、空模型输出、超范围参数、缺失阶段和变更工作点时不错误提交或提前完成。
- [ ] 运行`python -m pytest tests/test_full_route_runner.py -q`确认失败。
- [ ] 实现原生入口和分层模块；stage_id、参数版本、输入输出、图片路径、伪标签来源写入新会话。
- [ ] 每步由模型提出参数与下一动作；阶段引擎检查依赖和执行约束，而不冒充物理分析结论。
- [ ] 最终报告分别给执行覆盖、暂用设置和独立验证状态；没有验收阈值时只报告未验证结果。
- [ ] 运行全项目测试和新入口离线预检，通过后才允许进入任务5。

### Task 5: 真机启动前验收与运行

**Files:**
- Create: `/Users/neon/bishe/lqcloud/FULL_CALIBRATION.md`
- Test: 新入口预检输出及真实会话日志。

- [ ] 文档说明启动、结果路径、阶段图、单点收费、暂用状态、失败恢复和停止命令。
- [ ] 预检核对平台在线、模型认证、MQ02/Q0参数、偏置作用域、±1.5边界、避免零偏置、IF与波形时长、逐实验任务数及费用。
- [ ] 输出准确说明尚未解决的硬件能力或协议问题；缺必需能力时不提交新实验。
- [ ] 实际启动时沿用用户的费用授权，但保留有界单批保护与异常停止；建立新目录，不覆盖已有两次尝试。
- [ ] 持续跟进唯一运行实例；十阶段完成前不声称全流程完成，外部任务异常时不从头重跑。

## 自检结果

本计划覆盖设计中的阶段身份、能谱自举、读出精调、偏置作用域、暂用参数、稳定提交、恢复、训练来源与分级完成。
不能仅创建入口文件就声称全部实现；任务2和任务3是新一轮收费运行前的实质前置。
