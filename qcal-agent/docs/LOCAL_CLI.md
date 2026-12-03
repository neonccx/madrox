# 原 CLI 接入本机真机

双击 `D:/aaa/bishe/qcal-agent/start-agent.cmd`，默认进入原 Studio 界面，使用原主题、吉祥物、Tab补全和流式聊天。后端是 local_lqcs，目标 N36C10/q1_1，不创建模拟会话、不自动下发采集。

- `/status`：当前真机会话、参数及未解决阶段。
- `/key`：隐藏输入模型API密钥，使用Windows当前用户DPAPI加密保存，后续自动读取；按API地址/provider分别绑定。`/forget-key`删除已保存凭据。
- `/new`：新建真机会话；沿用已保存快照和人工接受参数，不重新查询Registry、不采集。当前旧session已经FINISH，后续采集应先新建。
- `/plan`：预览下一实验；`/plan spectroscopy {"frequency_points":101}` 可覆盖扫描设置。
- `/run`：菜单选择本机支持的实验；`/run s21`执行一次真实采集，先显示计划并确认，保存图和分析后等标注。
- `/review "D:/path/label.json"`：采用人工六字段标签。
- `/propose`：为当前待标注实验生成模型提案，不自动采用。
- `/accept-model`：验证并采用已保存提案，标签单独保存到dataset_model。
- `/run 3` 或 `/run all`：有预算的真实采集/模型决策循环，先检查模型凭据并确认范围；不会冒充人工标注。
- `/report`：列出已保存的图和实验目录；`/history`、`/why`查看决策。
- `/sessions`、`/resume session-id`：查看/切换本地真机会话，待标注或未决硬件任务不允许直接跳过。

原始实验和分析保存到D:/aaa/bishe/data；训练交付在training_data。原local命令入口仍可用：`start-agent.cmd -Mode local`。模拟基线需明确使用`-Mode simulation`。

本机尚未验证XEB和power2d，真机菜单不列出它们。`/goal`暂未接入本机流程，使用单实验或有界闭环。`/report`显示已有报告路径，不执行旧模拟报告生成器。更换比特需先配置样品、映射和范围，不能仅改session名称。

本次验证不提交真实采集，不调用外部模型；模型网络请求和新增采集需在实际使用时验证。
