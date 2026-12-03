# qcal-web

frontend/index.html展示原单比特批次；frontend/gates.html展示独立门实验。server/app.py绑定127.0.0.1:8768，只提供只读结果。由根目录start-results.cmd（调用scripts/start-results.ps1）或直接运行server/app.py启动。路径从--lab-root解析，不依赖启动工作目录。

/ 和 /status 保留旧协议；/gates、/gate-status、/gate-plot仅访问data/gate-calibrations内的受限会话，不提供任意磁盘浏览和写入API。

`/gates` 默认使用与单比特页相近的简化视图：批次摘要、耦合器／轮次／实验选择、最新IQ／最新实验按钮、判断和实测图。每5秒刷新，保留用户选择，批次表与参数分析折叠显示。同名步骤标记第几次；前置检查会话也能查看，未测IRB不显示虚构保真度。高级入口为 `/gates?view=advanced`，保留原完整工作台。

高级页顶部的“当前采集批次”每 4 秒读取 `/cz-collection-status`，使用 `runtime/current_cz_collection.json` 中的 request 指针。请求必须在 `runtime/` 内，每轮及前置测量必须在 `data/gate-calibrations/` 内。页面分别显示前置检查、CZ 阶段、最新保存点、失败原因、实际完整六阶段数与粗校准成功数；批次结束不代表校准成功。刷新失败保留上次数据并显式提示，运行状态与对应 worker 进程存活也分别记录。

历史列表使用 `/cz-status?summary=1` 读取元数据，不逐次扫描原始 IQ，因此来源列显示“未核对”。`/cz-status` 的完整校验及详细分析入口仍保留原有来源校验；实时元数据不构成原始数据完整性或门质量认证。点击批次中的耦合器可定位到对应 workflow，避免误看旧轮次。

CZ 参数扫描的固定 Gate-Z 数据使用“耦合器幅度 × 脉冲时长”两列图：P(11) 返回概率及低频端二态 P(0) 代理量；Gate-Z 标于标题，小网格显示实测数值，多 Gate-Z 分片展示，未测格点留空。旧轮次通过 `/gate-plot` 生成 `reports/cz-view-plots/<内容版本>/` 中的派生图，保留原始图文件及其 SHA。原始数据仍验证后才生成展示图；派生图不修改门质量结论。只有单个时长而实际扫描 Gate-Z 的数据仍按实际扫描轴展示。
