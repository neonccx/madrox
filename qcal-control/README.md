# qcal-control

LQCS测控包，与模型/skill编排分开。完整用法见 ../docs/测控与门校准使用说明.md。

- gates.py：每线路相位帧、XY/VZ/CZ低层描述与独立边界。
- plans.py：8种有点数/shot预算的独立实验。
- backend_lqcs.py：真实Registry、qc_swap拓扑、共享LO/ADC检查、原生序列。
- runner.py / storage.py：硬件互斥、提交意图、原始数据及失败持久化。
- analysis.py / plotting.py：联合计数、相位拟合与图。
- lab/ / legacy_plan.py：原单比特测控原语及兼容计划。

安装使用既有 D:/bishe/.venv，不修改 D:/lq。当前仅完成一次虚拟Z相位响应实测和零幅度CZ诊断序列构造；非零CZ门扫描/标定等待真实脉冲限制配置。
