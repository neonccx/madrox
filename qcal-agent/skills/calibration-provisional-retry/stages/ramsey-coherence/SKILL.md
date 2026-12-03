---
name: qcal-ramsey-coherence
description: 独立四相位Ramsey T2*的覆盖与有界补测，不同时改门频率。
---

# Ramsey T2*表征

使用sq.ramsey_df但阶段是ramsey_coherence，只报告t2_star_us，不同时改f10或门幅度。按已见衰减时标选择覆盖多倍寿命的窗口并保留足够早期采样，检查Nyquist、拟合误差、尾部基线和本机90μs上限。

可信拟合可给当前残余旋转条件下的T2*，保留残差和SPAM限制；旋转非零不自动说明此前校频/门失效，也不在相同工具名下假装切换阶段。具体覆盖或模型问题补一次，仍不可靠则失败、参数{}、continue→sq.t2_echo，保留未解决项，不让单个寿命拟合触发完整重校。
