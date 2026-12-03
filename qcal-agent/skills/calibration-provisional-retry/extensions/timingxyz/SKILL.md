---
name: qcal-timingxyz
description: 仅在本地条件扩展timingxyz已经触发且扫描边界明确时使用。
---

# 条件扩展：timingxyz

- **timingxyz**：显式Z脉冲起点相对XY扫描，保留两端基线，拟合/提取抑制区左右半高边沿及中心。单侧边缘或平坦曲线不能决定延时。当前只报告relative_z_pulse_offset_ns；底层timing.z符号未实测，不自动回写该字段。保存图供人工解释，再以已验证的硬件时序约定实施校正。

扩展的真实轴、单位和允许范围以scan.limits/extension_limits为准，不能自行发明。保存原始NPZ及hash、计划、图、分析、判断；采用参数仅影响后续本地请求，随后独立验证，不写共享Registry。
