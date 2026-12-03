---
name: qcal-pulse-shape
description: 仅在本地条件扩展pulse_shape已经触发且扫描边界明确时使用。
---

# 条件扩展：pulse_shape

- **pulse_shape**：当前支持读出ring_length与ring_power（ns/dBm），总读出长度与ADC积分窗不变，每点新0/1对。比较留出判别表现，采用同点ring参数，再做独立IQ；不能声称已优化任意XY包络或积分权重。

扩展的真实轴、单位和允许范围以scan.limits/extension_limits为准，不能自行发明。保存原始NPZ及hash、计划、图、分析、判断；采用参数仅影响后续本地请求，随后独立验证，不写共享Registry。
