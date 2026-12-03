---
name: qcal-spectrum2d
description: 仅在本地条件扩展spectrum2d已经触发且扫描边界明确时使用。
---

# 条件扩展：spectrum2d

- **spectrum2d**：多峰从强到弱试选仍无可用分离时，扫描drive_window Z脉冲幅度与Gaussian驱动频率，每行另采参考，展示二维幅度和相位及逐行峰。映射是与驱动同时的Z脉冲，不是ReadIn.zpa或持续bias_z；不能把该图上不同窗口条件的峰直接写成零脉冲工作点的f10。选择有用分支后应在对应实际工作条件重新做能谱/IQ。

扩展的真实轴、单位和允许范围以scan.limits/extension_limits为准，不能自行发明。保存原始NPZ及hash、计划、图、分析、判断；采用参数仅影响后续本地请求，随后独立验证，不写共享Registry。
