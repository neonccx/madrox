---
name: qcal-opt-pipulse
description: 仅在本地条件扩展opt_pipulse已经触发且扫描边界明确时使用。
---

# 条件扩展：opt_pipulse

- **opt_pipulse / amplitude**：已有可用制备后，扫描π幅度与多个重复门数，联合拟合P(n,a)=b-c*cos(n*pi*a/A_pi)。要求内部解、足够对比和拟合一致；只更新PiGate.amp，边缘或多周期歧义缩窗重测，不以最大人口的孤立点代替公式拟合。

- **opt_pipulse / drag**：扫描本机PiGate.alpha和PiHalf.alpha，执行21组AllXY，比较参考归一化人口与理想台阶的均方误差。两项alpha一同来自同一实测候选；AllXY也受失谐、幅度和SPAM影响，不能据此单独证明泄漏率或门保真度。最优落边界时检查范围并重测；更新后重新检查门、Ramsey和独立IQ。

扩展的真实轴、单位和允许范围以scan.limits/extension_limits为准，不能自行发明。保存原始NPZ及hash、计划、图、分析、判断；采用参数仅影响后续本地请求，随后独立验证，不写共享Registry。
