---
name: qcal-powershift
description: 仅在本地条件扩展powershift已经触发且扫描边界明确时使用。
---

# 条件扩展：powershift

- **powershift**：读出分离不足时，逐个ReadIn.power（dBm）与频点采新0/1对，保持ring_power与power的dB差。比较扫描内留出判别率、SNR和两态表现，提交同一实测点的fread/fc_read/power/ring_power完整组合。读出功率不是线性幅度；候选只暂用，随后新独立IQ，不能用扫描内胜出率代替验收。

扩展的真实轴、单位和允许范围以scan.limits/extension_limits为准，不能自行发明。保存原始NPZ及hash、计划、图、分析、判断；采用参数仅影响后续本地请求，随后独立验证，不写共享Registry。
