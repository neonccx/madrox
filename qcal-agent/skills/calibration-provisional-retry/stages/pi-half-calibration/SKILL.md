---
name: qcal-pi-half-calibration
description: 双PiHalf序列独立拟合π/2幅度，不覆盖π幅度或声称门保真度。
---

# 独立π/2

sq.piamp的双PiHalf变体：信号点执行两次同相同幅PiHalf，参考另采。拟合y(a)=b-c*cos(πa/Ahalf)，第一最大值对应每个脉冲的π/2幅度，只更新pi_over_2_amplitude。区分PiGate与PiHalf包络；π幅度除二是种子，不是独立测量。

检查转折、拟合误差、覆盖及原始平均IQ/人口语义；弱分类参考但均值轴可靠时可使用gate_response，不因最终IQ门限拦住优化。默认一轮，只有具体歧义才补测。之后短窗Ramsey校频，不把该序列称为门保真度测量。
