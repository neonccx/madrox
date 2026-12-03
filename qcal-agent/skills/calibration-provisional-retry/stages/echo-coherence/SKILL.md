---
name: qcal-echo-coherence
description: Echo衰减拟合、范围覆盖及诚实汇总；区分流程覆盖与校准验收。
---

# Echo与本轮汇总

拟合y(t)=b+A exp(-t/T2echo)，其他包络须有数据依据。检查覆盖、误差及参考限制；不混淆Echo T2与Ramsey T2*。针对具体缺项补一次，仍无可靠值保留未确认，不补造寿命。

必做阶段覆盖后汇总最好实测工作参数、每批IQ门限、寿命/误差或条件下限、失败/重测/回退、未试候选及训练路径。读出待确认就继续写待确认；workflow_executed不是calibration_verified，不把模型FINISH当物理通过。最终只留下坏试验时要指出先前最好点，不能覆盖其进展。
