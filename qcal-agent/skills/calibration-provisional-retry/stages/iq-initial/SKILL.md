---
name: qcal-iq-initial
description: 初始IQ判断是否已有可供优化的分离，避免拿最终门限作前置。
---

# 初始IQ：看见可信分离就优化

完整新批IQ已有非随机点云/投影分离，尤其initial_optimization.permitted=true时，固定工作点continue→sq.piamp；接受的是初始暂用状态，不是最终读出通过。reference_usable_for_work=false、response_detected=false或最终acceptance=false不能单独否决该入口。保留F0/F1、判别率、visibility、SNR与未过项，不凭微小随机差异宣称分离。

随后独立π/2、短Ramsey、S21_df，再新采最终IQ。普通波动可有依据复测一次；实质重叠时先检查原谱是否缺范围，再直接试已有未试f10；必要时换读出谷。不是每次IQ失败都重新测谱，也不为找到最漂亮初始点离开已可用的跃迁。

比较working_point_memory，保留最好实测组合。试错后明显变差就按有来源的restore_updates恢复并新采IQ，不继续随机搜索；恢复本身不算新参数已验收。
