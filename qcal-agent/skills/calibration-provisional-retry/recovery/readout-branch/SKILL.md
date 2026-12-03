---
name: qcal-recovery-readout-branch
description: 仅在读出分支确实存疑时比较S21/ZPA对应关系，保留强响应分支。
---

# 读出分支比较

比较已存S21谷与ZPA逐行频率、幅相、分支连续性和baseline对比。相邻深静线可能不是当前谷，较浅移动线可能更相关；按S21频率与来源偏置匹配，不能跨线拼证据。粗分辨率下的局部弯曲或强对比仍值得能谱/新IQ验证，不强求抛物线、零对称或全图最深。

仅在真正无响应、有效候选失败或有明确分支证据时换下一个已存谷，窗口随新谷居中，同行联合更新bias/fread；不为换谷重做S21。已有IQ分离时，这些形态标签不能独立推翻工作点。保留先前最好组合、已试台账及剩余预算。

完整ZPA中未分辨出频移（static_at_resolution、curve_evidence.supported=false）只表示本次范围与分辨率下运动未解析，不能单独判定选错谷。优先使用综合bias_response_summary、逐分支证据及working_decision；嵌套strongest_dip_diagnostic的回退建议不得推翻综合strong_response_motion_unresolved/reconsider_fread=false。若已存S21谷与ZPA在实际来源bias处唯一匹配，候选为非边缘实测谷、局部baseline对比可靠且相邻行连续，并存在受支持的非零内部bias/fread组合，则先接受该组合为暂用工作点，同行联合更新z_bias和readout_frequency_hz，继续spectroscopy→新IQ，不为追求曲率先换谷。弱对比但显著且来源匹配的响应也保留验证资格，不把全图最大深度或固定相对幅度作为必要条件。只有覆盖/归属确实不可用、受支持工作点经能谱与新IQ验证失败，或出现明确错分支证据时，才比较下一已存谷。暂用仅授权本阶段验证，不证明目标器件身份、甜点、最佳读出或最终校准通过；仍遵守停止指令、异常处理及剩余时间/实验预算。
