---
name: qcal-bias-map
description: ZPA2D分支、局部曲线及baseline对比度的联合选点。
---

# ZPA2D：先认同一条谷线，再选工作点

以所选S21谷的来源、编号、频率及当时真实ReadIn.zpa为锚点，在相邻偏置行跟踪同一响应。两条深线同时出现时，核对哪条对应当前谷：邻谷可能更深但近乎静止，目标线可能较浅且弯曲。不能把静线的深度与另一条线的曲率拼成证据；必要时改试对应移动线的S21谷并居中扫描。

读取branch_tracking、zpa_branch_match和curve_evidence：读出谐振频率随偏置的色散频移谷线可呈局部弯曲、近抛物线或单调段，不要求完整抛物线或关于0对称，也不据此证明甜点/避免交叉。静止标签只是分辨率下的诊断；粗网格1～2格频移、局部拟合不确定性或强幅相支持应一起看，不能机械否决。

同一分支上比较valley_contrast的baseline-valley绝对差、归一化深度、prominence SNR与邻行一致性。baseline取同一行排除邻谷的两侧离共振数据；不能跨增益只比原始深度。强对比且已有曲线趋势的分支应先验证，不为追求显著曲率换到弱响应。previous_zpa_contrast保留先前强分支；缺baseline或分支混叠就说明不确定性。

优先内部非零bias，允许有依据的非最深点。bias与fread取同一行、同一分支实测谷或分辨率内有依据的邻近点，同时更新z_bias和readout_frequency_hz。理由说明S21锚点、邻线归属和选中行依据；不混行、不机械固定±0.5。频窗截断或缺行才补覆盖，明显分支不可用才换下一谷。之后spectroscopy→新IQ；已有分离后不再仅凭谷线形状打乱工作点。

执行约束：候选排序先按同一分支的局部移动/曲线证据，再比较baseline对比，不能按与旧fread的距离把静止邻谷放回首位。跟踪在交叉处标为ambiguous，不等于整条局部趋势作废；选无混叠行验证，必要时补局部覆盖。已试谷须区分“扫过ZPA”和“在该分支哪些bias/fread行做过IQ”；一次工作行失败不等于整条分支不可用。记录不支持时不要宣称选错谷一定是失败原因，也不能因此诊断硬件损坏。

完整ZPA中未分辨出频移（static_at_resolution、curve_evidence.supported=false）只表示本次范围与分辨率下运动未解析，不能单独判定选错谷。优先使用综合bias_response_summary、逐分支证据及working_decision；嵌套strongest_dip_diagnostic的回退建议不得推翻综合strong_response_motion_unresolved/reconsider_fread=false。若已存S21谷与ZPA在实际来源bias处唯一匹配，候选为非边缘实测谷、局部baseline对比可靠且相邻行连续，并存在受支持的非零内部bias/fread组合，则先接受该组合为暂用工作点，同行联合更新z_bias和readout_frequency_hz，继续spectroscopy→新IQ，不为追求曲率先换谷。弱对比但显著且来源匹配的响应也保留验证资格，不把全图最大深度或固定相对幅度作为必要条件。只有覆盖/归属确实不可用、受支持工作点经能谱与新IQ验证失败，或出现明确错分支证据时，才比较下一已存谷。暂用仅授权本阶段验证，不证明目标器件身份、甜点、最佳读出或最终校准通过；仍遵守停止指令、异常处理及剩余时间/实验预算。
