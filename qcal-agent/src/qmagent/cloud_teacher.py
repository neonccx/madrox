"""Model-generated labels on real measurements, never certified human labels."""

import json

from .api_policy import ApiPolicy
from .cloud_session import write_json
from .settings import app_home, load_settings
from .training_contract import DECISION_TOOL_NAME, parse_decision_message, parse_decision_text
from .cloud_contract import cloud_decision_tools


def model_review(session, config_home=None):
    home = app_home(config_home)
    settings = load_settings(home)
    if settings.policy != "api" or settings.model != "gpt-6-astra":
        raise ValueError("先在Agent配置中明确设置policy=api、model=gpt-6-astra")
    schema = cloud_decision_tools()[0]['function']['parameters']
    context = session.decision_context()
    context["device_zpa_limits"] = session.profile.get("zpa_limits")
    context["max_jobs_per_experiment"] = session.profile.get("max_jobs_per_experiment", 500)
    prompt = (
        "你是超导量子比特校准的教师策略，为真实测量生成模型伪标签。"
        "根据分析、参数和历史填写六字段；不得声称自己是人工专家或编造测量。"
        "workflow.route是必做路线，current_stage_id标识本次阶段；初始IQ和独立IQ验证必须分批采集。"
        "默认继续workflow.after_current.next_experiment；允许本阶段重测或明确回退，不得跳过未测阶段。"
        "若更新参数将使已测阶段过期，必须先安排受影响的上游重测。power2d和XEB可选，不是结束条件。"
        "sq.s21_df是名义0/1成对扫描的读出频率精调，不是S21幅值选峰；完成后要新采IQ验证。"
        "ZPA只在读出窗口生效，不冒充全局静态DC。若修改工作ZPA，旧工作点的下游实验不能冒充新工作点结果。"
        "acquisition_coverage若标记缺点，必须说明不完整，不得把缺失点补成虚构数据；可据已有证据继续。"
        "没有独立门质量验收时不得声称全流程高保真成功。幅度为SDK真实幅度，非模拟归一化值。"
        "采用有证据的暂用参数时可calibration_success=true，表示可工作而非最终高精度校准；程序自动记录provisional。"
        "没有可用新参数时calibrated_parameters={}，可保留平台现有设置进行下一诊断，不必强制重测。"
        "必须分别阅读judgment中的采集、候选响应、参数拟合和独立验证层，不能把拟合失败说成采集失败。"
        "calibration_success表示本实验的参数/诊断接受，不表示全流程已完成。"
        "优先采用working_decision.options中的可用设置继续下一实验，不因线宽或精度未达标一律重测。"
        "暂用更新必须匹配同一个option的实测参数组合，不能混用不同行的频率和偏置。"
        "明显歧义、边缘响应或信号不可辨时不编造新参数，可保留现有设置诊断或升级人工。"
        "S21频率可靠与线宽可靠相互独立，线宽不可靠不否定频率候选；峰或谷都可能是接收响应。"
        "readout_optimization未验证时不得声称已找到最优0/1读出频率。"
        "response_summary、curve和measured_response_excerpt是已测数值证据；摘录不等于完整原始扫描。"
        "二维row_candidates仅是分支候选，不足以认定甜点或最优功率。"
        "IQ单批通过不等于多批独立验收；XEB相关性不等于已验证门保真度。"
        "T1/Echo覆盖不足不能称作精确寿命，但可使用working_decision允许的近似值；Ramsey相干时间和振荡频率分别判断。"
        "模型提案不执行测量，预算限制不能绕过，不能自动退回逐点提交来满足单任务要求。"
        "每次只选择一个下一动作；不允许任意代码或硬件命令。"
        "Ramsey频率修正符号未验证，不能据此写回驱动频率。"
        "ZPA范围未配置时必须升级人工，不得伪造跳过为完成。"
        "功率二维使用amplitude_values线性幅度，非dBm。扫描字段遵循本地云接口。"
        "扫描默认{}；S21/能谱可用frequency_center_hz、frequency_span_hz、frequency_points；"
        "power2d增加amplitude_values；zpa2d增加zpa_center、zpa_span、zpa_points；二维默认21个频率点，ZPA默认21行，共441点，不超500任务；"
        "Rabi可用amplitude_min、amplitude_max、amplitude_points；"
        "Ramsey可用delay_max_us、delay_points、programmed_detuning_mhz；"
        "s21_df可用frequency_center_hz、frequency_span_hz、frequency_points，默认21频率各两态共42任务；"
        "T1/Echo可用delay_max_us、delay_points；延迟不超过90μs；IQ参数{}；"
        "XEB可用max_depth、depth_points、circuits_per_depth、seed。"
    )
    # Only bounded analysis and preceding decisions, not raw arrays or secrets.
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)}]
    policy = ApiPolicy(settings, config_home=home)
    try:
        payload = policy._payload(messages, settings.max_new_tokens)
        if settings.decision_format == "json":
            payload["response_format"] = {"type": "json_object"}
            payload["messages"][0]["content"] += "仅返回满足下列Schema的JSON：" + json.dumps(schema, ensure_ascii=False)
        else:
            payload.update(tools=[{"type": "function", "function": {
                "name": DECISION_TOOL_NAME, "parameters": schema}}], parallel_tool_calls=False,
                tool_choice={"type": "function", "function": {"name": DECISION_TOOL_NAME}})
        message = policy._complete(payload)
        if policy.last_generation and policy.last_generation.get("hit_output_limit"):
            raise ValueError("教师模型输出被截断；禁止提交该提案")
        policy._require_output(message, "cloud teacher decision")
        label = (parse_decision_text(message.get("content")) if settings.decision_format == "json"
                 else parse_decision_message(message))
        write_json(session.pending / "teacher_proposal.json", {
            "model": settings.model, "source": "model", "label": label,
            "generation": policy.last_generation, "independently_verified": False,
        })
        session.review(label, source="model", model=settings.model)
        return label
    finally:
        policy.close()
