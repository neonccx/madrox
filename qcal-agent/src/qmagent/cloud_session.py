"""Human-supervised real-device sessions with point-level local persistence.

This path does not use simulated gates or the simulator's parameter bounds.
The six human answer fields and OpenAI tool-call envelope match the Agent's
training protocol; cloud scan fields carry their own explicit schema version.
"""

from __future__ import annotations

import copy
import os
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .cloud_acquisition import build_plan, target_name
from .cloud_analysis import analyze_cloud
from .cloud_judgment import decision_analysis, validate_model_updates
from .full_route import CLOUD_TOOLS as TOOLS, RouteState, WORKFLOW_VERSION
from .cloud_contract import cloud_decision_tools, validate_cloud_label
from .training_contract import DECISION_TOOL_NAME, NEXT_ACTIONS

DEFAULT_ROOT = Path(os.environ.get('QCAL_CLOUD_ROOT', str(Path(__file__).resolve().parents[3] / 'data/cloud')))
MAX_UNCONFIRMED_SCAN_GAPS = 5
# Thesis chapter 3: 300 averages unless otherwise stated. Platform IQ example:
# 1000 shots per nominal state (less than the thesis's 3000). These are initial
# cost-saving settings, not proof of sufficient statistical precision.
DEFAULT_SHOTS = {tool: 1000 if tool == "sq.iqraw" else 300 for tool in TOOLS}


def write_json(path: Path, value: object) -> None:
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def state_from_qubit(qubit: dict) -> dict:
    return {
        "drive_frequency_hz": (qubit["fc"] + qubit["df_10"]) * 1e9,
        "readout_frequency_hz": (qubit["fc_read"] + qubit["df_read"]) * 1e9,
        "pi_amplitude": qubit["pi"]["amp"],
        "pi_over_2_amplitude": qubit["pih"]["amp"],
        "readout_amplitude": qubit["read"]["amp"],
        "z_bias": qubit["read"].get("zpa", 0.0),
    }


class CloudSession:
    def __init__(self, root: Path, target: str, backend, params, *, profile=None):
        self.root = Path(root).expanduser().resolve()
        self.target, self.backend_name, self.qubit_id = target, *target_name(target)
        self.backend, self.params = backend, params
        self.qubit = copy.deepcopy(params.qubit(self.qubit_id))
        self.profile = profile or {}
        self.state = state_from_qubit(self.qubit)
        self.parameter_status = {name: {"status": "platform_snapshot", "independently_verified": False}
                                 for name in self.state}
        self.history = []
        self.route = RouteState()
        self.full_route_active = False
        self.pending = None
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        self.directory = self.root / "sessions" / f"{now:%Y%m%d-%H%M%S-%f}-UTCp8-{target}"
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "dataset").mkdir()
        write_json(self.directory / "initial_parameters.json", params.to_dict())
        self.save()

    @classmethod
    def connect(cls, root: Path, target: str):
        from lqcloud import LQCloudProvider
        backend_name, _ = target_name(target)
        backend = LQCloudProvider().get_backend(backend_name)
        params = backend.fetch_qpu_params()
        config = Path(root) / "cloud_config.json"
        profile = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
        return cls(root, target, backend, params, profile=profile.get(target, {}))

    def save(self):
        write_json(self.directory / "session.json", {
            "schema_version": "cloud-session-1", "target": self.target,
            "backend": self.backend_name, "qubit": self.qubit_id,
            "synthetic": False, "parameters": self.state, "history": self.history,
            "parameter_status": self.parameter_status,
            "full_route_active": self.full_route_active, "route": self.route.to_dict(),
            "pending_review": str(self.pending) if self.pending else None,
            "status": "awaiting_human_review" if self.pending else "ready",
        })

    @classmethod
    def resume(cls, root: Path, session_id: str, backend=None):
        """Restore local state without submitting or re-fetching calibration."""
        root = Path(root).expanduser().resolve()
        directory = (root / "sessions" / session_id).resolve()
        if directory.parent != (root / "sessions").resolve():
            raise ValueError("会话名称必须是sessions中的一级目录名")
        saved = json.loads((directory / "session.json").read_text())
        if saved.get("schema_version") != "cloud-session-1":
            raise ValueError("不支持的会话版本；旧collect_iq记录仍可独立查看")
        result = cls.__new__(cls)
        result.root, result.directory = root, directory
        result.target = saved["target"]
        result.backend_name, result.qubit_id = target_name(result.target)
        if backend is None:
            from lqcloud import LQCloudProvider
            backend = LQCloudProvider().get_backend(result.backend_name)
        result.backend = backend
        from lqcloud.sequence import QpuParams
        result.params = QpuParams.from_dict(json.loads((directory / "initial_parameters.json").read_text()))
        current = directory / "current_parameters.json"
        result.qubit = json.loads(current.read_text()) if current.exists() else copy.deepcopy(result.params.qubit(result.qubit_id))
        profile_file = root / "cloud_config.json"
        profiles = json.loads(profile_file.read_text()) if profile_file.exists() else {}
        result.profile = profiles.get(result.target, {})
        result.state, result.history = saved["parameters"], saved["history"]
        result.route = RouteState.from_dict(saved['route']) if saved.get('route') else RouteState()
        result.full_route_active = saved.get('full_route_active', False)
        result.parameter_status = saved.get("parameter_status", {
            name: {"status": "legacy_unknown", "independently_verified": False} for name in result.state})
        result.pending = Path(saved["pending_review"]) if saved["pending_review"] else None
        if result.pending and not result.pending.resolve().is_relative_to(directory):
            raise ValueError("待审核路径不属于本会话")
        return result

    def start_full_route(self):
        """Enable the shared route only for a new or already-versioned session."""
        if not self.full_route_active and (self.history or self.pending):
            raise ValueError('旧诊断会话不能冒充新路线；请/new创建新会话')
        self.full_route_active = True
        self.save()

    def prepare(self, tool: str, scan: dict | None = None, shots=None):
        if self.pending:
            raise ValueError("上次实验尚未完成人工判断，请先 /review")
        if shots is None:
            shots = DEFAULT_SHOTS.get(tool, 300)
        if type(shots) is not int or not 256 <= shots <= 50000:
            raise ValueError("shots 必须是256–50000整数")
        plan = build_plan(tool, self.qubit, scan or {}, zpa_limits=self.profile.get("zpa_limits"))
        limit = self.profile.get("max_jobs_per_experiment", 500)
        if len(plan) > limit:
            raise ValueError(f"计划包含{len(plan)}个收费任务，超出本地限制{limit}；缩小扫描或明确调整配置")
        for point in plan:
            point.sequence.to_dict()  # Preflight serialization before any job is submitted.
            if self.profile.get("avoid_zero_zpa") and abs(point.coordinates.get("z_bias", 1)) < 1e-12:
                raise ValueError("本次运行避免ZPA=0，请调整扫描中心或跨度")
        stage = self.route.stage_for(tool) if self.full_route_active and tool not in {'sq.xeb', 'sq.s21_power2d'} else None
        return {"tool": tool, "scan": copy.deepcopy(scan or {}), "shots": shots,
                "stage_id": stage.stage_id if stage else None,
                "parameter_revision": self.route.parameter_revision,
                "plan": plan, "parameters": copy.deepcopy(self.state),
                "parameter_status_before": copy.deepcopy(self.parameter_status)}

    def resume_pending(self, *, skip_unconfirmed=False) -> Path:
        """Reuse verified saved IQ; never replay a submitted/uncertain request.

        Explicitly permit at most ONE missing signal point on supported scans.
        Missing references and Ramsey phase groups cannot be silently skipped.
        All existing evidence is checked before submitting any new point.
        """
        if self.pending is None or (self.pending / "acquisition.json").exists():
            raise ValueError("没有可续采的未完成实验；完整采集应直接审核")
        request = json.loads((self.pending / "request.json").read_text())
        if request["parameters"] != self.state:
            raise ValueError("参数状态已改变，不能混合不同设置续采")
        plan = build_plan(request["tool"], self.qubit, request["scan"], zpa_limits=self.profile.get("zpa_limits"))
        if len(plan) > self.profile.get("max_jobs_per_experiment", 500):
            raise ValueError("续采计划超过任务限制")
        saved, missing = {}, []
        for index, point in enumerate(plan):
            directory = self.pending / "points" / f"{index:05d}"
            if not directory.exists():
                continue
            record = json.loads((directory / "job.json").read_text())
            if (record["index"] != index or record["coordinates"] != point.coordinates or record["role"] != point.role
                    or json.loads((directory / "sequence.json").read_text()) != point.sequence.to_dict()):
                raise ValueError("已有采点与重建计划不一致，停止续采")
            if record["status"] == "saved":
                path = directory / "raw.npz"
                if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != record.get("raw_sha256"):
                    raise ValueError("已有原始数据摘要不一致，停止续采")
                with np.load(path, allow_pickle=False) as archive:
                    iq = archive["iq"]
                if (iq.ndim != 3 or iq.shape[0] != request["shots"] or iq.shape[1] < 1
                        or iq.shape[2] != 2 or not np.isfinite(iq).all()):
                    raise ValueError("已有IQ格式无效，停止续采")
                saved[index] = (record, iq)
            elif (skip_unconfirmed and record["status"] in {"submitting", "submitted"}
                  and point.role == "signal" and request["tool"] not in {"sq.ramsey_df", "sq.xeb", "sq.iqraw"}):
                status_check = record.get("last_status_check", {})
                if status_check.get("result") != "HTTP 404: 任务不存在":
                    raise ValueError("状态不明点缺少云端404证据，禁止续采")
                missing.append(record | {"reason": "cloud_task_lookup_404_not_replayed"})
            else:
                raise ValueError("已有任务状态不明确，禁止重新提交；需核对或显式允许缺点")
        max_missing = max(1, min(MAX_UNCONFIRMED_SCAN_GAPS, len(plan) // 50))
        if len(missing) > max_missing:
            raise ValueError(f"有404证据的缺点超过安全上限{max_missing}，停止自动续采")
        for point in plan:
            if self.profile.get("avoid_zero_zpa") and abs(point.coordinates.get("z_bias", 1)) < 1e-12:
                raise ValueError("续采不能绕过本次ZPA范围约束")
        prepared = request | {"plan": plan}
        return self.execute(prepared, _resume_state={"saved": saved, "missing": missing})

    def execute(self, prepared: dict, *, _resume_state=None) -> Path:
        """Call only after the client confirms the exact prepared job count."""
        resuming = _resume_state is not None
        if (bool(self.pending) != resuming) or prepared["parameters"] != self.state:
            raise ValueError("计划过期，需重新准备与确认")
        tool = prepared["tool"]
        directory = self.pending if resuming else self.directory / "experiments" / f"{len(self.history) + 1:03d}-{tool}"
        if not resuming:
            directory.mkdir(parents=True, exist_ok=False)
        self.pending = directory
        self.save()
        if not resuming:
            write_json(directory / "request.json", {key: value for key, value in prepared.items() if key != "plan"})
        reused = _resume_state["saved"] if resuming else {}
        missing = _resume_state["missing"] if resuming else []
        missing_indices = {record["index"] for record in missing}
        if resuming:
            stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
            write_json(directory / f"resume-{stamp}.json", {"reused_points": sorted(reused), "missing_points": missing,
                       "new_submissions_only": True, "original_failure_preserved": True})
        records, arrays = [], []
        try:
            for index, point in enumerate(prepared["plan"]):
                if index in missing_indices:
                    print(f"  {index + 1}/{len(prepared['plan'])} 状态不明，标记缺失，不重新提交")
                    continue
                if index in reused:
                    record, iq = reused[index]
                    records.append(record)
                    arrays.append(iq)
                    continue
                point_dir = directory / "points" / f"{index:05d}"
                point_dir.mkdir(parents=True)
                payload = point.sequence.to_dict()
                write_json(point_dir / "sequence.json", payload)
                record = {"index": index, "coordinates": point.coordinates, "role": point.role,
                          "status": "submitting", "job_id": None}
                write_json(point_dir / "job.json", record)
                budget_path = self.directory / "budget.json"
                if budget_path.exists():
                    budget = json.loads(budget_path.read_text())
                    cost = (5 + 0.005 * prepared["shots"]) * budget["billing_multiplier"]
                    if budget["reserved_cny"] + cost > budget["limit_cny"]:
                        raise ValueError("总预算不足，停止提交；已提交及不明状态任务保留预留费用")
                    budget["reserved_cny"] += cost
                    budget["reserved_jobs"] += 1
                    write_json(budget_path, budget)  # Reserve before any billable request.
                job = self.backend.run_sequence(point.sequence, shots=prepared["shots"], result_format="raw")
                record.update(job_id=job.job_id, status="submitted")
                write_json(point_dir / "job.json", record)
                result = job.result(timeout=self.profile.get("timeout_seconds", 600))
                if not result.success:
                    raise RuntimeError(f"任务失败：{job.job_id}")
                raw = result.get_iq_data()
                write_json(point_dir / "raw_iq.json", raw)
                iq = np.asarray(raw[f"q{self.qubit_id}"], dtype=float)
                if iq.ndim != 3 or iq.shape[0] != prepared["shots"] or iq.shape[1] < 1 or iq.shape[2] != 2 or not np.isfinite(iq).all():
                    raise ValueError("原始IQ形状或数值无效；平台原始JSON已保存")
                temporary = point_dir / "raw.npz.tmp"
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, iq=iq)
                temporary.replace(point_dir / "raw.npz")
                record.update(status="saved", raw_sha256=hashlib.sha256((point_dir / "raw.npz").read_bytes()).hexdigest())
                write_json(point_dir / "job.json", record)
                records.append(record)
                arrays.append(iq)
                print(f"  {index + 1}/{len(prepared['plan'])} 已保存 {job.job_id}")
            coverage = {"complete": not missing, "expected_points": len(prepared["plan"]),
                        "saved_points": len(records), "missing_points": missing}
            write_json(directory / "acquisition.json", {"status": "acquired_with_gaps" if missing else "acquired",
                       "records": records, "missing_points": missing, "coverage": coverage})
            try:
                analysis = analyze_cloud(tool, records, arrays, self.state)
            except Exception as error:
                analysis = {"fit_result": {}, "quality": {"reliable": False}, "analysis_error_type": type(error).__name__}
            analysis["acquisition_coverage"] = coverage
            write_json(directory / "analysis.json", analysis)
            layers = analysis.get("judgment", {})
            if layers:
                print("  分层判断：采集=" + layers["acquisition"]["status"]
                      + "；响应=" + layers["response"]["status"]
                      + "；数值参数可信=" + str(layers["parameter_fit"]["reliable"])
                      + "；最终校准独立验证=" + str(layers["calibration"]["verified"]))
            write_json(directory / "human_review.json", {
                "calibration_success": None, "calibrated_parameters": {}, "calibration_reason": "",
                "next_action": None, "next_experiment": None, "next_experiment_parameters": {},
            })
            self.plot(directory, records, arrays)
        except BaseException as error:
            failure = directory / "failure.json"
            if failure.exists():
                stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
                failure = directory / f"failure-resume-{stamp}.json"
            write_json(failure, {
                "error_type": type(error).__name__, "saved_points": len(records),
                "note": "无自动重提；检查points/*/job.json中的任务ID。原始文件保留。",
            })
            raise
        return directory

    def plot(self, directory, records, arrays):
        try:
            from .cloud_results import write_cloud_results
            tool = json.loads((directory / "request.json").read_text())["tool"]
            write_cloud_results(directory, tool, records, arrays)
        except Exception as error:
            write_json(directory / "plot_error.json", {"error_type": type(error).__name__})
            print(f"结果图或CSV导出失败：{type(error).__name__}；原始IQ保留于 {directory}")

    def candidate_parameters(self, updates):
        if not isinstance(updates, dict):
            raise ValueError("calibrated_parameters 必须是JSON对象")
        allowed = set(self.state) | {"t1_us", "t2_star_us", "t2_echo_us"}
        if set(updates) - allowed:
            raise ValueError("仅支持实际参数名；不接受未标定的readout_power_dbm或模拟幅度")
        q = copy.deepcopy(self.qubit)
        for key, value in updates.items():
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
                raise ValueError("参数必须是有限数值")
            if key in {"pi_amplitude", "pi_over_2_amplitude", "readout_amplitude"} and not 0 < value <= 3.2:
                raise ValueError("脉冲幅度须为 (0,3.2]；需同时符合设备实际允许范围")
            if key.endswith("_us") and value <= 0:
                raise ValueError("时间参数须为正")
            if key in {"drive_frequency_hz", "readout_frequency_hz"}:
                carrier, frequency = ("fc", "df_10") if key == "drive_frequency_hz" else ("fc_read", "df_read")
                intermediate = value / 1e9 - q[carrier]
                if abs(intermediate) > 0.45:
                    raise ValueError("频率更新超过本接口IF限制")
                q[frequency] = intermediate
            if key == "pi_amplitude":
                q["pi"]["amp"] = value
            if key == "pi_over_2_amplitude":
                q["pih"]["amp"] = value
            if key == "readout_amplitude":
                ratio = value / q["read"]["amp"]
                q["read"]["amp"] = value
                q["read"]["ramp"] *= ratio
            if key == "z_bias":
                limits = self.profile.get("zpa_limits")
                if not limits or not limits[0] <= value <= limits[1]:
                    raise ValueError("ZPA更新需先配置经设备方确认的zpa_limits")
                if self.profile.get("avoid_zero_zpa") and abs(value) < 1e-12:
                    raise ValueError("本次运行避免接受ZPA=0")
                q["read"]["zpa"] = value
        return q

    def workflow_status(self, current_experiment=None):
        if self.full_route_active:
            return self.route.context()
        required = self.profile.get("required_experiments", [])
        if any(tool not in TOOLS for tool in required):
            raise ValueError("必做实验配置含未知实验")
        measured = set()
        drive_tools = set(TOOLS) - {"sq.s21", "sq.s21_power2d", "sq.s21_zpa2d"}
        for record in self.history:
            updates = record["label"].get("calibrated_parameters", {})
            previous = record.get("parameters_before", {}).get("z_bias")
            bias_changed = "z_bias" in updates and updates["z_bias"] != previous
            if bias_changed:
                measured.difference_update(drive_tools)
            if not bias_changed or record["experiment"] not in drive_tools:
                measured.add(record["experiment"])
        if current_experiment:
            measured.add(current_experiment)
        return {"required_experiments": required, "measured_experiments": sorted(measured),
                "missing_experiments": [tool for tool in required if tool not in measured],
                "meaning": "实验覆盖，不是独立校准通过；读出ZPA改变后需重新评估下游实验"}

    def decision_context(self):
        if self.pending is None or not (self.pending / "analysis.json").exists():
            raise ValueError("没有完整实验可供决策")
        request = json.loads((self.pending / "request.json").read_text())
        analysis = json.loads((self.pending / "analysis.json").read_text())
        workflow = self.workflow_status(request['tool'])
        if self.full_route_active and request.get('stage_id'):
            preview = copy.deepcopy(self.route)
            preview.record_attempt(request['stage_id'], str(self.pending.relative_to(self.directory)), accepted=False)
            workflow['after_current'] = preview.context()
        from .input_summary import compact_physical_context
        return compact_physical_context({"schema_version": "cloud-observation-2", "target": self.target,
                "workflow_version": WORKFLOW_VERSION if self.full_route_active else None,
                "current_stage_id": request.get('stage_id'),
                "parameter_revision": request.get('parameter_revision', 0),
                "experiment": request["tool"], "parameters_before": request["parameters"],
                "parameter_status_before": request.get("parameter_status_before", {}),
                "analysis": decision_analysis(analysis),
                "workflow": workflow,
                "history": copy.deepcopy(self.history[-8:]),
                "raw_reference": str(self.pending.relative_to(self.directory)), "scan": request["scan"]})

    def review(self, label: dict, *, source="human", model=None):
        if source not in {"human", "model"} or (source == "model" and not model):
            raise ValueError("标签来源必须明确，模型标签必须带模型标识")
        if self.pending is None:
            raise ValueError("没有待审核实验")
        from .training_contract import LABEL_KEYS
        if set(label) != LABEL_KEYS or type(label["calibration_success"]) is not bool:
            raise ValueError("人工判断必须包含全部六个协议字段，成功状态必须为true/false")
        if not isinstance(label["calibration_reason"], str) or not label["calibration_reason"].strip():
            raise ValueError("人工必须填写判断原因")
        if label["next_action"] not in NEXT_ACTIONS or label["next_experiment"] not in (*TOOLS, "FINISH", "ESCALATE_HARDWARE_REVIEW"):
            raise ValueError("下一动作或实验不合法")
        action, experiment = label["next_action"], label["next_experiment"]
        if (action == "finish") != (experiment == "FINISH") or ((action in {"escalate_human", "discard_record"}) != (experiment == "ESCALATE_HARDWARE_REVIEW")):
            raise ValueError("下一动作与终止实验名称不一致")
        scan = label["next_experiment_parameters"]
        if not isinstance(scan, dict) or (experiment not in TOOLS and scan):
            raise ValueError("实验参数必须为对象，终止动作参数须为空")
        if not label["calibration_success"] and label["calibrated_parameters"]:
            raise ValueError("本模式下失败记录不提交参数；请填写空对象")
        candidate = self.candidate_parameters(label["calibrated_parameters"])
        if not (self.pending / "analysis.json").exists():
            raise ValueError("采集未完整返回：保留失败证据，使用 /abandon 结束本次，不导出训练答案")
        request = json.loads((self.pending / "request.json").read_text())
        analysis = json.loads((self.pending / "analysis.json").read_text())
        validate_cloud_label(label, request['tool'])
        next_route = copy.deepcopy(self.route)
        if self.full_route_active:
            next_route = self.route.after_review(request.get('stage_id'), str(self.pending.relative_to(self.directory)),
                label, self.state, zpa_scope=self.profile.get('zpa_scope', 'readout_window'))
        if not self.full_route_active and source == "model" and action == "finish" and self.workflow_status(request["tool"])["missing_experiments"]:
            raise ValueError("本次必做实验尚未覆盖，不能提交结束；可明确升级人工")
        if source == "model":
            update_status = validate_model_updates(request["tool"], analysis, label["calibrated_parameters"])
        else:
            update_status = {name: {"status": "human_reviewed", "independently_verified": False}
                             for name in label["calibrated_parameters"]}
        if action in {"repeat_same", "repeat_modified"} and experiment != request["tool"]:
            raise ValueError("重测动作必须指向当前实验")
        if experiment in TOOLS:
            next_plan = build_plan(experiment, candidate, scan, zpa_limits=self.profile.get("zpa_limits"))
            if len(next_plan) > self.profile.get("max_jobs_per_experiment", 500):
                raise ValueError("下一实验超过任务上限，不能作为有效标签提交")
            if self.profile.get("avoid_zero_zpa") and any(abs(point.coordinates.get("z_bias", 1)) < 1e-12 for point in next_plan):
                raise ValueError("下一实验包含ZPA=0，不符合本次约束")
        # Domain context is frozen before adding the current human answer.
        context = self.decision_context()
        tools = cloud_decision_tools()
        # Cloud scan names differ from simulator names. Keep six answer fields
        # but publish that distinction, rather than silently mislabeling units.
        example = {"tools": tools, "messages": [
            {"role": "system", "content": "根据真机实验分析、working_decision、参数状态和历史，调用submit_calibration_decision。允许采用有证据的暂用参数继续；calibration_success表示本次可工作/诊断接受，不代表独立最终校准。没有可用新参数可保留现有设置继续诊断。幅度为平台实际单位，禁止冒充dBm。"},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)},
            {"role": "assistant", "tool_calls": [{"id": "call_calibration", "type": "function",
              "function": {"name": DECISION_TOOL_NAME, "arguments": json.dumps(label, ensure_ascii=False, allow_nan=False)}}]},
        ]}
        example.update(schema_version='qcal-cloud-training-v1', session_id=self.directory.name,
                       record_id=f'{self.directory.name}-{len(self.history)+1:04d}',
                       device_id=self.backend_name, qubit_id=f'Q{self.qubit_id}',
                       step_index=len(self.history)+1, experiment=request['tool'],
                       target=self.target, workflow_version=WORKFLOW_VERSION if self.full_route_active else None,
                       current_stage_id=request.get('stage_id'), review_source=source, teacher_model=model,
                       parallel_tool_calls=False)
        write_json(self.pending / ("human_review.json" if source == "human" else "model_review.json"), label)
        write_json(self.pending / "parameters_after.json", self.state | label["calibrated_parameters"])
        status_after = self.parameter_status | update_status
        write_json(self.pending / "parameter_status_after.json", status_after)
        index = len(self.history) + 1
        write_json(self.pending / "review_provenance.json", {
            "source": source, "model": model, "reviewed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "schema_version": "cloud-decision-1", "target": self.target,
            "parameter_update_status": update_status,
            "warning": "标签非独立硬件验收；模型标签未经人工验证；同会话不得跨训练测试划分。",
        })
        if action != "discard_record":
            destination = self.directory / ("dataset" if source == "human" else "dataset_model")
            destination.mkdir(exist_ok=True)
            write_json(destination / f"{index:04d}.json", example)
        self.qubit = candidate
        self.route = next_route
        self.state.update(label["calibrated_parameters"])
        self.parameter_status = status_after
        self.history.append({"experiment": request["tool"], "label": copy.deepcopy(label),
                             "stage_id": request.get('stage_id'),
                             "parameters_before": copy.deepcopy(request["parameters"]),
                             "parameter_update_status": copy.deepcopy(update_status),
                             "raw_reference": context["raw_reference"], "source": source, "model": model})
        if any(status["status"] == "provisional" for status in update_status.values()):
            print("暂用参数已生效，可继续下一实验；尚未最终验收：", label["calibrated_parameters"])
        write_json(self.directory / "current_parameters.json", self.qubit)
        self.pending = None
        self.save()
