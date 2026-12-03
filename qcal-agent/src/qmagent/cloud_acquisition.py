"""LQCloud acquisition plans. No network calls occur while building a plan.

Frequencies are absolute Hz in the Agent and IF GHz in the SDK. Pulse amplitudes
remain SDK amplitudes; no simulated amplitude normalization is applied.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from .full_route import CLOUD_TOOLS as TOOLS, CLOUD_SCAN_KEYS


@dataclass
class Point:
    sequence: Any
    coordinates: dict
    role: str = "signal"


def target_name(text: str) -> tuple[str, int]:
    import re
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_-]{0,40})_[Qq](\d+)", text)
    if not match:
        raise ValueError("目标格式应为 MQ02_Q0")
    return match[1], int(match[2])


def build_plan(tool: str, qubit: dict, scan: dict, *, zpa_limits=None) -> list[Point]:
    """Build every sequence before asking for paid execution confirmation.

    ZPA needs an explicitly configured device range. Randomized XEB is built
    from actual pulse sequences and ideal probabilities, never a cached device
    fidelity or a simulator proxy; its physical conventions need device checks.
    """
    from lqcloud.sequence import Sequence, gate_seqs as gates

    if tool not in TOOLS:
        raise ValueError("未知实验")
    options = CLOUD_SCAN_KEYS
    if set(scan) - options[tool]:
        raise ValueError(f"该实验不支持这些扫描字段：{sorted(set(scan) - options[tool])}")

    def count(key, default):
        value = scan.get(key, default)
        if type(value) is not int or not 5 <= value <= 501:
            raise ValueError(f"{key} 必须是5–501的整数")
        return value

    def number(key, default):
        value = scan.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
            raise ValueError(f"{key} 必须为有限数值")
        return float(value)

    def pulse(q, operations, coordinates, role="signal"):
        sequence, end = Sequence(), 0.0
        for gate, delay_ns, amplitude, phase in operations:
            end += delay_ns
            if gate:
                end = gates.xy_gate(sequence, q, start=end, gate_name=gate, amp=amplitude, phase=phase)
        gates.measure_ring_flattop(sequence, q, start=end)
        if end + q["read"]["length"] + q["read"]["rlength"] + 6000 > 100000:
            raise ValueError("计划超过100 μs波形长度；缩短延迟或联系平台。")
        return Point(sequence, coordinates, role)

    pi = float(qubit["pi"]["amp"])
    if not 0 < pi <= 3.2:
        raise ValueError("平台 pi 幅度无效")
    refs = [pulse(qubit, [("pi", 0, 0.0, 0)], {}, "reference_0"),
            pulse(qubit, [("pi", 0, None, 0)], {}, "reference_1")]
    if tool == "sq.iqraw":
        return refs
    points = []
    if tool == "sq.xeb":
        maximum = scan.get("max_depth", 32)
        depth_count = scan.get("depth_points", 5)
        circuits = scan.get("circuits_per_depth", 16)
        seed = scan.get("seed", 20261015)
        if any(type(v) is not int for v in (maximum, depth_count, circuits, seed)) or not (8 <= maximum <= 256 and 5 <= depth_count <= 32 and 16 <= circuits <= 512 and seed >= 0):
            raise ValueError("XEB深度8–256，深度数5–32，每深度线路16–512，seed为非负整数")
        rng = np.random.default_rng(seed)
        depths = np.unique(np.rint(np.geomspace(1, maximum, depth_count)).astype(int))
        if len(depths) < 5:
            raise ValueError("XEB需要至少五个不同深度")
        for depth in depths:
            for circuit in range(circuits):
                phases = rng.choice([0, np.pi / 2, np.pi, 3 * np.pi / 2], size=depth)
                ideal = np.array([1, 0], dtype=complex)
                for phase in phases:
                    rotation = np.array([[1, -1j * np.exp(-1j * phase)],
                                         [-1j * np.exp(1j * phase), 1]]) / np.sqrt(2)
                    ideal = rotation @ ideal
                operations = [("pih", 0, None, float(phase)) for phase in phases]
                points.append(pulse(qubit, operations, {"depth": int(depth), "circuit": circuit,
                    "seed": seed, "phases_rad": phases.tolist(), "ideal_p1": float(abs(ideal[1])**2)}))
        return refs + points
    if tool.startswith("sq.s21") or tool == "sq.spectroscopy":
        spectroscopy = tool == "sq.spectroscopy"
        carrier = qubit["fc" if spectroscopy else "fc_read"]
        initial = (carrier + qubit["df_10" if spectroscopy else "df_read"]) * 1e9
        center = number("frequency_center_hz", initial)
        span = number("frequency_span_hz", 20e6)
        if span <= 0 or span > 300e6 or center <= span / 2:
            raise ValueError("扫描频率范围无效")
        default_points = 21 if tool in {"sq.s21_power2d", "sq.s21_zpa2d", "sq.s21_df"} else 101
        frequencies = np.linspace(center - span / 2, center + span / 2, count("frequency_points", default_points))
        rows = [None]
        if tool == "sq.s21_power2d":
            rows = scan.get("amplitude_values", np.geomspace(qubit["read"]["amp"] / 2, qubit["read"]["amp"], 5).tolist())
            if not isinstance(rows, list) or not 2 <= len(rows) <= 81:
                raise ValueError("amplitude_values 需为2–81个读出幅度")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 < x <= 3.2 for x in rows):
                raise ValueError("读出幅度须在 (0, 3.2] 内；实际设备适用范围仍需实验人员确认")
            if any(b <= a for a, b in zip(rows, rows[1:])):
                raise ValueError("amplitude_values 必须递增")
        if tool == "sq.s21_zpa2d":
            if not zpa_limits or len(zpa_limits) != 2:
                raise ValueError("尚未配置设备 ZPA 范围：在 cloud_config.json 中填写经设备方确认的 zpa_limits")
            bias = number("zpa_center", qubit["read"].get("zpa", 0.0))
            width = number("zpa_span", 0.1)
            rows = np.linspace(bias - width / 2, bias + width / 2, count("zpa_points", 21)).tolist()
            if width <= 0 or rows[0] < zpa_limits[0] or rows[-1] > zpa_limits[1]:
                raise ValueError("ZPA 扫描超出确认范围")
        for row in rows:
            for pair_id, frequency in enumerate(frequencies):
                q = copy.deepcopy(qubit)
                q["df_10" if spectroscopy else "df_read"] = float(frequency / 1e9 - carrier)
                if abs(q["df_10" if spectroscopy else "df_read"]) > 0.45:
                    raise ValueError("扫描超过本接口 ±450 MHz IF 限制；需确认载频设置")
                coords = {"frequency_hz": float(frequency)}
                if tool == "sq.s21_power2d":
                    ratio = row / q["read"]["amp"]
                    q["read"]["amp"] = row
                    q["read"]["ramp"] *= ratio
                    coords["readout_amplitude"] = row
                if tool == "sq.s21_zpa2d":
                    q["read"]["zpa"] = row
                    coords["z_bias"] = row
                # Fixed-duration weak drive for spectroscopy; accepted pi amplitude
                # is not silently changed in session state.
                if spectroscopy:
                    q["pi"]["length"] = 1000.0
                    operations = [("pi", 0, min(pi / 20, 0.05), 0)]
                else:
                    operations = []
                if tool == "sq.s21_df":
                    for prepared_state in (0, 1):
                        points.append(pulse(q, [("pi", 0, None if prepared_state else 0., 0)],
                                            coords | {"pair_id": pair_id, "prepared_state": prepared_state}))
                else:
                    points.append(pulse(q, operations, coords))
        return (refs if spectroscopy else []) + points
    if tool == "sq.piamp":
        low = number("amplitude_min", 0.0)
        high = number("amplitude_max", min(2.2 * pi, 3.2))
        if not 0 <= low < high <= 3.2:
            raise ValueError("Rabi幅度范围必须在[0,3.2]内")
        for amplitude in np.linspace(low, high, count("amplitude_points", 61)):
            points.append(pulse(qubit, [("pi", 0, float(amplitude), 0)], {"amplitude": float(amplitude)}))
    else:
        maximum = number("delay_max_us", 12 if tool == "sq.ramsey_df" else 80)
        if not 0 < maximum <= 90:
            raise ValueError("延迟范围必须为 (0,90] μs")
        detuning = number("programmed_detuning_mhz", 0.3) if tool == "sq.ramsey_df" else 0
        for delay in np.linspace(0, maximum, count("delay_points", 81)):
            coords = {"delay_us": float(delay)}
            if tool == "sq.t1":
                points.append(pulse(qubit, [("pi", 0, None, 0), (None, delay * 1000, None, 0)], coords))
            elif tool == "sq.t2_echo":
                ops = [("pih", 0, None, 0), ("pi", delay * 500, None, np.pi / 2), ("pih", delay * 500, None, 0)]
                points.append(pulse(qubit, ops, coords))
            else:
                for phase in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
                    ops = [("pih", 0, None, 0), ("pih", delay * 1000, None, float(phase + 2 * np.pi * detuning * delay))]
                    points.append(pulse(qubit, ops, coords | {"phase_rad": phase, "programmed_detuning_mhz": detuning}))
    return refs + points
