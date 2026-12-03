"""Spectroscopy：扫描 XY 驱动频率，找比特频率 f10。

    spectroscopy(s, "q3_7", freq=np.linspace(5.2, 5.5, 151))
    spectroscopy(s, "q3_7", freq=np.linspace(5.3, 5.4, 101), spec_amp=0.1)  # 弱驱动，谱线更窄

每个频点：比特 f10 设为该点，XY 本振 fc = f10 - sb_freq（默认 sb_freq=0，本振跟随扫描频率），
施加一段长 spec_len、幅度 spec_amp 的平顶（Flattop）XY 驱动，驱动期间可加 zpa 的 Z 偏置，
随后读取。驱动频率对上 f10 时比特被激发，读取信号偏离基线。
记录：幅度、相位、I、Q、离散度、P1（P1 用 Registry 中的判别器，判别器未标定时仅作参考）。
峰位取 IQ 平均值离整条扫描中位数最远的频点，不依赖判别器。

驱动太强时谱线会展宽。calculate_spec_amp 给出"整段驱动恰好转过 π"的幅度，可作弱驱动参考。

Circuit 中没有平顶驱动这种门，本例用 sequencer 的 Sequence 直接按时间摆放脉冲，
再交给 lqcs 的 run_sequences_remote 执行（用法与 run_circuits_remote 相同）。
"""

import matplotlib.pyplot as plt
import numpy as np
import ray
from lqcs.dataking.run_experiment import run_sequences_remote
from sequencer.sequence import Sequence, sq_operation

from common import (
    add_readout_sequence,
    align_shared_hardware,
    build_registry,
    connect,
    iq_stats,
    load_wiring,
    new_dataset,
    p1,
)


def calculate_spec_amp(spec_len: float, pi_len: float, pi_amp: float) -> float:
    """平顶驱动幅度：使长 spec_len 的整段驱动转过 π（与高斯 π 脉冲面积相同）。

    pi_len、pi_amp 取比特 PiGate 的 length、amp，例如：
        calculate_spec_amp(1000.0, s["q3_7"]["PiGate"]["length"], s["q3_7"]["PiGate"]["amp"])
    """
    omega = 1 / 2 / spec_len
    sigma = pi_len / 2 / np.sqrt(8 * np.log(2))
    return 2 * omega * (sigma * np.sqrt(2 * np.pi)) * pi_amp


def build_sequence(reg, qubit: str, spec_len: float, spec_amp: float, zpa: float) -> Sequence:
    """平顶 XY 驱动（同时加 Z 偏置 zpa）→ 读取。时间单位 ns，从 0 开始。"""
    seq = Sequence()
    start = 0.0
    xy_end = sq_operation.xy_flat_top_drive(
        seq, reg[qubit], start=start, amp=spec_amp, length=spec_len, w=2.0
    )
    sq_operation.z_gate(seq, reg[qubit], start, zpa, xy_end - start)
    add_readout_sequence(seq, reg, [qubit], xy_end)
    return seq


def spectroscopy(
    s,
    qubit: str,
    freq,
    spec_len: float = 1000.0,
    spec_amp: float = 1.0,
    sb_freq: float | None = 0.0,
    zpa: float = 0.0,
    stats: int = 1000,
    do_plot: bool = True,
) -> dict:
    """扫描 XY 驱动频率，找 f10。

    参数：
        s: 样品（RegistryWrapper，config.py 中已加载）
        qubit: 比特名，如 "q3_7"
        freq: 驱动频率列表，GHz（与 Registry 中 f10 单位一致）
        spec_len: 驱动长度，ns
        spec_amp: 驱动幅度（与 PiGate.amp 同单位）
        sb_freq: 边带 f10 - fc，GHz；0 表示本振跟随扫描频率；None 表示保持 Registry 中当前的边带
        zpa: 驱动期间加在该比特上的 Z 偏置
        stats: 每个频点的读取次数
        do_plot: 测完是否画图

    返回 dict：dataset、data（每行 [freq, 幅度, 相位, I, Q, 离散度, P1]）、f_peak（峰位）。
    """
    connect()
    reg = build_registry(s)
    wiring = load_wiring()
    freq = np.asarray(freq, dtype=float)
    if sb_freq is None:
        sb_freq = reg[qubit]["f10"] - reg[qubit]["fc"]

    dv, name = new_dataset(
        s,
        f"{qubit}: Spectroscopy",
        [("freq", "GHz")],
        [
            ("Amplitude", "", ""),
            ("Phase", "", ""),
            ("I", "", ""),
            ("Q", "", ""),
            ("Deviation", "", ""),
            ("P1", "", ""),
        ],
        stats=stats,
        spec_len=spec_len,
        spec_amp=spec_amp,
        sb_freq=sb_freq,
        zpa=zpa,
    )

    rows = []
    for f in freq:
        reg[qubit]["f10"] = f
        reg[qubit]["fc"] = f - sb_freq
        align_shared_hardware(reg, qubit, wiring)

        # 序列在构建时读入 f10、fc，所以每个频点重新构建
        seq = build_sequence(reg, qubit, spec_len, spec_amp, zpa)
        data = ray.get(run_sequences_remote.remote([seq], reg=reg, stats=stats))[0]
        row = [f, *iq_stats(data, qubit), p1(data, reg, qubit)]
        dv.add([row])  # 逐点写入
        rows.append(row)

    rows = np.array(rows)
    iq_mean = rows[:, 3] + 1j * rows[:, 4]
    baseline = np.median(iq_mean.real) + 1j * np.median(iq_mean.imag)
    f_peak = freq[int(np.argmax(np.abs(iq_mean - baseline)))]
    print("saved:", name)
    print(f"{qubit}: 峰位 f10 ≈ {f_peak:.5f} GHz")
    if do_plot:
        plot(rows, f_peak, name)
    return {"dataset": name, "data": rows, "f_peak": f_peak}


def plot(rows: np.ndarray, f_peak: float, title: str) -> None:
    """上：幅度，下：P1；竖虚线标出峰位。"""
    freq = rows[:, 0]
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 5.5))
    ax1.plot(freq, rows[:, 1], ".-")
    ax1.set_ylabel("Amplitude")
    ax2.plot(freq, rows[:, 6], ".-", color="tab:red")
    ax2.set_ylabel("P1")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel("freq (GHz)")
    for ax in (ax1, ax2):
        ax.axvline(f_peak, color="k", ls="--", lw=1)
        ax.grid(alpha=0.3)
    ax1.set_title(f"{title}\npeak at {f_peak:.5f} GHz")
    fig.tight_layout()
    plt.show()
