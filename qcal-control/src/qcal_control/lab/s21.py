"""S21：扫描读取频率，测读取腔响应。

    s21(s, "q3_7", freq=np.linspace(6.70, 6.90, 101))

每个频点：把比特的读取频率 fread 设为该点，读取微波源本振 fc_read 跟随移动
（保持边带 fread - fc_read 不变），比特保持在 |0>，做 stats 次读取后取平均。
记录 |S21|(dB) = 20*log10(平均幅度) - 读取功率，以及幅度、相位、I、Q、离散度。
腔频附近 |S21| 出现谷，打印并在图中标出幅度最小处的频率。
"""

import matplotlib.pyplot as plt
import numpy as np
import ray
from lqcs.dataking.run_experiment import run_circuits_remote
from sequencer.circuit import Circuit

from common import (
    add_readout,
    align_shared_hardware,
    build_registry,
    connect,
    iq_stats,
    load_wiring,
    new_dataset,
)


def s21(s, qubit: str, freq, stats: int = 1000, do_plot: bool = True) -> dict:
    """扫描读取频率，测读取腔响应。

    参数：
        s: 样品（RegistryWrapper，config.py 中已加载）
        qubit: 比特名，如 "q3_7"
        freq: 读取频率列表，GHz（与 Registry 中 fread 单位一致）
        stats: 每个频点的读取次数
        do_plot: 测完是否画图

    返回 dict：dataset（数据集名）、data（每行 [freq, |S21|, 幅度, 相位, I, Q, 离散度]）、
    f_min（幅度最小处的频率）。
    """
    connect()
    reg = build_registry(s)
    wiring = load_wiring()
    freq = np.asarray(freq, dtype=float)
    power = reg[qubit]["ReadIn"]["power"]  # dBm
    sideband = reg[qubit]["fread"] - reg[qubit]["fc_read"]

    # 只读取不加门的线路；扫描时线路不变，只改 reg
    c = Circuit()
    add_readout(c, reg, [qubit])

    dv, name = new_dataset(
        s,
        f"{qubit}: S21",
        [("freq", "GHz")],
        [
            ("|S21|", "", "dB"),
            ("Amplitude", "", ""),
            ("Phase", "", ""),
            ("I", "", ""),
            ("Q", "", ""),
            ("Deviation", "", ""),
        ],
        stats=stats,
        power=power,
        sideband=sideband,
    )

    rows = []
    for f in freq:
        reg[qubit]["fread"] = f
        reg[qubit]["fc_read"] = f - sideband
        align_shared_hardware(reg, qubit, wiring)

        data = ray.get(run_circuits_remote.remote([c], reg=reg, stats=stats))[0]
        amp, phase, i_mean, q_mean, deviation = iq_stats(data, qubit)
        row = [f, 20 * np.log10(amp + 1e-10) - power, amp, phase, i_mean, q_mean, deviation]
        dv.add([row])  # 逐点写入
        rows.append(row)

    rows = np.array(rows)
    f_min = freq[int(np.argmin(rows[:, 2]))]
    print("saved:", name)
    print(f"{qubit}: 幅度最小处 freq = {f_min:.5f} GHz")
    if do_plot:
        plot(rows, f_min, name)
    return {"dataset": name, "data": rows, "f_min": f_min}


def plot(rows: np.ndarray, f_min: float, title: str) -> None:
    """上：|S21|(dB)，下：相位（已解卷绕）；竖虚线标出幅度最小处。"""
    freq = rows[:, 0]
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 5.5))
    ax1.plot(freq, rows[:, 1], ".-")
    ax1.set_ylabel("|S21| (dB)")
    ax2.plot(freq, np.unwrap(rows[:, 3]), ".-", color="tab:orange")
    ax2.set_ylabel("Phase (rad)")
    ax2.set_xlabel("freq (GHz)")
    for ax in (ax1, ax2):
        ax.axvline(f_min, color="k", ls="--", lw=1)
        ax.grid(alpha=0.3)
    ax1.set_title(f"{title}\nmin at {f_min:.5f} GHz")
    fig.tight_layout()
    plt.show()
