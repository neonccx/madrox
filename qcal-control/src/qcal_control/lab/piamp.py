"""piAmp：扫描 π 脉冲幅度（Rabi），测激发概率 P1。

    piamp(s, "q3_7", np.linspace(0.0, 3.0, 31))

每个幅度点：把各比特 PiGate.amp 设为该值，线路为 X 门 + 读取，
用 Registry 中的判别器（先用 iqraw 标定）把单发判为 0/1，得到 P1。
P1 随幅度按 sin² 变化，第一个峰对应 π 脉冲幅度；打印并在图中标出 P1 最大处的幅度
（粗估；扫描范围超过一个周期时最大处不一定是第一个峰，请看图确认）。
"""

import matplotlib.pyplot as plt
import numpy as np
import ray
from lqcs.dataking.run_experiment import run_circuits_remote
from sequencer.circuit import Circuit, gate

from common import (
    add_readout,
    align_shared_hardware,
    build_registry,
    connect,
    load_wiring,
    new_dataset,
    p1,
)


def piamp(s, qubits, amps, stats: int = 1000, do_plot: bool = True) -> dict:
    """扫描 π 脉冲幅度，测 P1。

    参数：
        s: 样品（RegistryWrapper，config.py 中已加载）
        qubits: 比特名或比特名列表，如 "q3_7" 或 ["q3_7", "q3_5"]（多个比特同时扫）
        amps: PiGate.amp 扫描列表（与 Registry 中的单位一致）；给一个数时扫 0 到该值共 21 点
        stats: 每个幅度点的读取次数
        do_plot: 测完是否画图

    返回 dict：dataset、amps、P1（数组[点数, 比特数]）、best（{比特: P1 最大处幅度}）。
    """
    connect()
    qubits = [qubits] if isinstance(qubits, str) else list(qubits)
    amps = np.linspace(0.0, amps, 21) if np.isscalar(amps) else np.asarray(amps, dtype=float)
    reg = build_registry(s)
    wiring = load_wiring()

    c = Circuit()
    for q in qubits:
        c.append(gate.X(q))  # X 门的幅度取自 reg[q]["PiGate"]["amp"]
    add_readout(c, reg, qubits)

    dv, name = new_dataset(
        s,
        f"{', '.join(qubits)}: PiPulse amp",
        [("piAmp", "")],
        [("P1", q, "") for q in qubits],
        stats=stats,
    )

    p1s = []
    for amp in amps:
        for q in qubits:
            reg[q]["PiGate"]["amp"] = amp
        align_shared_hardware(reg, qubits[0], wiring)

        data = ray.get(run_circuits_remote.remote([c], reg=reg, stats=stats))[0]
        row = [p1(data, reg, q) for q in qubits]
        dv.add([[amp, *row]])  # 逐点写入
        p1s.append(row)

    p1s = np.array(p1s)
    best = {q: amps[int(np.argmax(p1s[:, i]))] for i, q in enumerate(qubits)}
    print("saved:", name)
    for q, amp in best.items():
        print(f"{q}: P1 最大处 piAmp = {amp:.4f}")
    if do_plot:
        plot(amps, p1s, qubits, best, name)
    return {"dataset": name, "amps": amps, "P1": p1s, "best": best}


def plot(amps: np.ndarray, p1s: np.ndarray, qubits: list, best: dict, title: str) -> None:
    """每个比特一条 P1 - piAmp 曲线，竖虚线标出 P1 最大处。"""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, q in enumerate(qubits):
        (line,) = ax.plot(amps, p1s[:, i], ".-", label=f"{q} (max at {best[q]:.4f})")
        ax.axvline(best[q], color=line.get_color(), ls="--", lw=1)
    ax.set_xlabel("piAmp")
    ax.set_ylabel("P1")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    plt.show()
