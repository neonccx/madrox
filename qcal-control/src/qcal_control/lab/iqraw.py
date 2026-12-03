"""IQRaw：采集 |0>、|1> 的单发 IQ，标定读取判别器。

    iqraw(s, "q3_7")               # 只测量、分析、画图
    iqraw(s, "q3_7", update=True)  # 并把判别器写回 Registry（piamp、spectroscopy 的 P1 依赖它）

把比特分别制备在 |0>（不加门）和 |1>（X 门），各做 stats 次单发读取，记录每一发的 I/Q。
两团点分别求中心，按离哪个中心近判 0/1，得到读取保真度 F0、F1。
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
    iq,
    load_wiring,
    new_dataset,
)

STATES = ["0", "1"]  # 制备态


def build_circuits(reg, qubits: list) -> list:
    """每个制备态一条线路：|0> 不加门，|1> 加 X 门，然后读取。"""
    circuits = []
    for state in STATES:
        c = Circuit()
        c.append(gate.Barrier(tuple(qubits)))
        if state == "1":
            for q in qubits:
                c.append(gate.X(q))
        add_readout(c, reg, qubits)
        circuits.append(c)
    return circuits


def iqraw(s, qubits, stats: int = 3000, update: bool = False, do_plot: bool = True) -> dict:
    """采集 |0>、|1> 单发 IQ，标定判别器。

    参数：
        s: 样品（RegistryWrapper，config.py 中已加载）
        qubits: 比特名或比特名列表，如 "q3_7" 或 ["q3_7", "q3_5"]（多个比特同时测）
        stats: 每个制备态的单发次数
        update: True 时把判别器写回 Registry：discriminator 下的 center0、center1、
            threshold（0.5，即两中心中点）、measure_f0、measure_f1
        do_plot: 测完是否画 IQ 散点图

    返回 dict：dataset，以及每个比特一项 {比特: {"center0", "center1", "F0", "F1"}}。
    """
    connect()
    qubits = [qubits] if isinstance(qubits, str) else list(qubits)
    reg = build_registry(s)
    align_shared_hardware(reg, qubits[0], load_wiring())

    # 一次下发两条线路，返回列表，每条线路一个 {比特名: 数组[stats, 读取窗口数, 2(I/Q)]}
    # 也可在本进程同步执行：
    #     from lqcs.dataking.run_experiment import run_circuits
    #     results = run_circuits(circuits, reg=reg, stats=stats)
    circuits = build_circuits(reg, qubits)
    results = ray.get(
        run_circuits_remote.remote(circuits, reg=reg, stats=stats, correctZ=False, correctX=False)
    )

    # 存数据：每行 [单发序号, 各比特各制备态的 I, Q ...]
    dv, name = new_dataset(
        s,
        f"{', '.join(qubits)}: IQRaw",
        [("stats", "")],
        [(axis, f"{q} {state}", "") for q in qubits for state in STATES for axis in ("Is", "Qs")],
        stats=stats,
        qubits=qubits,
    )
    columns = [np.arange(stats)]
    for q in qubits:
        for data in results:  # 与 STATES 顺序一致
            shots = iq(data, q)
            columns += [shots.real, shots.imag]
    dv.add(np.vstack(columns).T)
    print("saved:", name)

    # 分析：最近中心判别
    out = {"dataset": name}
    for q in qubits:
        iq0, iq1 = iq(results[0], q), iq(results[1], q)
        c0, c1 = iq0.mean(), iq1.mean()
        f0 = float(np.mean(np.abs(iq0 - c0) < np.abs(iq0 - c1)))  # 制备 0 判为 0 的概率
        f1 = float(np.mean(np.abs(iq1 - c1) < np.abs(iq1 - c0)))  # 制备 1 判为 1 的概率
        print(f"{q}: center0={c0:.4g}, center1={c1:.4g}, F0={f0:.3f}, F1={f1:.3f}")
        out[q] = {"center0": c0, "center1": c1, "F0": f0, "F1": f1}

    if update:
        for q in qubits:
            r = out[q]
            disc = s[q]["discriminator"]  # 写入 Registry 数据库
            disc["center0"] = [float(r["center0"].real), float(r["center0"].imag)]
            disc["center1"] = [float(r["center1"].real), float(r["center1"].imag)]
            disc["threshold"] = 0.5
            disc["measure_f0"] = r["F0"]
            disc["measure_f1"] = r["F1"]
            print(f"{q}: 判别器已写入 Registry")

    if do_plot:
        plot(results, out, qubits, name)
    return out


def plot(results: list, out: dict, qubits: list, title: str) -> None:
    """每个比特一张 IQ 散点图：|0>、|1> 两团点，叉号为中心，虚线为两中心的中垂线（判别边界）。"""
    fig, axes = plt.subplots(1, len(qubits), figsize=(5 * len(qubits), 4.6), squeeze=False)
    for ax, q in zip(axes[0], qubits):
        c0, c1 = out[q]["center0"], out[q]["center1"]
        for data, state, color in zip(results, STATES, ("tab:blue", "tab:red")):
            shots = iq(data, q)
            ax.scatter(shots.real, shots.imag, s=2, alpha=0.3, color=color, label=f"|{state}>")
        for c, state in ((c0, "0"), (c1, "1")):
            ax.plot(c.real, c.imag, "kx", ms=10, mew=2)
            ax.annotate(f" c{state}", (c.real, c.imag))
        mid, d = (c0 + c1) / 2, (c1 - c0) * 1j  # 中垂线方向
        ax.axline(
            (mid.real, mid.imag), (mid.real + d.real, mid.imag + d.imag), color="k", ls="--", lw=1
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.set_title(f"{q}  F0={out[q]['F0']:.3f}  F1={out[q]['F1']:.3f}")
        ax.legend(markerscale=5, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
