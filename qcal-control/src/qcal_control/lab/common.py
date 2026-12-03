"""各测量函数共用的工具（只依赖 lqcs、sequencer-qc、numpy、ray）。"""

import numpy as np
import ray
import sequencer
from lqcs import system_config
from lqcs.utils.data_interface import get_data_vault, get_registry
from lqcs.utils.registry_wrapper2 import RegistryWrapper
from sequencer.circuit import Circuit, gate
from sequencer.sequence import Sequence, measure_operation, sq_operation


def connect() -> None:
    """连接 Ray 集群（地址、命名空间由本机 lqcs 系统配置决定）；已连接时什么也不做。"""
    if not ray.is_initialized():
        ray.init(**system_config.get_ray_init_kwargs())


def build_registry(sample: RegistryWrapper) -> sequencer.Registry:
    """把样品目录下 config 列出的所有器件参数拷贝成 sequencer.Registry。

    这是本地拷贝：扫描时直接改它（如 reg["q1"]["fread"] = ...），只影响本次实验，
    不会写回 Registry 数据库。config 的作用和设置方法见 README.md。
    """
    names = list(sample["config"])
    return sequencer.Registry([sample[name].copy() | {"__name__": name} for name in names])


def load_wiring() -> dict:
    """读取接线表："DAC 通道" -> "微波源"（Registry 中 ["", "Servers", "Setup"] 的 wiring_v1）。"""
    srv = get_registry()
    srv.cd(["", "Servers", "Setup"])
    return dict(srv.get("wiring_v1")[1])


def align_shared_hardware(reg: sequencer.Registry, target: str, wiring: dict) -> None:
    """共用同一台微波源或同一块 ADC 的器件，本振频率和采集起点必须一致。

    统一取 target 的设置。每个扫描点改完 reg 之后、运行之前调用一次。
    """
    groups: dict = {}
    devices = [reg[target]] + [d for d in reg if d["__name__"] != target]
    for dev in devices:
        channels = dev["channels"]
        if "xy" in channels:
            groups.setdefault(("fc", wiring[" ".join(channels["xy"])]), []).append(dev)
        if "readin" in channels:
            groups.setdefault(("fc_read", wiring[" ".join(channels["readin"])]), []).append(dev)
        if "readout" in channels:
            groups.setdefault(("adc_start", channels["readout"][0]), []).append(dev)

    for (field, _), members in groups.items():
        first = members[0]
        for dev in members[1:]:
            if field == "adc_start":
                dev["timing"]["adc_start"] = first["timing"]["adc_start"]
            else:
                dev[field] = first[field]


def read_z_offsets(reg: sequencer.Registry, qubits: list):
    """读取期间需要加 Z 偏置的器件：其他比特按 ReadIn.zpa、耦合器按 read_zpa（为 0 的跳过）。

    逐个给出 (器件名, 器件参数, zpa)。
    """
    for name, dev in reg.items():
        if dev["_type"] == "coupler":
            zpa = dev.get("read_zpa", 0.0)
        elif dev["_type"] == "transmon" and name not in qubits:
            zpa = dev["ReadIn"]["zpa"] if "ReadIn" in dev else 0.0
        else:
            continue
        if zpa != 0.0:
            yield name, dev, zpa


def add_readout(c: Circuit, reg: sequencer.Registry, qubits: list) -> None:
    """在线路末尾追加对 qubits 的同时读取（Circuit 版）。"""
    barrier = gate.Barrier(tuple(qubits))
    c.append(barrier)
    c.append(gate.TimeAnchor(qubits[0], "_read_start"))
    for q in qubits:
        c.append(gate.Measure(q, readout=True))
    c.append(barrier)
    c.append(gate.TimeAnchor(qubits[0], "_read_end"))
    for name, _, zpa in read_z_offsets(reg, qubits):
        c.append(gate.ZOffset(name, zpa, "_read_start", "_read_end"))


def add_readout_sequence(
    seq: Sequence, reg: sequencer.Registry, qubits: list, start: float
) -> float:
    """从 start（ns）开始同时读取 qubits（Sequence 版），返回读取结束时间（含读取后的等待）。

    生成的波形与 Circuit 版 add_readout 完全相同。
    """
    end = start
    for q in qubits:
        end = max(end, measure_operation.measure(seq, reg[q], start, readout=True))
    for _, dev, zpa in read_z_offsets(reg, qubits):
        sq_operation.z_gate(seq, dev, start, zpa, end - start)
    return end


def iq(data: dict, qubit: str, window: int = -1) -> np.ndarray:
    """取单发复数 IQ。data 为一条线路 / 序列的结果：{比特名: 数组[stats, 读取窗口数, 2]}。"""
    return data[qubit][:, window, 0] + 1j * data[qubit][:, window, 1]


def iq_stats(data: dict, qubit: str) -> tuple:
    """单发 IQ 的平均统计：(幅度, 相位, I, Q, 离散度)。幅度、相位取自 IQ 平均值。"""
    shots = iq(data, qubit)
    mean = shots.mean()
    deviation = np.hypot(np.std(shots.real), np.std(shots.imag))
    return abs(mean), np.angle(mean), mean.real, mean.imag, deviation


def p1(data: dict, reg: sequencer.Registry, qubit: str) -> float:
    """用 Registry 中的判别器（discriminator.center0/center1/threshold）把单发判为 0/1，返回 P1。

    把每一发投影到 center1 -> center0 连线上，得到相对位置 u（center1 处为 0，
    center0 处为 1）；u < threshold 判为 1。threshold = 0.5 即以两中心的中点为界。
    """
    disc = reg[qubit]["discriminator"]
    c0 = complex(*disc["center0"])
    c1 = complex(*disc["center1"])
    u = np.real((iq(data, qubit) - c1) * np.conj(c0 - c1)) / abs(c0 - c1) ** 2
    return float(np.mean(u < disc["threshold"]))


def new_dataset(sample: RegistryWrapper, name: str, independents: list, dependents: list, **params):
    """在 DataVault 中与样品同路径的目录下新建数据集，返回 (dv, 数据集全名)。

    之后用 dv.add([[自变量..., 因变量...]]) 逐行写入，Grapher 中可实时查看。
    params 作为数据集参数保存。
    """
    dv = get_data_vault()
    dv.cd(sample._dir, True)
    _, full_name = dv.new(name, independents, dependents)
    for key, value in params.items():
        dv.add_parameter(key, value)
    return dv, full_name
