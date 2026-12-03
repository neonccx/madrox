"""IPython 测量环境：连接 Ray、加载样品，并导入各测量函数。

启动（二选一）：
    * ServerControl 中点 Config，选择本文件（会打开一个新的 IPython 窗口）；
    * 命令行：ipython -i D:\\examples\\config.py

加载后直接调用，例如：
    s21(s, "q3_7", freq=np.linspace(6.70, 6.90, 101))
    spectroscopy(s, "q3_7", freq=np.linspace(5.2, 5.5, 151))
    iqraw(s, "q3_7", update=True)
    piamp(s, "q3_7", np.linspace(0.0, 3.0, 31))

函数名后加 ? 查看参数说明，如 spectroscopy?
s 是样品参数：s["q3_7"]["f10"] 读取；赋值会立即写入 Registry 数据库（见 README.md）。
"""

import pathlib
import sys

from IPython import get_ipython

_ipy = get_ipython()
if _ipy is not None:
    _ipy.run_line_magic("matplotlib", "")  # 图窗口不阻塞命令行
    _ipy.run_line_magic("load_ext", "autoreload")
    _ipy.run_line_magic("autoreload", "2")  # 修改示例文件后不用重启 IPython

# 让本目录下的示例文件可以被 import（从任意目录启动都可以）
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: F401
import numpy as np  # noqa: F401
from lqcs.utils.data_interface import get_data_vault
from lqcs.utils.registry_wrapper2 import RegistryWrapper

from common import build_registry, connect  # noqa: F401
from iqraw import iqraw  # noqa: F401
from piamp import piamp  # noqa: F401
from s21 import s21  # noqa: F401
from spectroscopy import calculate_spec_amp, spectroscopy  # noqa: F401

SAMPLE_PATH = ["", "LQ", "LQN36C10", "20261019_LQ"]  # 样品在 Registry 中的目录

connect()
s = RegistryWrapper(SAMPLE_PATH)  # 样品参数
dv = get_data_vault()  # 数据浏览：dv.cd(...)、dv.dir()、dv.open(...)、dv.get()

print("sample:", SAMPLE_PATH)
print("config:", list(s["config"]))
print("测量函数：s21、spectroscopy、iqraw、piamp（函数名后加 ? 查看用法）")
