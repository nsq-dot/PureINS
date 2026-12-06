import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.config import DATA_DIR

IMU_PATH = DATA_DIR / "IMU.bin"
REF_PATH = DATA_DIR / "PureINS.bin"

# ---------- 读示例数据 ----------
# 把文件按 8 字节一个 double 连续读进来 -> 一维数组
raw = np.fromfile(IMU_PATH, dtype="<f8")
print("原始数组长度:", raw.size)

# 自检：每行 7 个数，长度必须能被 7 整除
assert raw.size % 7 == 0, "长度不能被 7 整除，检查文件或列数"

# 变成 (行数, 7) 的二维表；-1 让 numpy 自己算行数
imu = raw.reshape(-1, 7)
print("IMU 形状:", imu.shape)

# ---------- 时间轴自检 ----------
t_first = imu[0, 0]
t_last = imu[-1, 0]
print("首个历元时间:", t_first)      # 预期 90698.0
print("末个历元时间:", t_last)       # 预期 95221.0
print("历元数:", imu.shape[0])      # 预期 904601

dt = np.diff(imu[:, 0])             # 相邻两点做差，长度比行数少 1
print("dt 均值:", dt.mean())         # 预期 0.005
print("dt 最小:", dt.min())
print("dt 最大:", dt.max())
print("dt 与 0.005 的最大偏差:", np.abs(dt - 0.005).max())

# 用容差判断
assert abs(t_first - 90698.0) < 1e-6
assert abs(t_last - 95221.0) < 1e-6
assert dt.max() - dt.min() < 1e-9   # 采样间隔应几乎完全均匀

# ---------- 读参考结果 ----------
raw_ref = np.fromfile(REF_PATH, dtype="<f8")
assert raw_ref.size % 10 == 0, "参考文件列数不是 10"
ref = raw_ref.reshape(-1, 10)
print("PureINS 形状:", ref.shape)    # 预期 (720200, 10)
print("参考首行:", ref[0])           # 时间是 91620.005
print("参考末行:", ref[-1])          # 时间是 95221.0

# ---------- 找 t0 = 91620 s 对应的 IMU 行 ----------
T0 = 91620.0
i0 = np.searchsorted(imu[:, 0], T0)
print("i0 =", i0)                    # 预期 184400
print("imu[i0, 0] =", imu[i0, 0])    # 预期 91620.0
print("imu[i0 - 1, 0] =", imu[i0 - 1, 0])
assert i0 == 184400

imu0 = imu[i0:]                      # 从这里开始的 IMU 数据
print("imu0 行数:", imu0.shape[0])   # 904601 - 184400 = 720201