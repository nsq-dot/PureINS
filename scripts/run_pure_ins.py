"""
纯惯导全程解算：主循环 + 输出 + 与 PureINS.bin 逐历元对照。

第一阶段口径：1.初始条件采用参考数据的 6 位小数取值；
           2.ωie 使用 WGS84 精确值（ins/earth.py 已改）。
运行时间约 2 分钟。
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.attitude import (euler_to_dcm, dcm_to_quat, quat_to_dcm,
                            dcm_to_euler, update_attitude)
from ins.earth import earth_params
from ins.velocity import (specific_force_increment, project_to_n,
                            gravity_coriolis_increment)
from ins.position import update_position
from ins.config import DATA_DIR, OUT_DIR

# ---------- 读数据 ----------
imu = np.fromfile(DATA_DIR / "IMU.bin", dtype="<f8").reshape(-1, 7)
ref = np.fromfile(DATA_DIR / "PureINS.bin", dtype="<f8").reshape(-1, 10)

dt = 0.005
i0 = int(np.searchsorted(imu[:, 0], 91620.0))
assert i0 == 184400, f"i0 = {i0}，预期 184400"
N = len(ref)                              # 720200
assert i0 + N < len(imu), "IMU 样本不够，检查 i0 或 N"

# ---------- 初始状态（参考数据的 6 位小数取值） ----------
lat0 = np.deg2rad(23.137395)
lon0 = np.deg2rad(113.371365)
h0 = 2.175
roll0, pitch0, head0 = np.deg2rad([0.010795, -2.142513, -75.749805])

q = dcm_to_quat(euler_to_dcm(roll0, pitch0, head0))
v_prev = np.zeros(3)                      # v_{k-1}
v_prev2 = np.zeros(3)                     # v_{k-2}，起步 v_{-1} = v_0 = 0
p_prev = np.array([lat0, lon0, h0])       # p_{k-1}
p_prev2 = p_prev.copy()                   # p_{k-2}，起步 p_{-1} = p_0

out = np.zeros((N, 10))
t_start = time.perf_counter()

for k in range(N):
    j = i0 + k
    dth_prev, dvf_prev = imu[j, 1:4], imu[j, 4:7]
    dth_cur,  dvf_cur  = imu[j + 1, 1:4], imu[j + 1, 4:7]

    # 中点外推
    p_mid = 1.5 * p_prev - 0.5 * p_prev2
    v_mid = 1.5 * v_prev - 0.5 * v_prev2
    RM, RN, g, w_ie, w_en = earth_params(p_mid[0], p_mid[2],
                                           v_mid[0], v_mid[1])
    zeta = (w_ie + w_en) * dt

    # 速度更新（用旧姿态）
    C_prev = quat_to_dcm(q)
    dv_b = specific_force_increment(dvf_prev, dth_prev, dvf_cur, dth_cur)
    dv_n = project_to_n(dv_b, zeta, C_prev)
    dv_gc = gravity_coriolis_increment(p_mid[0], p_mid[2], v_mid, dt)
    v_cur = v_prev + dv_n + dv_gc

    # 位置更新
    lat, lon, h = update_position(p_prev[0], p_prev[1], p_prev[2],
                                    v_prev, v_cur, RM, RN, dt)

    # 姿态更新
    q = update_attitude(q, dth_prev, dth_cur, zeta)
    att = np.rad2deg(dcm_to_euler(quat_to_dcm(q)))

    # 写一条输出（与 PureINS.bin 同布局）
    out[k] = [imu[j + 1, 0], np.rad2deg(lat), np.rad2deg(lon), h,
                v_cur[0], v_cur[1], v_cur[2], att[0], att[1], att[2]]

    # 滚动历史量
    p_prev2, p_prev = p_prev, np.array([lat, lon, h])
    v_prev2, v_prev = v_prev, v_cur

    if (k + 1) % 72020 == 0:
          print(f"{k + 1:>7d}/{N}  ({(k + 1) / N:4.0%})  "
                f"{time.perf_counter() - t_start:5.1f} s")

print(f"解算完成，用时 {time.perf_counter() - t_start:.1f} s")

# ---------- 保存 ----------
OUT_DIR.mkdir(exist_ok=True)
out.astype("<f8").tofile(OUT_DIR / "PureINS_out.bin")    # 与参考同布局的二进制
np.savetxt(OUT_DIR / "PureINS_out.csv", out, delimiter=",", fmt="%.10f",
             header="time,lat,lon,h,vN,vE,vD,roll,pitch,heading", comments="")
print(f"已保存: {OUT_DIR / 'PureINS_out.bin'}")
print(f"已保存: {OUT_DIR / 'PureINS_out.csv'}")

# ---------- 全程对照 ----------
d = out - ref
d[:, 9] = (d[:, 9] + 180.0) % 360.0 - 180.0          # 航向回绕归一化
names = ["time", "lat(deg)", "lon(deg)", "h(m)", "vN(m/s)", "vE(m/s)",
           "vD(m/s)", "roll(deg)", "pitch(deg)", "heading(deg)"]
print("\n" + " " * 10 + "最大|差|        末历元差")
for i in range(10):
    print(f"{names[i]:>10}  {np.abs(d[:, i]).max():12.3e}  {d[-1, i]:+12.3e}")