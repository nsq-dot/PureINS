"""
  纯惯导全程解算（第二阶段·小推车实测数据）：主循环 + 输出 + 与 Reference.bin 对照。

  口径：
    1. 初始状态取真值首历元（97973.013 s）的精确值；
    2. 从 IMU 中离真值起点最近的历元起步（97973.012556 s，早 0.44 ms）；
    3. ωie 用 WGS84 精确值（ins/earth.py 已改）；
    4. 真值与 IMU 时间网格不对齐，对照时对真值按时间插值。

  注意：这是“无 ZUPT 的纯惯导”。加计零偏（~1.7 mg）会让位置误差按 ½at² 增长到公里级——器件物理决定的，不是算法错。算法正确性看：
    ① 187 s 末速度 ≈ [-1.05, +3.26, -1.99] m/s；
    ② 前 10 s 水平误差在 1 m 以内；
    ③ 姿态误差全程在 0.1° 量级以内。
  运行时间约 1.5 分钟。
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
from ins.config import DATA_DIR_CART, OUT_DIR

# ---------- 读数据 ----------
imu = np.fromfile(DATA_DIR_CART / "IMU.bin", dtype="<f8").reshape(-1, 7)
ref = np.fromfile(DATA_DIR_CART / "Reference.bin", dtype="<f8").reshape(-1, 10)

dt = 0.005
t0_ref = ref[0, 0]                       # 97973.013

# 离真值起点最近的 IMU 历元：前后各看一个，取更近的
i0 = int(np.searchsorted(imu[:, 0], t0_ref))
if i0 > 0 and (t0_ref - imu[i0 - 1, 0]) < (imu[i0, 0] - t0_ref):
    i0 -= 1
N = len(imu) - i0 - 1
print(f"起点历元 i0 = {i0}，t = {imu[i0, 0]:.6f}，"
    f"与真值起点差 {(imu[i0, 0] - t0_ref) * 1e3:+.3f} ms")
assert i0 == 23932, f"i0 = {i0}，预期 23932"

# ---------- 初始状态（真值首历元） ----------
lat0 = np.deg2rad(ref[0, 1])
lon0 = np.deg2rad(ref[0, 2])
h0 = ref[0, 3]
roll0, pitch0, head0 = np.deg2rad(ref[0, 7:10])

q = dcm_to_quat(euler_to_dcm(roll0, pitch0, head0))
v_prev = ref[0, 4:7].copy()              # 真值首历元速度（约 0）
v_prev2 = v_prev.copy()
p_prev = np.array([lat0, lon0, h0])
p_prev2 = p_prev.copy()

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

    # 写一条输出（与 Reference.bin 同布局）
    out[k] = [imu[j + 1, 0], np.rad2deg(lat), np.rad2deg(lon), h,
                  v_cur[0], v_cur[1], v_cur[2], att[0], att[1], att[2]]

    # 滚动历史量
    p_prev2, p_prev = p_prev, np.array([lat, lon, h])
    v_prev2, v_prev = v_prev, v_cur

    if (k + 1) % 36538 == 0:
        print(f"{k + 1:>7d}/{N}  ({(k + 1) / N:4.0%})  "
             f"{time.perf_counter() - t_start:5.1f} s")

print(f"解算完成，用时 {time.perf_counter() - t_start:.1f} s")

# ---------- 保存 ----------
OUT_DIR.mkdir(exist_ok=True)
out.astype("<f8").tofile(OUT_DIR / "CartINS_out.bin")
np.savetxt(OUT_DIR / "CartINS_out.csv", out, delimiter=",", fmt="%.10f",
            header="time,lat,lon,h,vN,vE,vD,roll,pitch,heading", comments="")
print(f"已保存: {OUT_DIR / 'CartINS_out.bin'}")
print(f"已保存: {OUT_DIR / 'CartINS_out.csv'}")

# ---------- 真值按时间插值（网格不对齐） ----------
tt = ref[:, 0]
t_out = out[:, 0]
ref_i = np.empty_like(out)
ref_i[:, 0] = t_out
for c in range(1, 7):                      # 位置、速度
    ref_i[:, c] = np.interp(t_out, tt, ref[:, c])
ang = np.rad2deg(np.unwrap(np.deg2rad(ref[:, 7:10]), axis=0))
for c in range(3):                         # 姿态：先解回绕再插值
    ref_i[:, 7 + c] = np.interp(t_out, tt, ang[:, c])

m = t_out <= ref[-1, 0]                    # 真值比 IMU 早结束 0.93 s
err = out[m] - ref_i[m]
err[:, 9] = (err[:, 9] + 180.0) % 360.0 - 180.0

# 度 -> 米（用初始点的曲率半径）
RM0, RN0, _, _, _ = earth_params(lat0, h0, 0.0, 0.0)
m_per_deg_N = np.deg2rad(1.0) * (RM0 + h0)
m_per_deg_E = np.deg2rad(1.0) * (RN0 + h0) * np.cos(lat0)

dN = err[:, 1] * m_per_deg_N
dE = err[:, 2] * m_per_deg_E
h_err = np.hypot(dN, dE)
spd_err = np.linalg.norm(err[:, 4:7], axis=1)

print("\n加计零偏主导的发散：水平误差随时间二次增长，末段公里级属正常。")
print(f"{'t(s)':>7} {'dN(m)':>11} {'dE(m)':>11} {'水平(m)':>11} "
      f"{'dH(m)':>9} {'速度(m/s)':>9} {'roll°':>8} {'pitch°':>8} {'head°':>8}")
for ts in [1, 5, 10, 30, 60, 120, 187, 300, 600, 1200, 1800]:
    i = int(np.searchsorted(t_out[m], t0_ref + ts))
    if i >= len(dN):
        break
    print(f"{ts:7.0f} {dN[i]:11.3f} {dE[i]:11.3f} {h_err[i]:11.3f} "
            f"{err[i, 3]:9.3f} {spd_err[i]:9.3f} "
            f"{err[i, 7]:8.3f} {err[i, 8]:8.3f} {err[i, 9]:8.3f}")

i187 = int(np.searchsorted(t_out, t0_ref + 187.0))
print(f"\n自检：187 s 末速度 = [{out[i187, 4]:+.2f}, {out[i187, 5]:+.2f}, "
      f"{out[i187, 6]:+.2f}] m/s  （预期 ≈ [-1.05, +3.26, -1.99]）")
print(f"全程最大水平误差 {h_err.max():.1f} m，"
      f"最大速度误差 {spd_err.max():.2f} m/s")
print(f"姿态误差 max |roll| {np.abs(err[:, 7]).max():.3f}°，"
      f"|pitch| {np.abs(err[:, 8]).max():.3f}°，"
      f"|heading| {np.abs(err[:, 9]).max():.3f}°")