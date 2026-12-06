"""
  纯惯导 + 零速修正（ZUPT）·小推车实测数据。

  与 run_cart_ins.py 的差别只有两处：
    1. 预处理：用 1 s 平滑的陀螺模长 / 比力模长判定静止段；
    2. 主循环：判为静止的历元，速度更新完直接置零（位置随之冻结）。

  静止判据：|ω|_1s < 0.2 °/s 且 | |f|_1s − 9.80 | < 0.1 m/s²，去掉时长 < 1 s 的碎片段（慢速转弯处的检测抖动）。

  注意：ZUPT 只修正速度，不估计零偏，也不回改已积累的位置误差。
  残余误差来自“两次静止之间”的加计零偏。运行约 1.5 分钟。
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
t0_ref = ref[0, 0]

i0 = int(np.searchsorted(imu[:, 0], t0_ref))
if i0 > 0 and (t0_ref - imu[i0 - 1, 0]) < (imu[i0, 0] - t0_ref):
    i0 -= 1
N = len(imu) - i0 - 1
assert i0 == 23932, f"i0 = {i0}，预期 23932"

# ---------- 静止检测（1 s 滑动平均） ----------
g_norm = np.linalg.norm(imu[:, 1:4], axis=1) / dt      # |ω| rad/s
f_norm = np.linalg.norm(imu[:, 4:7], axis=1) / dt      # |f| m/s^2
win = np.ones(200) / 200
g_s = np.convolve(g_norm, win, mode="same")
f_s = np.convolve(f_norm, win, mode="same")
rest = (g_s < np.deg2rad(0.2)) & (np.abs(f_s - 9.80) < 0.1)

# 去掉 < 1 s 的碎片段
edges = np.flatnonzero(np.diff(np.r_[False, rest, False]))
for s, e in zip(edges[::2], edges[1::2]):
    if e - s < 200:
          rest[s:e] = False

# 解算窗口内的静止段
r = rest[i0:i0 + N]
edges = np.flatnonzero(np.diff(np.r_[False, r, False]))
starts, ends = edges[::2], edges[1::2]
print(f"检测到 {len(starts)} 个静止段，共 {(ends - starts).sum() * dt:.1f} s：")
for s, e in zip(starts, ends):
    print(f"  {imu[i0 + s, 0] - t0_ref:7.1f} ~ {imu[i0 + e, 0] - t0_ref:7.1f} s"
          f"   时长 {(e - s) * dt:6.1f} s")

# ---------- 初始状态（真值首历元） ----------
lat0 = np.deg2rad(ref[0, 1])
lon0 = np.deg2rad(ref[0, 2])
h0 = ref[0, 3]

q = dcm_to_quat(euler_to_dcm(*np.deg2rad(ref[0, 7:10])))
v_prev = ref[0, 4:7].copy()
v_prev2 = v_prev.copy()
p_prev = np.array([lat0, lon0, h0])
p_prev2 = p_prev.copy()

out = np.zeros((N, 10))
v_entry = np.zeros(N)                    # 进静止瞬间的速度（= 本段累计漂移）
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

    # 零速修正
    if rest[j + 1]:
        if not rest[j] and k > 0:
            v_entry[k] = np.linalg.norm(v_prev)   # 进静止那一刻的漂移
        v_cur = np.zeros(3)

    # 位置更新（静止时 v_cur = 0，位置冻结）
    lat, lon, h = update_position(p_prev[0], p_prev[1], p_prev[2],
                                      v_prev, v_cur, RM, RN, dt)

    # 姿态更新（ZUPT 不修姿态）
    q = update_attitude(q, dth_prev, dth_cur, zeta)
    att = np.rad2deg(dcm_to_euler(quat_to_dcm(q)))

    out[k] = [imu[j + 1, 0], np.rad2deg(lat), np.rad2deg(lon), h,
                v_cur[0], v_cur[1], v_cur[2], att[0], att[1], att[2]]

    p_prev2, p_prev = p_prev, np.array([lat, lon, h])
    v_prev2, v_prev = v_prev, v_cur

    if (k + 1) % 36538 == 0:
        print(f"{k + 1:>7d}/{N}  ({(k + 1) / N:4.0%})  "
              f"{time.perf_counter() - t_start:5.1f} s")

print(f"解算完成，用时 {time.perf_counter() - t_start:.1f} s")

# ---------- 保存 ----------
OUT_DIR.mkdir(exist_ok=True)
out.astype("<f8").tofile(OUT_DIR / "CartZUPT_out.bin")
np.savetxt(OUT_DIR / "CartZUPT_out.csv", out, delimiter=",", fmt="%.10f",
            header="time,lat,lon,h,vN,vE,vD,roll,pitch,heading", comments="")
print(f"已保存: {OUT_DIR / 'CartZUPT_out.bin'}")
print(f"已保存: {OUT_DIR / 'CartZUPT_out.csv'}")

# ---------- 真值按时间插值 ----------
tt = ref[:, 0]
t_out = out[:, 0]
ref_i = np.empty_like(out)
ref_i[:, 0] = t_out
for c in range(1, 7):
    ref_i[:, c] = np.interp(t_out, tt, ref[:, c])
ang = np.rad2deg(np.unwrap(np.deg2rad(ref[:, 7:10]), axis=0))
for c in range(3):
    ref_i[:, 7 + c] = np.interp(t_out, tt, ang[:, c])

m = t_out <= ref[-1, 0]
err = out[m] - ref_i[m]
err[:, 9] = (err[:, 9] + 180.0) % 360.0 - 180.0

RM0, RN0, _, _, _ = earth_params(lat0, h0, 0.0, 0.0)
m_per_deg_N = np.deg2rad(1.0) * (RM0 + h0)
m_per_deg_E = np.deg2rad(1.0) * (RN0 + h0) * np.cos(lat0)

dN = err[:, 1] * m_per_deg_N
dE = err[:, 2] * m_per_deg_E
h_err = np.hypot(dN, dE)
spd_err = np.linalg.norm(err[:, 4:7], axis=1)

print(f"\n{'t(s)':>7} {'dN(m)':>11} {'dE(m)':>11} {'水平(m)':>11} "
      f"{'dH(m)':>10} {'速度(m/s)':>9} {'roll°':>8} {'pitch°':>8} {'head°':>8}")
for ts in [1, 5, 10, 30, 60, 120, 187, 300, 600, 1200, 1800]:
    i = int(np.searchsorted(t_out[m], t0_ref + ts))
    if i >= len(dN):
        break
    print(f"{ts:7.0f} {dN[i]:11.2f} {dE[i]:11.2f} {h_err[i]:11.2f} "
          f"{err[i, 3]:10.2f} {spd_err[i]:9.3f} "
          f"{err[i, 7]:8.3f} {err[i, 8]:8.3f} {err[i, 9]:8.3f}")

print(f"\n最大水平误差 {h_err.max():.1f} m，"
      f"最大速度误差 {spd_err.max():.2f} m/s，"
      f"最大高程误差 {np.abs(err[:, 3]).max():.1f} m")
print(f"姿态误差 max |roll| {np.abs(err[:, 7]).max():.3f}°，"
      f"|pitch| {np.abs(err[:, 8]).max():.3f}°，"
      f"|heading| {np.abs(err[:, 9]).max():.3f}°")

print("\n各静止段入口速度（ZUPT 修掉的本段漂移）：")
for s, e in zip(starts, ends):
    if s > 0:
        print(f"  {imu[i0 + s, 0] - t0_ref:7.1f} s  |v| = {v_entry[s - 1]:5.2f} m/s")
print(f"入口速度最大 {v_entry.max():.2f} m/s")