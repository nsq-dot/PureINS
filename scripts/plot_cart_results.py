"""
  第二阶段结果绘图：ZUPT 前后对比。

  输入：out/CartINS_out.bin、out/CartZUPT_out.bin、
        data/02 小推车实验数据/Reference.bin、IMU.bin
  输出：out/figures/fig5a_cart_track.png、
        out/figures/fig5b_cart_error_pure.png、out/figures/fig5c_cart_error_zupt.png、
        out/figures/fig6_cart_error.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ins.config import DATA_DIR_CART, OUT_DIR
from ins.earth import A, E2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 读数据 ----------
pure = np.fromfile(OUT_DIR / "CartINS_out.bin", dtype="<f8").reshape(-1, 10)
zupt = np.fromfile(OUT_DIR / "CartZUPT_out.bin", dtype="<f8").reshape(-1, 10)
ref = np.fromfile(DATA_DIR_CART / "Reference.bin", dtype="<f8").reshape(-1, 10)
assert pure.shape == zupt.shape, "两个解算结果条数不一致"

t = pure[:, 0]
t_min = (t - t[0]) / 60.0
m = t <= ref[-1, 0]

# ---------- 真值按时间插值 ----------
ref_i = np.empty_like(pure)
ref_i[:, 0] = t
for c in range(1, 7):
    ref_i[:, c] = np.interp(t, ref[:, 0], ref[:, c])
ang = np.rad2deg(np.unwrap(np.deg2rad(ref[:, 7:10]), axis=0))
for c in range(3):
    ref_i[:, 7 + c] = np.interp(t, ref[:, 0], ang[:, c])

# ---------- 误差 ----------
def errors(sol):
    lat = np.deg2rad(sol[:, 1])
    lon = np.deg2rad(sol[:, 2])
    s = np.sin(lat)
    w = 1.0 - E2 * s * s
    RM = A * (1.0 - E2) / w ** 1.5
    RN = A / np.sqrt(w)
    dN = (lat - np.deg2rad(ref_i[:, 1])) * (RM + sol[:, 3])
    dE = (lon - np.deg2rad(ref_i[:, 2])) * (RN + sol[:, 3]) * np.cos(lat)
    dU = sol[:, 3] - ref_i[:, 3]
    datt = sol[:, 7:10] - ref_i[:, 7:10]
    datt[:, 2] = (datt[:, 2] + 180.0) % 360.0 - 180.0
    return dN, dE, dU, datt

dN_p, dE_p, dU_p, datt_p = errors(pure)
dN_z, dE_z, dU_z, datt_z = errors(zupt)
spd_p = np.linalg.norm(pure[:, 4:7] - ref_i[:, 4:7], axis=1)
spd_z = np.linalg.norm(zupt[:, 4:7] - ref_i[:, 4:7], axis=1)

# ---------- 静止段（用于误差图阴影） ----------
imu = np.fromfile(DATA_DIR_CART / "IMU.bin", dtype="<f8").reshape(-1, 7)
dt = 0.005
win = np.ones(200) / 200
g_s = np.convolve(np.linalg.norm(imu[:, 1:4], axis=1) / dt, win, "same")
f_s = np.convolve(np.linalg.norm(imu[:, 4:7], axis=1) / dt, win, "same")
rest = (g_s < np.deg2rad(0.2)) & (np.abs(f_s - 9.80) < 0.1)
edges = np.flatnonzero(np.diff(np.r_[False, rest, False]))
for a, b in zip(edges[::2], edges[1::2]):
    if b - a < 200:
        rest[a:b] = False
edges = np.flatnonzero(np.diff(np.r_[False, rest, False]))
segs = [(imu[a, 0], imu[min(b, len(imu) - 1), 0])
        for a, b in zip(edges[::2], edges[1::2])]

# ---------- 局部坐标（真值起点为原点） ----------
lat0, lon0, h0 = np.deg2rad(ref[0, 1]), np.deg2rad(ref[0, 2]), ref[0, 3]
s0, c0 = np.sin(lat0), np.cos(lat0)
w0 = 1.0 - E2 * s0 * s0
RM0 = A * (1.0 - E2) / w0 ** 1.5
RN0 = A / np.sqrt(w0)

def enu(sol):
    E = (np.deg2rad(sol[:, 2]) - lon0) * (RN0 + h0) * c0
    N = (np.deg2rad(sol[:, 1]) - lat0) * (RM0 + h0)
    return E, N

E_r, N_r = enu(ref)
E_z, N_z = enu(zupt)

C_P, C_Z, C_R = "#D35400", "#1F77B4", "0.65"

# ================= 图 5a/5b/5c：轨迹（按时间渐变色，三幅分开画） =================
cmap = "turbo"
t_ref_rel = ref[:, 0] - ref[0, 0]
t_rel = t - t[0]
norm = plt.Normalize(0.0, max(t_rel[-1], t_ref_rel[-1]))

def grad_scatter(ax, x, y, c, step, s=6.0):
    return ax.scatter(x[::step], y[::step], c=c[::step], cmap=cmap, norm=norm,
                        s=s, linewidths=0, rasterized=True)

hp = np.hypot(dE_p, dN_p)
hz = np.hypot(dE_z, dN_z)

# ---- 图 5a：真值轨迹（点状） ----
fig, ax = plt.subplots(figsize=(7.2, 6), constrained_layout=True)
sc = grad_scatter(ax, E_r, N_r, t_ref_rel, 100, s=8.0)
ax.plot(E_r[0], N_r[0], "o", color="k", ms=7, label="起点")
ax.plot(E_r[-1], N_r[-1], "s", color="k", ms=7, label="终点")
ax.set_xlabel("东向 E (m)")
ax.set_ylabel("北向 N (m)")
ax.set_title("小推车真值轨迹（按时间渐变）")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
ax.legend(loc="best", fontsize=9)
cb = fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
cb.set_label("时间 (s)")
fig.savefig(FIG_DIR / "fig5a_cart_track.png", dpi=200)
plt.close(fig)

# ---- 图 5b：纯惯导位置误差轨迹 ----
fig, ax = plt.subplots(figsize=(7.2, 6), constrained_layout=True)
ax.plot(dE_p, dN_p, color="0.85", lw=1.2, alpha=0.5)
sc = grad_scatter(ax, dE_p, dN_p, t_rel, 5)
ax.plot(0, 0, "o", color="k", ms=7, label="起点（真值位置）")
ax.set_xlabel("东向误差 dE (m)")
ax.set_ylabel("北向误差 dN (m)")
ax.set_title(f"纯惯导位置误差轨迹（最大 {hp.max():.0f} m）")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
ax.legend(loc="best", fontsize=9)
cb = fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
cb.set_label("时间 (s)")
fig.savefig(FIG_DIR / "fig5b_cart_error_pure.png", dpi=200)
plt.close(fig)

# ---- 图 5c：ZUPT 位置误差轨迹 ----
fig, ax = plt.subplots(figsize=(7.2, 6), constrained_layout=True)
ax.plot(dE_z, dN_z, color="0.85", lw=1.2, alpha=0.5)
sc = grad_scatter(ax, dE_z, dN_z, t_rel, 5)
ax.plot(0, 0, "o", color="k", ms=7, label="起点（真值位置）")
ax.set_xlabel("东向误差 dE (m)")
ax.set_ylabel("北向误差 dN (m)")
ax.set_title(f"ZUPT 位置误差轨迹（最大 {hz.max():.0f} m）")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
ax.legend(loc="best", fontsize=9)
cb = fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
cb.set_label("时间 (s)")
fig.savefig(FIG_DIR / "fig5c_cart_error_zupt.png", dpi=200)
plt.close(fig)

# ================= 图 6：误差时间序列 =================
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True,
                           constrained_layout=True)
ax = axes[0, 0]
for a, b in segs:
    ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="0.93", zorder=0)
l1, = ax.plot(t_min[m], hp[m], color=C_P, lw=1.0, label="纯惯导")
l2, = ax.plot(t_min[m], hz[m], color=C_Z, lw=1.2, label="纯惯导 + ZUPT")
ax.set_ylabel("水平位置误差 (m)")
ax.set_title(f"(a) 水平位置误差：最大 {hp.max():.0f} m → {hz.max():.0f} m")
ax.grid(alpha=0.3)
ax.legend(handles=[l1, l2, Patch(facecolor="0.93", label="静止段（ZUPT 生效）")],
          loc="upper left", fontsize=9)

ax = axes[0, 1]
for a, b in segs:
    ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="0.93", zorder=0)
ax.plot(t_min[m], dU_p[m], color=C_P, lw=1.0, label="纯惯导")
ax.plot(t_min[m], dU_z[m], color=C_Z, lw=1.2, label="纯惯导 + ZUPT")
ax.axhline(0.0, color="0.4", lw=0.7, ls="--")
ax.set_ylabel("高程误差 (m)")
ax.set_title(f"(b) 高程误差：最大 {np.abs(dU_p[m]).max():.0f} m → {np.abs(dU_z[m]).max():.0f} m")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)

ax = axes[1, 0]
for a, b in segs:
    ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="0.93", zorder=0)
ax.plot(t_min[m], spd_p[m], color=C_P, lw=1.0, label="纯惯导")
ax.plot(t_min[m], spd_z[m], color=C_Z, lw=1.2, label="纯惯导 + ZUPT")
ax.set_ylabel("速度误差模 (m/s)")
ax.set_xlabel("时间 (min)")
ax.set_title(f"(c) 速度误差：最大 {spd_p[m].max():.2f} → {spd_z[m].max():.2f} m/s")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)

ax = axes[1, 1]
for a, b in segs:
    ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="0.93", zorder=0)
ax.plot(t_min[m], datt_z[m, 0], lw=1.0, label="横滚")
ax.plot(t_min[m], datt_z[m, 1], lw=1.0, label="俯仰")
ax.plot(t_min[m], datt_z[m, 2], lw=1.0, label="航向")
ax.axhline(0.0, color="0.4", lw=0.7, ls="--")
ax.set_ylabel("姿态误差 (deg)")
ax.set_xlabel("时间 (min)")
ax.set_title("(d) ZUPT 解算的姿态误差（最大 0.043°）")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)

fig.savefig(FIG_DIR / "fig6_cart_error.png", dpi=200)
plt.close(fig)

# ---------- 控制台汇总 ----------
print("图已保存:")
print(f"  {FIG_DIR / 'fig5a_cart_track.png'}")
print(f"  {FIG_DIR / 'fig5b_cart_error_pure.png'}")
print(f"  {FIG_DIR / 'fig5c_cart_error_zupt.png'}")
print(f"  {FIG_DIR / 'fig6_cart_error.png'}")
print(f"\n水平位置误差 max: 纯惯导 {hp.max():.0f} m, ZUPT {hz.max():.0f} m")
print(f"高程误差 max    : 纯惯导 {np.abs(dU_p).max():.0f} m, ZUPT {np.abs(dU_z).max():.0f} m")
print(f"速度误差 max    : 纯惯导 {spd_p.max():.2f} m/s, ZUPT {spd_z.max():.2f} m/s")
print(f"姿态误差 max    : roll {np.abs(datt_z[:,0]).max():.3f}°, "
      f"pitch {np.abs(datt_z[:,1]).max():.3f}°, "
      f"heading {np.abs(datt_z[:,2]).max():.3f}°")