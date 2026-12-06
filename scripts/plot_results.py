"""
第一阶段结果绘图：轨迹、位置/速度/姿态误差（对照 PureINS.bin）。

输入：out/PureINS_out.bin、data/01 示例数据/PureINS.bin
输出：out/figures/fig1~fig4*.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ins.config import DATA_DIR, OUT_DIR
from ins.earth import A, E2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 读数据 ----------
out = np.fromfile(OUT_DIR / "PureINS_out.bin", dtype="<f8").reshape(-1, 10)
ref = np.fromfile(DATA_DIR / "PureINS.bin", dtype="<f8").reshape(-1, 10)
assert out.shape == ref.shape, "解算结果与参考条数不一致"

t_min = (out[:, 0] - out[0, 0]) / 60.0       # 相对时间，分钟

lat  = np.deg2rad(out[:, 1])
lon  = np.deg2rad(out[:, 2])
hlat = np.deg2rad(ref[:, 1])
hlon = np.deg2rad(ref[:, 2])

# ---------- 位置误差换算成米（按当地曲率半径向量化计算） ----------
s = np.sin(lat)
w = 1.0 - E2 * s * s
RM = A * (1.0 - E2) / w ** 1.5
RN = A / np.sqrt(w)

dlat = lat - hlat
dlon = lon - hlon
dN = dlat * (RM + out[:, 3])
dE = dlon * (RN + out[:, 3]) * np.cos(lat)
dU = out[:, 3] - ref[:, 3]
dpos = np.stack([dN, dE, dU], axis=1)

# ---------- 速度、姿态误差 ----------
dvel = out[:, 4:7] - ref[:, 4:7]
datt = out[:, 7:10] - ref[:, 7:10]
datt[:, 2] = (datt[:, 2] + 180.0) % 360.0 - 180.0   # 航向回绕归一化

# ---------- 图 1：轨迹 ----------
lat0, lon0, h0 = lat[0], lon[0], out[0, 3]
s0, c0 = np.sin(lat0), np.cos(lat0)
w0 = 1.0 - E2 * s0 * s0
RM0 = A * (1.0 - E2) / w0 ** 1.5
RN0 = A / np.sqrt(w0)

N  = (lat - lat0) * (RM0 + h0)
E  = (lon - lon0) * (RN0 + h0) * c0
Nr = (hlat - lat0) * (RM0 + h0)
Er = (hlon - lon0) * (RN0 + h0) * c0

t_sec = out[:, 0] - out[0, 0]                # 相对时间，秒

fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
ax.plot(Er, Nr, color="0.70", lw=8.0, alpha=0.7, label="参考 PureINS.bin")
sc = ax.scatter(E[::2000], N[::2000], c=t_sec[::2000], cmap="turbo",
                s=10.0, linewidths=0, rasterized=True, zorder=3)
ax.plot(E[0],  N[0],  "o", color="k", ms=7, label="起点",zorder=4)
ax.plot(E[-1], N[-1], "s", color="k", ms=7, label="终点",zorder=4)
ax.set_xlabel("东向 E (m)")
ax.set_ylabel("北向 N (m)")
ax.set_title("第一阶段：纯惯导解算轨迹与参考轨迹对比")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
handles = [
    Line2D([], [], color="0.70", lw=3.0, alpha=0.5, label="参考 PureINS.bin"),
    Line2D([], [], marker="o", linestyle="none", color="blue",
           label="本文解算结果（颜色=时间）"),
    Line2D([], [], marker="o", linestyle="none", color="k", ms=7, label="起点"),
    Line2D([], [], marker="s", linestyle="none", color="k", ms=7, label="终点"),
]
ax.legend(handles=handles, loc="best")
cb = fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
cb.set_label("时间 (s)")
fig.savefig(FIG_DIR / "fig1_trajectory.png", dpi=200)
plt.close(fig)

# ---------- 通用：三联误差图 ----------
def err_panel(fname, title, data, ylabels, units):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True,
                             constrained_layout=True)
    colors = ["#1F77B4", "#E67E22", "#2CA02C"]
    for i, ax in enumerate(axes):
        ax.plot(t_min, data[:, i], color=colors[i], lw=0.9)
        ax.axhline(0.0, color="0.4", lw=0.7, ls="--")
        ax.set_ylabel(f"{ylabels[i]}误差 ({units})")
        ax.grid(alpha=0.3)
        ax.text(0.99, 0.92, f"最大 |差| = {np.abs(data[:, i]).max():.3e} {units}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9)
    axes[-1].set_xlabel("时间 (min)")
    fig.suptitle(title)
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.close(fig)


err_panel("fig2_position_error.png", "位置误差（解算 − 参考）",
          dpos, ["北向", "东向", "天向"], "m")
err_panel("fig3_velocity_error.png", "速度误差（解算 − 参考）",
          dvel, ["vN", "vE", "vD"], "m/s")
err_panel("fig4_attitude_error.png", "姿态误差（解算 − 参考）",
          datt, ["横滚", "俯仰", "航向"], "deg")

# ---------- 控制台汇总 ----------
names = ["北向位置(m)", "东向位置(m)", "天向位置(m)",
         "vN(m/s)", "vE(m/s)", "vD(m/s)",
         "roll(deg)", "pitch(deg)", "heading(deg)"]
errs = np.hstack([dpos, dvel, datt])
print(f"{'量':<14}{'最大|差|':>14}")
for i, name in enumerate(names):
    print(f"{name:<14}{np.abs(errs[:, i]).max():>14.3e}")
print(f"\n图已保存到 {FIG_DIR}")
