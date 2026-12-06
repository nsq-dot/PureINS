"""
  小推车 ZUPT 解算轨迹图（只用自研程序的解算结果，不叠加真值）。

  输入：out/CartZUPT_out.bin
  输出：out/figures/fig7_cart_zupt_track.png
  说明：以解算起点为原点（东-北平面），起点即初始对准位置。
  """
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ins.config import OUT_DIR
from ins.earth import A, E2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 读解算结果 ----------
zupt = np.fromfile(OUT_DIR / "CartZUPT_out.bin", dtype="<f8").reshape(-1, 10)

# ---------- 以解算起点为原点换算 ENU ----------
lat0 = np.deg2rad(zupt[0, 1])
lon0 = np.deg2rad(zupt[0, 2])
h0 = zupt[0, 3]
s0 = np.sin(lat0)
w0 = 1.0 - E2 * s0 * s0
RM0 = A * (1.0 - E2) / w0 ** 1.5
RN0 = A / np.sqrt(w0)

E = (np.deg2rad(zupt[:, 2]) - lon0) * (RN0 + h0) * np.cos(lat0)
N = (np.deg2rad(zupt[:, 1]) - lat0) * (RM0 + h0)

# ---------- 绘图 ----------
fig, ax = plt.subplots(figsize=(8.2, 7.0), constrained_layout=True)
ax.plot(E, N, color="#1F77B4", lw=1.3, label="ZUPT 解算轨迹", zorder=2)
ax.plot(E[0], N[0], "o", color="k", ms=7, zorder=3, label="起点")
ax.plot(E[-1], N[-1], "s", color="#1F77B4", ms=7, zorder=3, label="终点")
ax.set_xlabel("东向 E (m)")
ax.set_ylabel("北向 N (m)")
ax.set_title("小推车 ZUPT 解算轨迹（纯惯导解算 + 零速修正）")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
ax.legend(loc="best")

fig.savefig(FIG_DIR / "fig7_cart_zupt_track.png", dpi=200)
plt.close(fig)

print("已保存:", FIG_DIR / "fig7_cart_zupt_track.png")
print(f"解算轨迹范围: E {E.min():.1f}~{E.max():.1f} m, N {N.min():.1f}~{N.max():.1f} m")
print(f"终点相对起点: E {E[-1]:.1f} m, N {N[-1]:.1f} m, "
      f"水平距离 {np.hypot(E[-1], N[-1]):.1f} m")
