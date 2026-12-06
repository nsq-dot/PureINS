import sys
from pathlib import Path

# 让脚本从 scripts/ 运行也能 import 到上级目录的 ins 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.earth import earth_params, E2

lat = np.deg2rad(23.1373950708)   # 初始纬度，转 rad
h = 2.175                         # 初始高程 m
RM, RN, g, w_ie, w_en = earth_params(lat, h, 0.0, 0.0)

print(f"e2     = {E2:.13f}")        # 0.0066943800229
print(f"RM     = {RM:.2f} m")        # 6345274.60
print(f"RN     = {RN:.2f} m")        # 6381435.81
print(f"g      = {g:.8f} m/s^2")     # 9.78829726
print(f"w_ie^n = {w_ie}")            # [6.705575e-5, 0, -2.865344e-5]
print(f"w_en^n = {w_en}")            # 静止时全 0

assert abs(RM - 6345274.60) < 0.01
assert abs(RN - 6381435.81) < 0.01
assert abs(g - 9.78829726) < 1e-8
assert np.allclose(w_ie, [6.705575e-5, 0.0, -2.865344e-5], atol=1e-11)
assert np.allclose(w_en, 0.0)
print("自检通过")