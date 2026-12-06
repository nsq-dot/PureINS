import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.attitude import euler_to_dcm, dcm_to_quat, quat_to_dcm, dcm_to_euler

# 1) 零角 -> 单位阵
C0 = euler_to_dcm(0.0, 0.0, 0.0)
print("零角矩阵:\n", C0)
assert np.allclose(C0, np.eye(3))

# 2) 航向 90° -> 机头朝东，第一列应为 [0,1,0]
C90 = euler_to_dcm(0.0, 0.0, np.deg2rad(90.0))
print("航向90°时第一列:", C90[:, 0])
assert np.allclose(C90[:, 0], [0.0, 1.0, 0.0])

# 3) 初始姿态整套转换
roll = np.deg2rad(0.0107951084511778)
pitch = np.deg2rad(-2.14251290749072)
heading = np.deg2rad(-75.7498049314083)

C = euler_to_dcm(roll, pitch, heading)
q = dcm_to_quat(C)
print("C_bn:\n", C)
print("q =", q, "  |q| =", np.linalg.norm(q))

C2 = quat_to_dcm(q)
print("矩阵重建最大误差:", np.abs(C2 - C).max())

r2, p2, h2 = dcm_to_euler(C)
print("反算角度(deg):", np.rad2deg([r2, p2, h2]))
print("原始角度(deg):", np.rad2deg([roll, pitch, heading]))

assert abs(np.linalg.norm(q) - 1.0) < 1e-15
assert np.abs(C2 - C).max() < 1e-14
assert np.allclose([r2, p2, h2], [roll, pitch, heading], atol=1e-12)
print("自检通过")