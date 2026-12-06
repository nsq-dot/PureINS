import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.attitude import (euler_to_dcm, dcm_to_quat, quat_to_dcm, dcm_to_euler,
                            rotvec_to_quat, quat_multiply, update_attitude)
from ins.earth import earth_params
from ins.config import DATA_DIR

# 1) p ∘ q 的矩阵 == C(p)·C(q)
rng = np.random.default_rng(0)
p = rng.normal(size=4); p /= np.linalg.norm(p)
qr = rng.normal(size=4); qr /= np.linalg.norm(qr)
err = np.abs(quat_to_dcm(quat_multiply(p, qr)) - quat_to_dcm(p) @ quat_to_dcm(qr)).max()
print("四元数乘法 vs 矩阵乘法误差:", err)
assert err < 1e-14

# 2) 旋转矢量小角极限
q_small = rotvec_to_quat(np.array([1e-9, 0.0, 0.0]))
print("小角四元数:", q_small)
assert np.allclose(q_small, [1.0, 0.5e-9, 0.0, 0.0], atol=1e-15)

# 3) 真实数据前 8 个历元（静止起步，p/v 固定）
imu = np.fromfile(DATA_DIR / "IMU.bin", dtype="<f8").reshape(-1, 7)
ref = np.fromfile(DATA_DIR / "PureINS.bin", dtype="<f8").reshape(-1, 10)

lat0 = np.deg2rad(23.1373950708)
h0 = 2.175
roll0, pitch0, head0 = np.deg2rad([0.0107951084511778,
                                     -2.14251290749072,
                                     -75.7498049314083])
q = dcm_to_quat(euler_to_dcm(roll0, pitch0, head0))

dt = 0.005
i0 = 184400
_, _, _, w_ie, w_en = earth_params(lat0, h0, 0.0, 0.0)   # 静止：ωen=0
zeta = (w_ie + w_en) * dt

for k in range(8):
    dth_prev = imu[i0 + k, 1:4]
    dth_cur = imu[i0 + k + 1, 1:4]
    q = update_attitude(q, dth_prev, dth_cur, zeta)
    att = np.rad2deg(dcm_to_euler(quat_to_dcm(q)))
    print(f"k={k}  差(deg) = {att - ref[k, 7:10]}")
    assert np.abs(att - ref[k, 7:10]).max() < 5e-7

print("自检通过")