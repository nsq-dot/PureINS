import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.attitude import euler_to_dcm, dcm_to_quat, quat_to_dcm, update_attitude
from ins.earth import earth_params
from ins.velocity import (specific_force_increment, project_to_n,
                            gravity_coriolis_increment)
from ins.config import DATA_DIR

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
v_prev = np.zeros(3)          # v_{k-1}
v_prev2 = np.zeros(3)         # v_{k-2}，起步 v_{-1}=v_0=0

for k in range(10):
    dth_prev, dvf_prev = imu[i0 + k, 1:4], imu[i0 + k, 4:7]
    dth_cur,  dvf_cur  = imu[i0 + k + 1, 1:4], imu[i0 + k + 1, 4:7]

    # 中点外推（本测试位置不变，p_mid 恒为 p0）
    v_mid = 1.5 * v_prev - 0.5 * v_prev2
    _, _, _, w_ie, w_en = earth_params(lat0, h0, v_mid[0], v_mid[1])
    zeta = (w_ie + w_en) * dt

    C_prev = quat_to_dcm(q)                       # 必须用更新前的姿态
    dv_b = specific_force_increment(dvf_prev, dth_prev, dvf_cur, dth_cur)
    dv_n = project_to_n(dv_b, zeta, C_prev)
    dv_gc = gravity_coriolis_increment(lat0, h0, v_mid, dt)

    v_cur = v_prev + dv_n + dv_gc

    q = update_attitude(q, dth_prev, dth_cur, zeta)   # 姿态同步走

    diff = v_cur - ref[k, 4:7]
    print(f"k={k}  v={v_cur}  diff={diff}")
    assert np.abs(diff).max() < 1e-8
    v_prev2, v_prev = v_prev, v_cur

print("自检通过")