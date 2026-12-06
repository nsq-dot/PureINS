import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.attitude import euler_to_dcm, dcm_to_quat, quat_to_dcm, update_attitude
from ins.earth import earth_params
from ins.velocity import (specific_force_increment, project_to_n,
                            gravity_coriolis_increment)
from ins.position import update_position
from ins.config import DATA_DIR

imu = np.fromfile(DATA_DIR / "IMU.bin", dtype="<f8").reshape(-1, 7)
ref = np.fromfile(DATA_DIR / "PureINS.bin", dtype="<f8").reshape(-1, 10)

lat0 = np.deg2rad(23.1373950708)
lon0 = np.deg2rad(113.3713651222)
h0 = 2.175
roll0, pitch0, head0 = np.deg2rad([0.0107951084511778,
                                       -2.14251290749072,
                                       -75.7498049314083])
q = dcm_to_quat(euler_to_dcm(roll0, pitch0, head0))

dt = 0.005
i0 = 184400
v_prev = np.zeros(3);  v_prev2 = np.zeros(3)
p_prev = np.array([lat0, lon0, h0]);  p_prev2 = p_prev.copy()

for k in range(10):
    dth_prev, dvf_prev = imu[i0 + k, 1:4], imu[i0 + k, 4:7]
    dth_cur,  dvf_cur  = imu[i0 + k + 1, 1:4], imu[i0 + k + 1, 4:7]

    # 中点外推（位置也要外推）
    p_mid = 1.5 * p_prev - 0.5 * p_prev2
    v_mid = 1.5 * v_prev - 0.5 * v_prev2
    RM, RN, g, w_ie, w_en = earth_params(p_mid[0], p_mid[2], v_mid[0], v_mid[1])
    zeta = (w_ie + w_en) * dt

    C_prev = quat_to_dcm(q)
    dv_b = specific_force_increment(dvf_prev, dth_prev, dvf_cur, dth_cur)
    dv_n = project_to_n(dv_b, zeta, C_prev)
    dv_gc = gravity_coriolis_increment(p_mid[0], p_mid[2], v_mid, dt)
    v_cur = v_prev + dv_n + dv_gc

    q = update_attitude(q, dth_prev, dth_cur, zeta)

    lat, lon, h = update_position(p_prev[0], p_prev[1], p_prev[2],
                                    v_prev, v_cur, RM, RN, dt)
    p_cur = np.array([lat, lon, h])

    dlat = np.rad2deg(lat - np.deg2rad(ref[k, 1]))
    dlon = np.rad2deg(lon - np.deg2rad(ref[k, 2]))
    dh = h - ref[k, 3]
    print(f"k={k}  dlat={dlat:.3e} deg  dlon={dlon:.3e} deg  dh={dh:.3e} m")
    assert abs(dlat) < 2e-7 and abs(dlon) < 2e-7 and abs(dh) < 1e-6

    p_prev2, p_prev = p_prev, p_cur
    v_prev2, v_prev = v_prev, v_cur

print("自检通过")