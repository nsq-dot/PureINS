"""姿态工具：欧拉角 -> C_bn(方向余弦矩阵) -> 四元数，以及反向转换。内部角度一律 rad。"""
import numpy as np

def euler_to_dcm(roll, pitch, heading):
    """ZYX 欧拉角 -> C_bn，书式(6.7)。"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(heading), np.sin(heading)
    return np.array([
        [cp * cy, -cr * sy + sr * sp * cy,  sr * sy + cr * sp * cy],
        [cp * sy,  cr * cy + sr * sp * sy, -sr * cy + cr * sp * sy],
        [-sp,      sr * cp,                 cr * cp],
    ])


def dcm_to_quat(C):
    """C_bn -> 四元数 [w,x,y,z]，Shepperd 方法。"""
    m00, m01, m02 = C[0]
    m10, m11, m12 = C[1]
    m20, m21, m22 = C[2]
    tr = m00 + m11 + m22

    if tr > 0.0:                                  # 分支 1：w 最大
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif m00 > m11 and m00 > m22:                 # 分支 2：x 最大
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:                               # 分支 3：y 最大
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:                                         # 分支 4：z 最大
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S

    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_dcm(q):
    """四元数 [w,x,y,z] -> C_bn，用来自检和后面算输出。"""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


def dcm_to_euler(C):
    """C_bn -> (roll, pitch, heading)，单位 rad。"""
    pitch = np.arctan2(-C[2, 0],np.hypot(C[2,1], C[2,2]))
    roll = np.arctan2(C[2, 1], C[2, 2])
    heading = np.arctan2(C[1, 0], C[0, 0])
    return roll, pitch, heading


def rotvec_to_quat(phi_vec, sign=1.0):
    """等效旋转矢量 -> 四元数 [w,x,y,z]。sign=+1 机体系，-1 用于 n 系。"""
    phi_vec = np.asarray(phi_vec, dtype=float)
    theta = np.linalg.norm(phi_vec)
    if theta < 1e-12:
        s = 0.5 * sign                       # sin(θ/2)/θ 的极限是 1/2
    else:
        s = np.sin(theta / 2.0) / theta * sign
    q = np.concatenate(([np.cos(theta / 2.0)], s * phi_vec))
    return q / np.linalg.norm(q)


def quat_multiply(p, q):
    """Hamilton 积，p ∘ q，参数和返回都是 [w,x,y,z]。"""
    p0, pv = p[0], p[1:]
    q0, qv = q[0], q[1:]
    return np.concatenate(([p0 * q0 - np.dot(pv, qv)],
                             p0 * qv + q0 * pv + np.cross(pv, qv)))


def update_attitude(q_prev, dtheta_prev, dtheta_cur, zeta):
    """返回一个历元更新后的 q_b(k)^n(k)。"""
    phi = dtheta_cur + np.cross(dtheta_prev, dtheta_cur) / 12.0
    q_b = rotvec_to_quat(phi, +1.0)          # 机体系增量，+φ
    q_n = rotvec_to_quat(zeta, -1.0)         # n 系转动，-ζ
    q = quat_multiply(q_n, quat_multiply(q_prev, q_b))
    return q / np.linalg.norm(q)             # 每步归一化
