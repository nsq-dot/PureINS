"""速度更新：比力增量积分、投影到 n 系、重力/哥氏增量。内部角度一律 rad。"""
import numpy as np
from .earth import earth_params

def _skew(v):
    """向量 -> 反对称矩阵，用于 (a×)b 这种叉乘。"""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def specific_force_increment(dv_prev, dtheta_prev, dv_cur, dtheta_cur):
    """式(6.225)：b 系一个周期的比力速度增量 Δv_f^b（含旋转项、划桨项）。"""
    return (dv_cur
            + 0.5 * np.cross(dtheta_cur, dv_cur)
            + (np.cross(dtheta_prev, dv_cur)
               + np.cross(dv_prev, dtheta_cur)) / 12.0)


def project_to_n(dv_b, zeta, C_bn_prev):
    """式(6.213)：Δv_f^b 投影到 n 系。C_bn_prev 是上一时刻的 C_bn。"""
    return (np.eye(3) - 0.5 * _skew(zeta)) @ C_bn_prev @ dv_b


def gravity_coriolis_increment(lat, h, v_mid, dt):
    """式(6.205)：重力 + 有害加速度的增量 Δv_gc^n，用中点位置和速度。"""
    _, _, g, w_ie_n, w_en_n = earth_params(lat, h, v_mid[0], v_mid[1])
    g_p_n = np.array([0.0, 0.0, g])  # n 系 z 轴向下，g 取正
    a_gc = g_p_n - np.cross(2.0 * w_ie_n + w_en_n, v_mid)
    return a_gc * dt

