"""地球模型：曲率半径、正常重力、n 系两个角速度。内部角度一律 rad。"""
import numpy as np

# ---- GRS80 常数 ----
A = 6378137.0                  # 长半轴 (m)
F = 1.0 / 298.257222101        # 扁率
B = 6356752.3141               # 短半轴 (m)
GM = 3.986005e14               # 地心引力常数 (m^3/s^2)
OMEGA_E = 7.2921151467e-5      # 地球自转角速度 (rad/s)，WGS84 精确值；不能用 7.292115e-5（一小时会差 3e-7°）
GAMMA_A = 9.7803267715         # 赤道正常重力 (m/s^2)
GAMMA_B = 9.8321863685         # 极点正常重力 (m/s^2)

E2 = 2.0 * F - F * F           # 第一偏心率平方 式(2.x)


def earth_params(lat, h, vN, vE):
    """输入 lat(rad)、h(m)、vN,vE(m/s)；输出 RM, RN, g, w_ie_n(3,), w_en_n(3,)。"""
    s = np.sin(lat)
    c = np.cos(lat)

    # 1) 曲率半径  式(2.75)(2.76)
    w = 1.0 - E2 * s * s
    RM = A * (1.0 - E2) / w ** 1.5
    RN = A / np.sqrt(w)

    # 2) 正常重力 + 高程修正  式(2.81)(2.82)
    m = OMEGA_E ** 2 * A ** 2 * B / GM
    gamma = (A * GAMMA_A * c * c + B * GAMMA_B * s * s) \
            / np.sqrt(A * A * c * c + B * B * s * s)
    g = gamma * (1.0 - (2.0 / A) * (1.0 + F + m - 2.0 * F * s * s) * h
                 + 3.0 * h * h / (A * A))

    # 3) 两个角速度  式(6.180i)(6.180j)
    w_ie_n = np.array([OMEGA_E * c, 0.0, -OMEGA_E * s])
    w_en_n = np.array([vE / (RN + h),
                       -vN / (RM + h),
                       -vE * np.tan(lat) / (RN + h)])

    return RM, RN, g, w_ie_n, w_en_n