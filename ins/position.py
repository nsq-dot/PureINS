"""位置更新：h -> 纬度 -> 经度 梯形积分，式(6.234)–(6.238)。内部角度一律 rad。"""
import numpy as np

def update_position(lat, lon, h, v_prev, v_cur, RM, RN, dt):
    """返回更新后的 (lat, lon, h)。RM/RN 用本历元中点位置算出的值。"""
    v_mid2 = 0.5 * (v_prev + v_cur)  # 梯形积分的中值速度

    h_new = h - v_mid2[2] * dt  # vD 向下为正 -> 减
    h_mid = 0.5 * (h + h_new)

    lat_new = lat + v_mid2[0] * dt / (RM + h_mid)
    lat_mid = 0.5 * (lat + lat_new)

    lon_new = lon + v_mid2[1] * dt / ((RN + h_mid) * np.cos(lat_mid))
    return lat_new, lon_new, h_new