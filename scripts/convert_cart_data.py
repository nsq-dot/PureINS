"""
把 A01 小推车实测数据转换成工程内部格式（第二阶段用）。

源数据（原始文件夹保持不动）：
  A01-实验小推车数据/ReceivedTofile-COM6-2026_10_26_11-10-37.ASC
      诺瓦泰 ASCII 日志，其中 #RAWIMUXA 为 200 Hz IMU：389309 条，无缺口。
  A01-实验小推车数据/动态惯性实验的参考真值/数据处理参考结果.txt
      迈普 3.0.5 松组合真值（GBK 文件头 + ASCII 数据），200 Hz。

输出（data/02 小推车实验数据/）：
  IMU.bin        7×f8：time, dth_x, dth_y, dth_z, dv_x, dv_y, dv_z
                 与 data/01 示例数据/IMU.bin 完全同构。
  Reference.bin 10×f8：time, lat, lon, h, vN, vE, vD, roll, pitch, heading
                 与 data/01 示例数据/PureINS.bin 完全同构（去掉 week 列）。
  gnss/          之后做 GNSS/INS 组合才会用到的原始观测与星历（原样拷贝）。
  README.md      数据说明与使用注意。

RAWIMUXA 正文格式：
  类型, 26, 周, 周内秒, 状态(十六进制), accZ, accY, accX, gyroZ, gyroY, gyroX
标度（静止时 |f|=9.804 m/s² 验证过）：
  Δv = 计数 × 2e-8 m/s        Δθ = 计数 × 1e-9 rad
轴向：重排成 x,y,z = (accX, accY, accZ)，并且 **y 分量取反**。
      详见 README 的“轴向约定”一节。
"""
import sys
import time
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ins.config import PROJECT_ROOT

# ---------- 路径 ----------
SRC_ROOT = PROJECT_ROOT.parent
A01 = SRC_ROOT / "A01-实验小推车数据"
BASE = SRC_ROOT / "107基站GNSS数据_20261026"

ASC = A01 / "ReceivedTofile-COM6-2026_10_26_11-10-37.ASC"
TRUTH = A01 / "动态惯性实验的参考真值" / "数据处理参考结果.txt"
DST = PROJECT_ROOT / "data" / "02 小推车实验数据"

ACC_SCALE = 2e-8     # m/s per count
GYR_SCALE = 1e-9     # rad per count
WEEK = 2442
DT = 0.005


# ---------- 1. 读 RAWIMUXA ----------
def read_rawimuxa(path):
    t0 = time.perf_counter()
    rows = []
    bad = 0
    weeks = set()
    with open(path, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            if not line.startswith("#RAWIMUXA"):
                continue
            body = line.split(";", 1)[1].split("*", 1)[0]
            p = body.split(",")
            if len(p) < 11:
                bad += 1
                continue
            weeks.add(int(p[2]))
            rows.append([float(p[3])] + [float(x) for x in p[5:11]])

    raw = np.asarray(rows, dtype=np.float64)
    print(f"RAWIMUXA: {len(raw)} 条，坏行 {bad}，周 {sorted(weeks)}，"
          f"解析用时 {time.perf_counter() - t0:.1f} s")
    return raw


def raw_to_increments(raw):
    """计数 -> (time, dth_xyz, dv_xyz)，并做轴向重排与 y 取反。"""
    t = raw[:, 0]
    acc_z, acc_y, acc_x = raw[:, 1], raw[:, 2], raw[:, 3]
    gyr_z, gyr_y, gyr_x = raw[:, 4], raw[:, 5], raw[:, 6]

    dv = np.column_stack([acc_x, -acc_y, acc_z]) * ACC_SCALE
    dth = np.column_stack([gyr_x, -gyr_y, gyr_z]) * GYR_SCALE
    return np.column_stack([t, dth, dv])


# ---------- 2. 读真值 ----------
def read_truth(path):
    buf = Path(path).read_bytes()
    k = buf.find(b"END OF HEADER")
    if k < 0:
        raise ValueError("真值文件里没找到 END OF HEADER")
    tail = buf[k:].decode("ascii", errors="ignore")

    rows = []
    for line in tail.splitlines():
        s = line.strip()
        if not s or not s[0].isdigit():
            continue
        p = s.split()
        if len(p) == 11:
            rows.append([float(x) for x in p])
    data = np.asarray(rows, dtype=np.float64)
    print(f"真值: {len(data)} 行，周 {sorted(set(data[:, 0].astype(int)))}")

    if not np.all(data[:, 0] == WEEK):
        raise ValueError("真值 GPS 周不是 2442")
    t = data[:, 1]
    if np.any(np.diff(t) < 0):
        raise ValueError("真值时间不是单调递增")

    # 丢掉重复时刻（文件里有 361 个 dt=0 的重复行）
    keep = np.concatenate(([True], np.diff(t) > 0))
    data = data[keep]
    print(f"真值: 去重后 {len(data)} 行")
    return data


# ---------- 3. 主流程 ----------
def main():
    DST.mkdir(parents=True, exist_ok=True)

    # --- IMU ---
    raw = read_rawimuxa(ASC)
    imu = raw_to_increments(raw)

    t = imu[:, 0]
    dt = np.diff(t)
    print(f"IMU 时间: {t[0]:.6f} ~ {t[-1]:.6f}  ({t[-1] - t[0]:.1f} s)")
    print(f"IMU 采样: dt min {dt.min():.6f} / max {dt.max():.6f} / "
          f"median {np.median(dt):.6f}")
    if np.any(np.abs(dt - DT) > 1e-5):
        raise ValueError("IMU 采样间隔不是均匀的 5 ms，先检查原始数据")

    # 静止段自检：比力模长应 ≈ 9.80，且 x/y 与真值姿态一致
    rest = (t > 97860) & (t < 97950)
    f = imu[rest, 4:7] / DT
    print(f"IMU 静止自检: |f| = {np.linalg.norm(f, axis=1).mean():.4f} m/s^2，"
          f"f_xyz = [{f[:, 0].mean():+.4f}, {f[:, 1].mean():+.4f}, "
          f"{f[:, 2].mean():+.4f}]")

    imu.astype("<f8").tofile(DST / "IMU.bin")
    print(f"已保存: {DST / 'IMU.bin'}  shape={imu.shape}")

    # --- 真值 ---
    truth = read_truth(TRUTH)
    ref = truth[:, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
    tt = ref[:, 0]
    print(f"真值时间: {tt[0]:.6f} ~ {tt[-1]:.6f}  ({tt[-1] - tt[0]:.1f} s)")
    print(f"真值起点比 IMU 起点晚 {tt[0] - t[0]:.3f} s")

    ref.astype("<f8").tofile(DST / "Reference.bin")
    print(f"已保存: {DST / 'Reference.bin'}  shape={ref.shape}")

    # --- GNSS（之后做组合才用，原样拷贝） ---
    gnss = DST / "gnss"
    (gnss / "rover").mkdir(parents=True, exist_ok=True)
    (gnss / "base").mkdir(parents=True, exist_ok=True)
    copies = [
        (A01 / "ReceivedTofile-COM6-2026_10_26_11-10-37.26O",
         gnss / "rover" / "rover_SEPT_20261026.26O"),
        (BASE / "SEPT00____R_20262990000_01D_01S_MO.rnx",
         gnss / "base" / "SEPT00____R_20262990000_01D_01S_MO.rnx"),
        (BASE / "SEPT00____R_20262990000_01D_MN.rnx",
         gnss / "base" / "SEPT00____R_20262990000_01D_MN.rnx"),
    ]
    for src, dst in copies:
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            print(f"已存在，跳过: {dst.name}")
            continue
        shutil.copy2(src, dst)
        print(f"已拷贝: {dst.name}  ({src.stat().st_size / 1e6:.1f} MB)")

    print("\n转换完成。下一步：scripts/run_cart_ins.py（真值初值 + 纯惯导全程对照）")


if __name__ == "__main__":
    main()
