# PureINS · 纯惯导机械编排

**中文** | [English](README.en.md)

依据双子样圆锥/划桨补偿用 Python 实现的纯惯性导航解算程序：
**姿态（四元数）— 速度 — 位置** 逐历元更新，并扩展到零速修正（ZUPT），
用两套实测数据做了逐历元验证。

> 个人课程学习项目。算法推导见 [docs/算法文档.md](docs/算法文档.md)，
> 调试过程中踩的坑见 [docs/遇到的问题及解决方案.md](docs/遇到的问题及解决方案.md)。

## 结果预览

第一阶段：示例数据（约 1 小时）+ 与参考轨迹逐历元对照

| 轨迹 | 位置误差 |
|---|---|
| ![轨迹](out/figures/fig1_trajectory.png) | ![位置误差](out/figures/fig2_position_error.png) |

第二阶段：小推车实测数据，纯惯导 vs ZUPT

| 纯惯导误差 | 加 ZUPT 后误差 |
|---|---|
| ![纯惯导](out/figures/fig5b_cart_error_pure.png) | ![ZUPT](out/figures/fig5c_cart_error_zupt.png) |

## 验证结果（示例数据，720,200 个历元）

与参考结果 `PureINS.bin` 逐历元对照：

| 量 | 最大偏差 |
|---|---|
| 纬度 | 3.8e-9° |
| 经度 | 1.7e-7° |
| 高程 | 0.325 m |
| 北向速度 vN | 6.0e-7 m/s |
| 东向速度 vE | 2.9e-5 m/s |
| 天向速度 vD | 5.7e-4 m/s（垂直通道固有放大，非算法错误） |
| 横滚 / 俯仰 / 航向 | ≤ 1.5e-7° |

小推车实测数据上的表现符合器件零偏的预期：无 ZUPT 时加计零偏（约 1.7 mg）使
位置误差按 ½at² 增长到公里级；加 ZUPT 后静止段速度置零、位置冻结，
误差显著收敛（见上面第二组图）。

## 目录结构

```
pure_ins/
├── ins/               核心算法模块
│   ├── earth.py       地球模型：曲率半径、正常重力、ωie / ωen
│   ├── attitude.py    姿态：欧拉角 ↔ DCM ↔ 四元数、双子样姿态更新
│   ├── velocity.py    速度：比力积分、投影到 n 系、重力/哥氏增量
│   ├── position.py    位置更新
│   └── config.py      统一路径配置
├── scripts/
│   ├── run_pure_ins.py       全程解算 + 与参考结果逐历元对照
│   ├── run_cart_ins.py       小推车数据纯惯导解算
│   ├── run_cart_ins_zupt.py  小推车数据纯惯导 + ZUPT
│   ├── convert_cart_data.py  实测原始日志 → 工程内部二进制格式
│   ├── plot_*.py             绘图
│   └── *_test.py             各模块自检
├── docs/
│   ├── 算法文档.md            公式—代码对照、验收标准、易错清单
│   └── 遇到的问题及解决方案.md 三个典型问题的排查过程
├── out/figures/       结果图
└── requirements.txt
```

## 数据说明

受 GitHub 单文件 100 MB 限制，仓库**不包含原始数据**（data 约 307 MB，
解算输出约 310 MB）。运行前请按下面的目录结构自行放置：

```
data/
├── 01 示例数据/
│   ├── IMU.bin          200 Hz，7 列 float64：time, Δθx, Δθy, Δθz, Δvx, Δvy, Δvz
│   └── PureINS.bin      200 Hz，10 列 float64：time, lat, lon, h, vN, vE, vD, roll, pitch, heading
└── 02 小推车实验数据/
    ├── IMU.bin          同上格式（200 Hz）
    ├── Reference.bin    松组合参考真值，同上 10 列格式
    ├── README.md        采集与转换约定（y 轴取反等）
    └── gnss/            组合导航才需要，纯惯导 + ZUPT 不需要
```

- 二进制一律小端 `float64`；`Δθ` 单位 rad（角增量），`Δv` 单位 m/s（速度增量）。
- 机体系 x 前 / y 右 / z 下，导航系 NED；文件中的角度是 deg，算法内部用 rad。
- 小推车数据的解析与转换约定见
  [data/02 小推车实验数据/README.md](data/02%20小推车实验数据/README.md)。
- 原始采集数据与参考轨迹来自课程/实验设备，不随仓库分发。

## 快速开始

```bash
pip install -r requirements.txt

# 第一阶段：示例数据全程解算（约 2 分钟）+ 绘图
python scripts/run_pure_ins.py
python scripts/plot_results.py

# 第二阶段：小推车实测数据
python scripts/run_cart_ins.py
python scripts/run_cart_ins_zupt.py
python scripts/plot_cart_results.py
python scripts/plot_cart_zupt_track.py
```

单个模块的正确性可以先用 `scripts/*_test.py` 自检（地球模型、姿态转换、
速度积分、位置更新），再跑全程。

## 算法要点

- **姿态更新**：双子样旋转矢量（等效旋转矢量 + 圆锥补偿），机体系四元数增量
  与 n 系自身转动四元数链乘，最后归一化。
- **速度更新**：比力增量在 b 系积分后投影到 n 系（划桨补偿），再加上
  重力/哥氏项的中点外推积分。
- **位置更新**：经纬高按 NED 速度在曲率半径上递推。
- **ZUPT**：用 1 s 平滑的陀螺模长 / 比力模长判定静止段，静止历元速度直接置零。
- **常数精度**：ωie 用 WGS84 精确值 `7.2921151467e-5 rad/s`，7 位有效数字的截断
  会让姿态随时间线性漂移（见问题记录）。

## 参考

- 《惯性导航原理与算法设计》第六章：捷联惯导机械编排（算法 1，式 6.180–6.238）
- 第 2 章：地球模型与曲率半径、正常重力
