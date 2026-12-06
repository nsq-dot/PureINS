# PureINS · Strapdown INS Mechanization

[中文](README.md) | **English**

A pure inertial navigation solution in Python following Chapter 6 of the textbook
(twin-sample coning/sculling compensation): epoch-by-epoch updates of
**attitude (quaternion)**, **velocity**, and **position**, extended with
zero-velocity update (ZUPT) and validated epoch by epoch on two datasets.

> A personal course project. The algorithm derivation is in
> [docs/算法文档.md](docs/算法文档.md), and the debugging notes are in
> [docs/遇到的问题及解决方案.md](docs/遇到的问题及解决方案.md) (both in Chinese).

## Results

Stage 1: sample dataset (about 1 hour), compared epoch by epoch with the reference trajectory

| Trajectory | Position error |
|---|---|
| ![Trajectory](out/figures/fig1_trajectory.png) | ![Position error](out/figures/fig2_position_error.png) |

Stage 2: cart field dataset, pure INS vs ZUPT

| Pure INS error | Error with ZUPT |
|---|---|
| ![Pure INS](out/figures/fig5b_cart_error_pure.png) | ![ZUPT](out/figures/fig5c_cart_error_zupt.png) |

## Validation (sample dataset, 720,200 epochs)

Epoch-by-epoch comparison with the reference `PureINS.bin`:

| Quantity | Maximum deviation |
|---|---|
| Latitude | 3.8e-9° |
| Longitude | 1.7e-7° |
| Height | 0.325 m |
| North velocity vN | 6.0e-7 m/s |
| East velocity vE | 2.9e-5 m/s |
| Vertical (down) velocity vD | 5.7e-4 m/s (inherent amplification of the vertical channel, not an algorithm error) |
| Roll / pitch / heading | ≤ 1.5e-7° |

On the cart field dataset the results match what the device biases predict:
without ZUPT, an accelerometer bias of about 1.7 mg makes the position error grow
as ½at² into the kilometer range; with ZUPT, velocity is zeroed and position is
frozen on stationary segments, and the error drops substantially (see the second
figure pair above).

## Repository layout

```
pure_ins/
├── ins/               core algorithm modules
│   ├── earth.py       Earth model: radii of curvature, normal gravity, ωie / ωen
│   ├── attitude.py    attitude: Euler angles ↔ DCM ↔ quaternion, twin-sample update
│   ├── velocity.py    velocity: specific-force integration, projection to n-frame,
│   │                  gravity/Coriolis increments
│   ├── position.py    position update
│   └── config.py      shared path configuration
├── scripts/
│   ├── run_pure_ins.py       full run + epoch-by-epoch comparison with the reference
│   ├── run_cart_ins.py       cart dataset, pure INS
│   ├── run_cart_ins_zupt.py  cart dataset, pure INS + ZUPT
│   ├── convert_cart_data.py  raw field logs → internal binary format
│   ├── plot_*.py             plotting
│   └── *_test.py             per-module self-checks
├── docs/              algorithm documentation and troubleshooting notes (Chinese)
├── out/figures/       result figures
└── requirements.txt
```

## Data

Because GitHub limits each file to 100 MB, the repository does **not** include the
raw data (data ≈ 307 MB, solver outputs ≈ 310 MB). Before running, place the files
as follows:

```
data/
├── 01 示例数据/
│   ├── IMU.bin          200 Hz, 7 float64 columns: time, Δθx, Δθy, Δθz, Δvx, Δvy, Δvz
│   └── PureINS.bin      200 Hz, 10 float64 columns: time, lat, lon, h, vN, vE, vD, roll, pitch, heading
└── 02 小推车实验数据/
    ├── IMU.bin          same format (200 Hz)
    ├── Reference.bin    loosely coupled reference truth, same 10-column format
    ├── README.md        logging and conversion conventions (e.g. y-axis sign flip)
    └── gnss/            only needed for INS/GNSS integration; not required for pure INS + ZUPT
```

- All binary files are little-endian `float64`; `Δθ` is in rad (angular increment),
  `Δv` in m/s (velocity increment).
- Body frame: x forward / y right / z down; navigation frame: NED. Angles are stored
  in deg and converted to rad internally.
- Parsing and conversion conventions for the cart dataset are documented in
  [data/02 小推车实验数据/README.md](data/02%20小推车实验数据/README.md) (Chinese).
- The raw recorded data and reference trajectory come from the course/lab equipment
  and are not distributed with this repository.

## Quick start

```bash
pip install -r requirements.txt

# Stage 1: full run on the sample dataset (about 2 minutes) + plots
python scripts/run_pure_ins.py
python scripts/plot_results.py

# Stage 2: cart field dataset
python scripts/run_cart_ins.py
python scripts/run_cart_ins_zupt.py
python scripts/plot_cart_results.py
python scripts/plot_cart_zupt_track.py
```

Individual modules can be checked first with `scripts/*_test.py` (Earth model,
attitude conversion, velocity integration, position update) before running the full
solution.

## Algorithm highlights

- **Attitude update**: twin-sample rotation vector (equivalent rotation vector plus
  coning compensation); the body-frame quaternion increment is multiplied with the
  n-frame rotation quaternion, then normalized.
- **Velocity update**: the specific-force increment is integrated in the b-frame and
  projected to the n-frame (sculling compensation), then the gravity/Coriolis term is
  integrated with midpoint extrapolation.
- **Position update**: latitude, longitude, and height are propagated along the NED
  velocity on the radii of curvature.
- **ZUPT**: stationary segments are detected from the 1 s smoothed gyro magnitude and
  specific-force magnitude; velocity is set to zero directly on stationary epochs.
- **Constant precision**: ωie uses the exact WGS84 value `7.2921151467e-5 rad/s`.
  Truncating it to 7 significant digits makes the attitude drift linearly with time
  (see the troubleshooting notes).

## References

- *Principles and Algorithm Design of Inertial Navigation* (《惯性导航原理与算法设计》),
  Chapter 6: strapdown INS mechanization (Algorithm 1, Eqs. 6.180–6.238)
- Chapter 2: Earth model, radii of curvature, normal gravity
