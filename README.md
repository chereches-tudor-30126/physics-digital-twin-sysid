# physics-digital-twin-sysid

[![C++20 Build & Test CI](https://github.com/chereches-tudor-30126/physics-digital-twin-sysid/actions/workflows/ci.yml/badge.svg)](https://github.com/chereches-tudor-30126/physics-digital-twin-sysid/actions/workflows/ci.yml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Eigen3](https://img.shields.io/badge/Eigen-3.4.0-blueviolet.svg)](https://eigen.tuxfamily.org/)
[![GoogleTest](https://img.shields.io/badge/GoogleTest-1.14.0-green.svg)](https://github.com/google/googletest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Multi-Domain Physical Modeling, Adaptive Bogacki–Shampine ODE23 Solver, Chirp Frequency Analysis & Online System Identification**

An industrial-grade C++20 / Eigen3 simulation and embedded diagnostics engine unifying electrical, electromechanical, and hydraulic first-principles models under a single nonlinear `IDynamicalPlant` abstraction—validated analytically, cross-checked against MATLAB R2025b / Simulink `ode23`, and benchmarked across **5 orders of magnitude** in timescale ($1.06\text{ kHz}$ active filters to slow hydraulic tanks).

---

## Architecture

```mermaid
flowchart LR
    U["InputFunction u(t) / LinearChirp"] --> S["ODE23Solver (RK2(3) FSAL + Hermite)"]
    P["IDynamicalPlant (6 Multi-Domain Plants)"] --> S
    S --> T["Trajectory (t, x, dxdt, u, y)"]
    T --> C["ChirpAnalyzer (Envelope, Notch, Peak, LPF -3 dB)"]
    T --> ID["SysID (QR / Normal Eqs + Joseph-Form RLS)"]
    T --> CLI["twin_benchmark CLI -> CSV Artifacts"]
    CLI --> VIZ["scripts/plot_twin_results.py & MATLAB Parity"]
```

### Repository Structure

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **Core Types & Interface** | [`cpp/include/twin/types.hpp`](cpp/include/twin/types.hpp) | `IDynamicalPlant`, `SolverConfig`, `SolverStats`, `Trajectory`, SI constants & dB helpers |
| **Adaptive ODE Solver** | [`cpp/include/twin/ode23_solver.hpp`](cpp/include/twin/ode23_solver.hpp) | Bogacki–Shampine RK2(3) with FSAL, step rejection, Hermite `sample_uniform`, `RK4Solver` baseline |
| **Multi-Domain Plants** | [`cpp/include/twin/plants.hpp`](cpp/include/twin/plants.hpp) | 6 physical plants (RLC HPF, Sallen-Key LPF, Twin-T Notch, Quarter-Car RLC4, DC Motor MIMO, Coupled Tanks) |
| **Chirp & Resonance** | [`cpp/include/twin/chirp_analyzer.hpp`](cpp/include/twin/chirp_analyzer.hpp) | Quadratic-phase `LinearChirp`, $O(N)$ prefix-sum envelope, sweep-rate check, automated detectors |
| **Batch & Online SysID** | [`cpp/include/twin/sysid.hpp`](cpp/include/twin/sysid.hpp) | `ColPivHouseholderQR` vs. Normal Eqs ($\kappa(\mathbf{X})$), `StateVariableFilter`, anti-windup Joseph-form `RLSEstimator` |
| **CLI Benchmark** | [`cpp/src/main_twin_benchmark.cpp`](cpp/src/main_twin_benchmark.cpp) | Runs all multi-timescale, Chirp, RLS, and Tank SysID scenarios and exports CSV artifacts |
| **GoogleTest Suite** | [`cpp/tests/`](cpp/tests/) | 27 unit tests + 1 end-to-end CLI benchmark test (28 CTest cases total) |
| **MATLAB & Simulink** | [`matlab/`](matlab/) | R2025b parity scripts (`ode23`, Bode, DC motor, regression) + programmatic `.slx` builder |
| **Visualization** | [`scripts/plot_twin_results.py`](scripts/plot_twin_results.py) | Generates 300-DPI portfolio plots in [`docs/figures/`](docs/figures/) from benchmark CSVs |
| **Theory & Errata** | [`docs/theory_notes.md`](docs/theory_notes.md) | First-principles derivations, Butcher tableau, and resolved mathematical/SI errata |

---

## Key Engineering Highlights & Validated Benchmarks

### 1. Adaptive `ODE23Solver` vs. Fixed-Step `RK4Solver` Across 5 Orders of Magnitude
`ODE23Solver` reuses stage $\mathbf{k}_4$ as $\mathbf{k}_1$ via FSAL (`rhs_evals == 1 + 3 * total_steps()`), preallocates all inner-loop Eigen scratch buffers, and dynamically expands step sizes up to $5\times 10^5\times$ across slow intervals while resolving millisecond transients:

| Benchmark Scenario | Horizon | `ODE23Solver` Steps (Acc / Rej) | `ODE23Solver` RHS Evals | Fixed `RK4Solver` RHS Evals | RHS Reduction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Twin-T Notch ($1.06\text{ kHz}$)** | $10\text{ ms}$ | `154 / 3` | **472** | 2,005 ($\Delta t = 20\,\mu\text{s}$) | **4.2x** |
| **Quarter-Car 2-DOF ($0.99\text{ Hz}$)** | $15\text{ s}$ | `1624 / 110` | **5,203** | 30,001 ($\Delta t = 2\text{ ms}$) | **5.8x** |
| **Coupled Tanks (Slow Hydraulic)** | $25\text{ h}$ | `102 / 0` | **307** | 5,005 ($\Delta t = 0.02\text{ h}$) | **16.3x** |
| **Pulse + Slow Decay ($2\text{ ms} \to 10\text{ s}$)** | $10\text{ s}$ | `79 / 0` | **238** | 80,001 ($\Delta t = 0.5\text{ ms}$) | **336.1x** |

![Multi-Timescale Solver Efficiency](docs/figures/solver_multitimescale.png)

---

### 2. Multi-Domain Physical Parity & Frequency-Sweep Diagnostics
All 6 plants pass strict analytical and MATLAB R2025b / Simulink `ode23` parity checks (see [`docs/theory_notes.md`](docs/theory_notes.md) for the three corrected source errata):

| Physical System | Domain / Order | Key Validated Metrics (C++ & MATLAB R2025b / Simulink) |
| :--- | :--- | :--- |
| `SeriesRLCHighPass` | Electrical (2nd, $D=1$) | Analytical step max error $< 10^{-5}\text{ V}$ (Simulink: `6.640e-06 V`); verified $O(h^3)$ convergence order $\in (2.85, 3.25)$ |
| `SallenKeyLowPass` | Electrical (2nd, LPF) | $f_0 = 2083.69\text{ Hz}$, $\zeta = 0.7004$, $f_{-3\text{dB}} \approx 2103.3\text{ Hz}$ (detected via Chirp within $\pm 3\%$) |
| `TwinTNotchFilter` | Electrical (3rd, Notch) | Corrected $A_{33} = -6666.7\text{ s}^{-1}$; $f_0 = 1061.03\text{ Hz}$, gain $A = 1.5$, E12 $R_3 = 6.8\text{ k}\Omega$ normalized residual `0.01709` |
| `QuarterCarRLC4thOrder` | 2-DOF Analogy (4th) | $f_1 = 0.990\text{ Hz}$ ($35.11\text{ dB}$), $f_2 = 6.28\text{ Hz}$ ($0.14\times$); C++ vs. MATLAB Bode max diff `4.309e-05` |
| `DCMotorMIMO` | Electromechanical (2nd) | No-load: $i_{ss} = 0.09190\text{ A}, \omega_{ss} = 19.69365\text{ rad/s}$; Loaded ($0.1\text{ N}\cdot\text{m}$): $i_{ss} = 0.42013\text{ A}, \omega_{ss} = 18.59956\text{ rad/s}$ |
| `CoupledTanksHydraulic` | Hydraulic (2nd, Lin + NL) | Steady state $[2.0, 1.0, 1.0, 1.0]^T$; C++ vs. MATLAB max diff $\le 4.967\times 10^{-6}\text{ m}$ |

![Chirp Sweep and Quarter-Car Bode](docs/figures/chirp_notch_and_quartercar.png)

---

### 3. Batch QR SysID & Noisy Online RLS Fault/Drift Tracking
- **Online `RLSEstimator` on `DCMotorMIMO` (with Gaussian noise $\sigma_i = 2\text{ mA}, \sigma_\omega = 0.04\text{ rad/s}$):** Tracks the step load torque disturbance $T_{ld}: 0 \to 0.1\text{ N}\cdot\text{m}$ at $t_1 = 0.2\text{ s}$ (`0.100248 N*m` final estimate, **0.25% error**) and thermal armature resistance drift $R_a: 1.0 \to 1.35\,\Omega$ at $t_2 = 0.4\text{ s}$ (`1.35099 Ohm` final estimate, **0.07% error**).
- **Batch Polynomial Regression (`CoupledTanksLinear`):** `ColPivHouseholderQR` achieves $R^2 = 1.000000$ ($\text{MSE} < 10^{-12}$) for $h_2(q_2)$ (degree 1) and $R^2 = 0.999921$ ($\text{MSE} = 0.000015$) for $h_1(q_1)$ (degree 3), matching Normal Equations to $< 10^{-4}$ while remaining stable on ill-conditioned Vandermonde matrices ($\kappa(\mathbf{X}) > 10^5$).

| Online RLS Tracking on Noisy DC Motor | Coupled Tanks Batch SysID & Residuals |
| :---: | :---: |
| ![DC Motor MIMO and Online RLS](docs/figures/dc_motor_mimo_rls.png) | ![Coupled Tanks SysID](docs/figures/coupled_tanks_sysid.png) |

---

## Reproducible Build, Test & Visualization

### Prerequisites
- C++20 compiler (GCC 11+, Clang 14+, or MSVC 2022+) and CMake $\ge 3.20$
- `Eigen 3.4.0` and `GoogleTest v1.14.0` are fetched automatically via `FetchContent` when not pre-installed
- Optional: MATLAB/Simulink (`R2025b` tested) and Python 3 (`numpy`, `matplotlib`)

### 1. Build & Run All 28 CTest Cases (with Strict Warnings)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DTWIN_BUILD_TESTS=ON -DTWIN_ENABLE_WARNINGS=ON -DTWIN_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To enable AddressSanitizer and UndefinedBehaviorSanitizer on Linux (GCC/Clang):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTWIN_ENABLE_SANITIZERS=ON
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

### 2. Run the Multi-Timescale Benchmark CLI & Generate Plots

```bash
# Linux / macOS
./build/twin_benchmark results

# Windows (Ninja Release)
.\build\twin_benchmark.exe results

# Regenerate 300-DPI figures (Python)
pip install numpy matplotlib
python scripts/plot_twin_results.py --csv-dir results --out-dir docs/figures
```

### 3. Run MATLAB / Simulink Parity Validation

```bash
matlab -batch "run('matlab/scripts/ref_ode23_parity.m'); run('matlab/scripts/ref_quarter_car_bode.m'); run('matlab/scripts/ref_dc_motor_mimo.m'); run('matlab/scripts/ref_tanks_regression.m'); run('matlab/simulink/digital_twin_benchmarks.m');"
```

---

## License

This project is released under the [MIT License](LICENSE).
