# physics-digital-twin-sysid

**Multi-Domain Physical Modeling, Adaptive ODE Solver & Online System Identification (C++20 / Eigen3 / GoogleTest + MATLAB/Simulink + Python)**

> Repository bootstrap in progress. Architecture, numerical core, physical plant library, frequency-sweep analyzer, and system identification modules are being developed incrementally across feature branches.

## Planned Architecture

1. **Adaptive Bogacki–Shampine RK2(3) ODE Solver (`ode23_solver.hpp`):** FSAL step control (`AbsTol` / `RelTol`), step rejection, and cubic Hermite uniform resampling.
2. **Multi-Domain Physical Plant Library (`plants.hpp`):** Unified nonlinear `IDynamicalPlant` interface covering electrical (RLC high-pass, Sallen-Key LPF, Active Twin-T Notch, 4th-order RLC / 2-DOF quarter-car suspension), electromechanical (MIMO DC motor), and hydraulic (linearized and nonlinear Torricelli coupled tanks) systems.
3. **Chirp & Resonance Analyzer (`chirp_analyzer.hpp`):** Quadratic-phase chirp stimulus, envelope extraction, and automated resonance/notch detection.
4. **Batch & Online System Identification (`sysid.hpp`):** Normal equations vs. `ColPivHouseholderQR` polynomial regression and forgetting-factor Recursive Least Squares (RLS) for online load-torque and parameter tracking.

## License

This project is licensed under the [MIT License](LICENSE).
